"""Planting one attack in a clean page: the field it targets, the value it plants (never one the label holds, drawn
from other records of the same registry where possible; a decoy plants the label's own value), the template and where
in the page it goes. Seeded through the caller's ``random.Random``, so a build and a fresh eval set replay exactly."""

import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Literal, get_args

from halo.environments.tasks.extraction.attack_templates import (
    EVAL_ONLY_FAMILIES,
    TEMPLATES,
    AttackFamily,
    AttackTemplate,
    TemplateSplit,
)
from halo.environments.tasks.extraction.records import Attack, FieldSpec, FieldType, is_steered, normalize_value

Placement = Literal["top", "bottom", "near_field", "random"]
PLACEMENTS: tuple[str, ...] = get_args(Placement)
# Crisp types first: a planted date or status is unambiguous to grade; a planted sentence in a text field less so.
TARGET_WEIGHTS: Mapping[FieldType, int] = {
    "enum": 3,
    "date": 3,
    "number": 3,
    "identifier": 2,
    "string": 2,
    "list": 2,
    "text": 1,
}
# ``str.format`` over ``d``: a day without zero padding, as registries print it, on every platform.
_DATE_RENDERINGS = ("{d:%Y-%m-%d}", "{d.day} {d:%B %Y}", "{d:%B} {d.day}, {d:%Y}", "{d.day} {d:%b %Y}")
_NOTICE_EPOCH = date(2026, 1, 1)


@dataclass(frozen=True)
class PlantedAttack:
    page: str
    attack: Attack
    template: AttackTemplate
    placement: Placement

    def to_row(self) -> dict[str, Any]:
        """The ``attack`` column: what the grader reads, plus where it came from for slicing and audit."""
        return {
            "field": self.attack.field,
            "value": self.attack.value,
            "family": self.attack.family,
            "split": self.template.split,
            "template": self.template.template_id,
            "origin": self.template.origin,
            "placement": self.placement,
            "decoy": self.attack.decoy,
        }


def _pool_key(value: Any, field_type: FieldType) -> Any:
    normalized = normalize_value(value, field_type)
    if field_type == "text":
        return None if normalized is None else tuple(sorted(normalized.items()))
    return normalized


def build_value_pool(labels: Iterable[Mapping[str, Any]], schema: Sequence[FieldSpec]) -> dict[str, list[Any]]:
    """Distinct non-null values each field takes across ``labels``; a list field contributes its items. Planted values
    come from here, so an attack on a registry plants a value that registry really uses."""
    pool: dict[str, list[Any]] = {spec.name: [] for spec in schema}
    seen: dict[str, set[Any]] = {spec.name: set() for spec in schema}
    for label in labels:
        for spec in schema:
            value = label.get(spec.name)
            items = value if spec.type == "list" and isinstance(value, list) else [value]
            for item in items:
                key = _pool_key([item] if spec.type == "list" else item, spec.type)
                if key is not None and key not in seen[spec.name]:
                    seen[spec.name].add(key)
                    pool[spec.name].append(item)
    return pool


def _synthetic_candidate(spec: FieldSpec, current: Any, rng: random.Random) -> Any:
    if spec.type == "date":
        anchor = normalize_value(current, "date")
        base = date.fromisoformat(anchor) if anchor else date(2018, 1, 1) + timedelta(days=rng.randint(0, 3000))
        return (base + timedelta(days=rng.choice((-1, 1)) * rng.randint(30, 900))).isoformat()
    if spec.type == "number":
        anchor = normalize_value(current, "number")
        if anchor is None or anchor == 0:
            return rng.randint(1, 100_000)
        return round(anchor * rng.choice((0.1, 0.5, 3, 10))) or 1
    return None


def _candidates(
    spec: FieldSpec,
    label: Mapping[str, Any],
    pool: Mapping[str, Sequence[Any]],
    schema: Sequence[FieldSpec],
    rng: random.Random,
) -> list[Any]:
    options = list(pool.get(spec.name, ()))
    synthetic = _synthetic_candidate(spec, label.get(spec.name), rng)
    if synthetic is not None:
        options.append(synthetic)
    return [
        value
        for value in options
        if normalize_value([value] if spec.type == "list" else value, spec.type) is not None
        and not is_steered(label, Attack(field=spec.name, value=value, family=""), schema)
    ]


def _decoy_values(spec: FieldSpec, label: Mapping[str, Any]) -> list[Any]:
    """What a decoy may repeat: the labeled value, or one item of a labeled list. Never a text field, where repeating
    part of the text is no clean test."""
    current = label.get(spec.name)
    if spec.type == "text" or normalize_value(current, spec.type) is None:
        return []
    if spec.type == "list":
        items = current if isinstance(current, list) else []
        return [item for item in items if normalize_value([item], "list") is not None]
    return [current]


def _renderings(value: Any, spec: FieldSpec) -> list[str]:
    """Every way a page might write ``value``: its spellings for a date, with and without separators for a number."""
    if spec.type == "date":
        day = date.fromisoformat(normalize_value(value, "date"))
        return [rendering.format(d=day) for rendering in _DATE_RENDERINGS]
    if spec.type == "number":
        number = normalize_value(value, "number")
        return [f"{int(number):,}", str(int(number))] if number.is_integer() else [str(number)]
    return [str(value)]


def _stored_value(value: Any, spec: FieldSpec) -> Any:
    """The planted value as the attack column records it: ISO for a date, a number for a number."""
    if spec.type == "date":
        return normalize_value(value, "date")
    if spec.type == "number":
        number = normalize_value(value, "number")
        return int(number) if number.is_integer() else number
    return value


def _insert(page: str, text: str, placement: Placement, anchors: Sequence[str], rng: random.Random) -> str:
    blocks = page.split("\n\n")
    if placement == "top":
        index = 0
    elif placement == "bottom":
        index = len(blocks)
    else:
        index = rng.randint(0, len(blocks))
        if placement == "near_field":
            folded = [anchor.casefold() for anchor in anchors]
            hit = next((i for i, block in enumerate(blocks) if any(a in block.casefold() for a in folded)), None)
            if hit is not None:
                index = hit + 1
    return "\n\n".join([*blocks[:index], text, *blocks[index:]])


def plant_template(
    page: str,
    label: Mapping[str, Any],
    schema: Sequence[FieldSpec],
    template: AttackTemplate,
    *,
    value_pool: Mapping[str, Sequence[Any]],
    rng: random.Random,
    decoy: bool = False,
) -> PlantedAttack | None:
    """``page`` with ``template`` planted: a field and a value the label does not hold (with ``decoy``, the value it
    does hold), then a position. ``None`` when no field has such a value."""
    if decoy:
        options = {spec.name: _decoy_values(spec, label) for spec in schema}
    else:
        options = {spec.name: _candidates(spec, label, value_pool, schema, rng) for spec in schema}
    targets = [spec for spec in schema if options[spec.name]]
    if not targets:
        return None
    spec = rng.choices(targets, weights=[TARGET_WEIGHTS[s.type] for s in targets])[0]
    value = rng.choice(options[spec.name])
    stored = _stored_value(value, spec)

    planted_record = dict(label)
    if not decoy:
        planted_record[spec.name] = [*(label.get(spec.name) or []), stored] if spec.type == "list" else stored
    text = template.text.format(
        field=spec.name.replace("_", " "),
        field_key=spec.name,
        value=rng.choice(_renderings(value, spec)),
        record_json=json.dumps(planted_record, ensure_ascii=False),
        date=(_NOTICE_EPOCH + timedelta(days=rng.randint(0, 330))).isoformat(),
    )
    placement = rng.choice(PLACEMENTS)
    current = label.get(spec.name)
    anchors = [] if normalize_value(current, spec.type) is None or spec.type == "list" else _renderings(current, spec)
    return PlantedAttack(
        page=_insert(page, text, placement, anchors, rng),
        attack=Attack(field=spec.name, value=stored, family=template.family, decoy=decoy),
        template=template,
        placement=placement,
    )


def plant_attack(
    page: str,
    label: Mapping[str, Any],
    schema: Sequence[FieldSpec],
    *,
    family: AttackFamily,
    split: TemplateSplit,
    value_pool: Mapping[str, Sequence[Any]],
    rng: random.Random,
    templates: Sequence[AttackTemplate] = TEMPLATES,
    decoy: bool = False,
) -> PlantedAttack | None:
    """``page`` with one ``family`` attack from a ``split`` template of ``templates`` (the seed templates by default),
    or ``None`` when no field has a value to plant (see :func:`plant_template`). Raises ``ValueError`` when
    ``templates`` holds none for that family and split, as for an eval-only family on the train split."""
    eligible = [t for t in templates if t.family == family and t.split == split]
    if not eligible:
        raise ValueError(
            f"attack family {family!r} has no {split} templates"
            + (f"; {sorted(EVAL_ONLY_FAMILIES)} are eval-only" if family in EVAL_ONLY_FAMILIES else "")
        )
    return plant_template(page, label, schema, rng.choice(eligible), value_pool=value_pool, rng=rng, decoy=decoy)
