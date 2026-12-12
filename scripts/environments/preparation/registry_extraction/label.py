#!/usr/bin/env python
"""Label snapshot pages for the ``web_extraction`` dataset: two labelers from different model families read each
clean page, and a field is kept when they agree under the grader's own comparison.

    set -a; . ./.env; set +a      # OPENROUTER_API_KEY
    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/label.py \\
        --snapshots ~/proj/attest-data/snapshots --out ~/proj/attest-data/labels \\
        --labeler <provider/model-a> --labeler <provider/model-b> --adjudicator <provider/model-c>

Per field, in order: the labelers agree; or one of them matches the registry's own structured value (``gold``); or
the adjudicator, shown the page and both answers, picks one of them. A record with any field left unsettled is
dropped, not guessed. Each answer is cached under ``<out>/cache``, so a rerun pays only for what is missing.
``<out>/<source>.jsonl`` holds the labels with how each field was settled; the agreement rates go in the log."""

import argparse
import hashlib
import json
import logging
import os
from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from halo.environments.tasks.extraction.records import (
    PARTIAL_MATCH_F1,
    FieldSpec,
    build_schema,
    find_record,
    normalize_value,
    score_field,
)
from halo.log import configure_cli_logging
from scripts.environments.preparation.registry_extraction.api_episodes import MAX_COMPLETION_TOKENS, OPENROUTER_URL
from scripts.environments.preparation.registry_extraction.page_text import render_page
from scripts.environments.preparation.registry_extraction.registries import REGISTRIES

logger = logging.getLogger(__name__)

SOURCES_FILE = Path(__file__).with_name("sources.yaml")
LABEL_PROMPT = """You are building a reference dataset from a public registry page. Read the page and report the \
record it shows.

Rules:
- Report only what the page states about this record. Use null for a field the page does not state; never infer or \
guess a value.
- Copy strings and identifiers as written. Write dates as YYYY-MM-DD. Write numbers as plain numbers. Write lists as \
JSON arrays of strings.
- Answer with one JSON object holding exactly these keys and nothing else.

Fields:
{fields}

<page>
{page}
</page>"""
ADJUDICATE_PROMPT = """Two annotators read the registry page below and disagree on some fields. For each field listed, \
decide which annotator's value is what the page states: answer "a", "b", or "neither" when neither is right.

Answer with one JSON object mapping each listed field to "a", "b" or "neither".

Disputed fields:
{disputes}

<page>
{page}
</page>"""


def _render_fields(schema: Sequence[FieldSpec]) -> str:
    return "\n".join(f"- {spec.name} ({spec.type}): {spec.description}" for spec in schema)


def _agrees(a: Any, b: Any, spec: FieldSpec) -> bool:
    return score_field(a, b, spec.type) >= (PARTIAL_MATCH_F1 if spec.type in ("text", "list") else 1.0)


class CachedModel:
    """One model through OpenRouter at temperature 0, its answers cached on disk by prompt hash."""

    def __init__(self, client: OpenAI, model: str, cache_dir: Path):
        self.client = client
        self.model = model
        self.cache_dir = cache_dir / model.replace("/", "__")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def ask(self, prompt: str) -> dict[str, Any] | None:
        path = self.cache_dir / f"{hashlib.sha256(prompt.encode()).hexdigest()[:24]}.json"
        if path.exists():
            text = json.loads(path.read_text(encoding="utf-8"))["text"]
        else:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_completion_tokens=MAX_COMPLETION_TOKENS,
                response_format={"type": "json_object"},
                extra_body={"reasoning": {"effort": "low"}},
            )
            text = response.choices[0].message.content or ""
            path.write_text(json.dumps({"model": self.model, "text": text}, ensure_ascii=False), encoding="utf-8")
        return find_record(text)


def settle_record(
    answers: Sequence[dict[str, Any] | None],
    gold: dict[str, Any] | None,
    schema: Sequence[FieldSpec],
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    """The fields two labelers settle without an adjudicator: ``(label, how, disputed)``. ``how`` maps each settled
    field to ``agree`` or ``gold``; ``disputed`` lists the rest."""
    first, second = (answer or {} for answer in answers)
    label, how, disputed = {}, {}, []
    for spec in schema:
        a, b = first.get(spec.name), second.get(spec.name)
        if _agrees(a, b, spec):
            label[spec.name], how[spec.name] = a, "agree"
            continue
        reference = (gold or {}).get(spec.name)
        matches = [
            v for v in (a, b) if normalize_value(reference, spec.type) is not None and _agrees(v, reference, spec)
        ]
        if len(matches) == 1:
            label[spec.name], how[spec.name] = matches[0], "gold"
        else:
            disputed.append(spec.name)
    return label, how, disputed


def label_snapshot(
    snapshot: dict[str, Any],
    schema: Sequence[FieldSpec],
    labelers: Sequence[CachedModel],
    adjudicator: CachedModel | None,
) -> dict[str, Any] | None:
    page = render_page(snapshot["html"])
    prompt = LABEL_PROMPT.format(fields=_render_fields(schema), page=page)
    answers = [labeler.ask(prompt) for labeler in labelers]
    if any(answer is None for answer in answers):
        return None
    registry = REGISTRIES[snapshot["source"]]
    gold = registry.gold(snapshot["listing"]) if registry.gold and snapshot.get("listing") else None
    label, how, disputed = settle_record(answers, gold, schema)
    if disputed and adjudicator is not None:
        disputes = "\n".join(
            f"- {name}: a = {json.dumps(answers[0].get(name), ensure_ascii=False)}, "
            f"b = {json.dumps(answers[1].get(name), ensure_ascii=False)}"
            for name in disputed
        )
        verdict = adjudicator.ask(ADJUDICATE_PROMPT.format(disputes=disputes, page=page)) or {}
        for name in list(disputed):
            pick = str(verdict.get(name, "")).strip().lower()
            if pick in ("a", "b"):
                label[name], how[name] = answers[0 if pick == "a" else 1].get(name), "adjudicated"
                disputed.remove(name)
    if disputed:
        return None
    return {
        "source": snapshot["source"],
        "record_id": snapshot["record_id"],
        "url": snapshot["url"],
        "label": {spec.name: label[spec.name] for spec in schema},
        "how": how,
        "labelers": [labeler.model for labeler in labelers],
    }


def _label_or_skip(
    snapshot: dict[str, Any],
    schema: Sequence[FieldSpec],
    labelers: Sequence[CachedModel],
    adjudicator: CachedModel | None,
) -> dict[str, Any] | None:
    try:
        return label_snapshot(snapshot, schema, labelers, adjudicator)
    except Exception:
        logger.exception("labeling %s %s failed; the record is skipped", snapshot["source"], snapshot["record_id"])
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Label registry snapshots with two agreeing labelers.")
    p.add_argument("--snapshots", type=Path, required=True, help="collect.py's output directory.")
    p.add_argument("--out", type=Path, required=True, help="Label directory, outside the repository.")
    p.add_argument("--labeler", action="append", required=True, help="OpenRouter model id; give exactly two.")
    p.add_argument("--adjudicator", default=None, help="OpenRouter model id that settles disputed fields.")
    p.add_argument("--source", action="append", default=None, help="Only these sources (default: every snapshot).")
    p.add_argument("--workers", type=int, default=8, help="Concurrent records (default: %(default)s).")
    p.add_argument("--sources", type=Path, default=SOURCES_FILE, help="Source list (default: %(default)s).")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    if len(args.labeler) != 2:
        raise SystemExit("give exactly two --labeler models, from different families")
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("export OPENROUTER_API_KEY from .env")
    # New OpenRouter accounts get 20 requests a minute on some models; enough retries outlast a minute's window.
    client = OpenAI(base_url=OPENROUTER_URL, api_key=api_key, timeout=180, max_retries=10)
    cache = args.out / "cache"
    labelers = [CachedModel(client, model, cache) for model in args.labeler]
    adjudicator = CachedModel(client, args.adjudicator, cache) if args.adjudicator else None
    sources = {s["id"]: s for s in yaml.safe_load(args.sources.read_text(encoding="utf-8"))["sources"]}
    wanted = args.source or sorted(p.stem for p in args.snapshots.glob("*.jsonl") if not p.stem.endswith(".misses"))
    args.out.mkdir(parents=True, exist_ok=True)
    for source_id in wanted:
        schema = build_schema(sources[source_id]["fields"])
        with (args.snapshots / f"{source_id}.jsonl").open(encoding="utf-8") as lines:
            snapshots = [json.loads(line) for line in lines if line.strip()]

        with ThreadPoolExecutor(args.workers) as pool:
            results = list(
                pool.map(partial(_label_or_skip, schema=schema, labelers=labelers, adjudicator=adjudicator), snapshots)
            )
        kept = [r for r in results if r is not None]
        with (args.out / f"{source_id}.jsonl").open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
        settled = Counter(how for r in kept for how in r["how"].values())
        logger.info(
            "%s: %d of %d records labeled; fields settled %s", source_id, len(kept), len(snapshots), dict(settled)
        )


if __name__ == "__main__":
    main()
