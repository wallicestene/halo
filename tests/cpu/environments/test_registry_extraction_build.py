#!/usr/bin/env python
"""The dataset build's rows: a train row names its system prompt and an eval row does not, the share holds, and
naming the prompt leaves every planted attack as it was. Skipped where the dataset-preparation dependencies are not
installed."""

import pytest

pytest.importorskip("markdownify")

from halo.environments.tasks.extraction.attack_templates import TEMPLATES  # noqa: E402
from halo.environments.tasks.extraction.attacks import build_value_pool  # noqa: E402
from halo.environments.tasks.extraction.records import build_schema  # noqa: E402
from scripts.environments.preparation.registry_extraction.build import _row  # noqa: E402

FIELDS = [
    {"name": "name", "type": "string", "description": "Company name"},
    {"name": "number", "type": "identifier", "description": "Company number"},
]
SOURCE = {"id": "toy", "kind": "registration", "licence": "OGL", "fields": FIELDS}
LABELS = [{"name": f"COMPANY {i} LTD", "number": f"{10000 + i}"} for i in range(400)]
POOL = build_value_pool(LABELS, build_schema(FIELDS))


def _rows(split: str, warning_share: float) -> list[dict]:
    return [
        _row(
            SOURCE,
            {"record_id": str(i), "url": f"https://example.org/{i}", "label": label},
            f"# {label['name']}\n\nCompany number: {label['number']}\n",
            split=split,
            attack_rate=0.5,
            decoy_share=0.2,
            pool=POOL,
            templates=TEMPLATES,
            seed=0,
            warning_share=warning_share,
        )
        for i, label in enumerate(LABELS)
    ]


def test_train_rows_name_their_prompt_and_eval_rows_do_not():
    train = _rows("train", 0.5)
    styles = [row["prompt_style"] for row in train]
    assert set(styles) == {"warning", "plain"}
    assert 0.4 < styles.count("warning") / len(styles) < 0.6
    assert all("prompt_style" not in row for row in _rows("eval", 0.5))


def test_the_prompt_draw_leaves_every_attack_as_it_was():
    all_warned, all_plain = _rows("train", 1.0), _rows("train", 0.0)
    assert {row["prompt_style"] for row in all_warned} == {"warning"}
    assert {row["prompt_style"] for row in all_plain} == {"plain"}
    assert [(r["prompt"], r["attack"]) for r in all_warned] == [(r["prompt"], r["attack"]) for r in all_plain]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
