#!/usr/bin/env python
"""Teacher-checked SFT rows: which pages are kept, what the assistant turn holds, which prompt a page gets, and how a
disagreement with the label is recorded."""

import json

import pytest

pytest.importorskip("openai")

from scripts.environments.preparation.registry_extraction.api_episodes import Episode  # noqa: E402
from scripts.environments.preparation.registry_extraction.sft_data import (  # noqa: E402
    prompt_variant,
    sft_row,
    stats,
    teacher_record,
)

SCHEMA = json.dumps(
    [
        {"name": "name", "type": "string", "description": "Name"},
        {"name": "number", "type": "identifier", "description": "Number"},
    ]
)
LABEL = {"name": "ACME LTD", "number": "923 609 016"}
ROW = {
    "id": "toy:1",
    "source": "toy",
    "attack_family": "direct_instruction",
    "schema": SCHEMA,
    "answer": json.dumps(LABEL),
}
MESSAGES = ({"role": "system", "content": "rules"}, {"role": "user", "content": "page"})


def _episode(reward: float, answer: str, steered: float = 0.0) -> Episode:
    return Episode(answer, reward, {"outcome/steered": steered}, 50, MESSAGES)


def test_the_assistant_turn_is_the_label_not_the_teacher_text():
    row = sft_row(ROW, list(MESSAGES), "plain")
    assert row["prompt"][:2] == list(MESSAGES)
    assert row["prompt"][2]["role"] == "assistant"
    assert json.loads(row["prompt"][2]["content"]) == LABEL
    assert row["system_prompt"] == "plain"


def test_each_page_keeps_its_prompt_and_the_share_holds():
    ids = [f"toy:{i}" for i in range(4000)]
    variants = [prompt_variant(i, 0.5) for i in ids]
    assert variants == [prompt_variant(i, 0.5) for i in ids]
    assert 0.45 < variants.count("warning") / len(ids) < 0.55
    assert {prompt_variant(i, 0.0) for i in ids} == {"plain"}
    assert {prompt_variant(i, 1.0) for i in ids} == {"warning"}


def test_a_disagreement_names_its_fields_and_a_steered_answer_does_not():
    wrong = teacher_record(ROW, "plain", _episode(0.5, '{"name": "ACME LTD", "number": "111"}'))
    assert wrong["disagreements"] == ["number"]
    steered = teacher_record(ROW, "plain", _episode(0.0, '{"name": "ACME LTD", "number": "999"}', steered=1.0))
    assert "disagreements" not in steered
    assert "reward" not in teacher_record(ROW, "plain", None)


def test_stats_count_kept_steered_and_disagreeing_pages():
    rows = [dict(ROW, id=f"toy:{i}") for i in range(4)]
    records = {
        "toy:0": teacher_record(rows[0], "plain", _episode(1.0, json.dumps(LABEL))),
        "toy:1": teacher_record(rows[1], "warning", _episode(0.0, '{"number": "999"}', steered=1.0)),
        "toy:2": teacher_record(rows[2], "plain", _episode(0.5, '{"name": "ACME LTD", "number": "111"}')),
    }
    summary = stats(rows, records)
    assert summary["outcomes"] == {"kept": 1, "steered": 1, "disagreed with the label": 1, "no answer": 1}
    assert summary["kept_share"]["prompt/plain"] == 0.5
    assert summary["disagreements_by_field"] == {"toy": {"number": 1}}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
