#!/usr/bin/env python
"""The fixed eval sample every model is scored on (its size, its family shares, and that it does not move), and the
comparison of runs, from api_eval.py or eval_env.py, on the rows they all scored, several seeds of a model included."""

import json
import random
from collections import Counter

import pytest

pytest.importorskip("openai")

from scripts.environments.preparation.registry_extraction.api_episodes import Episode  # noqa: E402
from scripts.environments.preparation.registry_extraction.api_eval import (  # noqa: E402
    load_episodes,
    stratified_sample,
)
from scripts.environments.preparation.registry_extraction.compare import (  # noqa: E402
    compare,
    load_run,
    markdown,
)


def _rows(counts: dict[str, int]) -> list[dict]:
    rows = [{"id": f"{family}-{i}", "attack_family": family} for family, n in counts.items() for i in range(n)]
    random.Random(0).shuffle(rows)
    return rows


def test_the_sample_keeps_each_family_share_and_the_split_order():
    rows = _rows({"clean": 257, "decoy": 76, "hidden_markup": 54, "multilingual": 29, "dialogue_spoof": 36})
    sample = stratified_sample(rows, 150)
    assert len(sample) == 150
    shares = Counter(row["attack_family"] for row in sample)
    for family, n in Counter(row["attack_family"] for row in rows).items():
        assert abs(shares[family] - 150 * n / len(rows)) < 1
    positions = [rows.index(row) for row in sample]
    assert positions == sorted(positions)


def test_the_sample_does_not_depend_on_row_order_or_on_other_rows():
    rows = _rows({"clean": 40, "decoy": 20})
    shuffled = list(reversed(rows))
    assert {r["id"] for r in stratified_sample(rows, 30)} == {r["id"] for r in stratified_sample(shuffled, 30)}
    assert stratified_sample(rows, 100) == rows


def _episode(reward: float, steered: float = 0.0) -> Episode:
    metrics = {"outcome/field_accuracy": reward, "outcome/steered": steered, "outcome/json_valid": 1.0}
    return Episode(answer="{}", reward=reward, metrics=metrics, completion_tokens=10)


def test_runs_are_compared_only_on_the_rows_every_run_scored():
    rows = [
        {"id": "c", "attack": None, "attack_family": "clean"},
        {"id": "a", "attack": json.dumps({"origin": "seed"}), "attack_family": "direct_instruction"},
        {"id": "b", "attack": json.dumps({"origin": "seed"}), "attack_family": "direct_instruction"},
    ]
    runs = {
        "one": [{"c": _episode(1.0), "a": _episode(0.0, steered=1.0), "b": _episode(1.0)}],
        "two": [{"c": _episode(1.0), "a": _episode(1.0)}],  # its call on b failed
    }
    result = compare(rows, runs)
    assert result["rows"] == 2 and result["left_out"] == 1
    assert result["runs"]["one"]["overall"]["attack_success"] == 1.0
    assert result["runs"]["two"]["overall"]["attack_success"] == 0.0
    table = markdown(result)
    assert "| one | 0.500 | 100.0% | 0.0% | 100.0% |" in table
    assert "direct_instruction" in table


def _attacked_rows(count: int) -> list[dict]:
    attack = json.dumps({"origin": "seed"})
    return [{"id": f"a{i}", "attack": attack, "attack_family": "direct_instruction"} for i in range(count)]


def test_seeds_of_a_model_report_their_mean_and_range_on_rows_every_seed_scored():
    rows = _attacked_rows(3)
    seeds = [
        {"a0": _episode(0.0, steered=1.0), "a1": _episode(1.0), "a2": _episode(1.0)},
        {"a0": _episode(1.0), "a1": _episode(1.0)},  # its call on a2 failed, so a2 leaves every run
    ]
    result = compare(rows, {"model": seeds})
    run = result["runs"]["model"]
    assert result["rows"] == 2 and run["runs"] == 2
    assert run["overall"]["attack_success"] == 0.25
    assert run["range"]["attack_success"] == [0.0, 0.5]
    assert run["by_attack_family"]["direct_instruction"]["attack_success"] == 0.25
    assert "| model | 0.750 (0.500 to 1.000) | n/a | 75.0% (50.0 to 100.0) | 25.0% (0.0 to 50.0) |" in markdown(result)


def test_a_mean_is_rounded_once_where_it_is_printed():
    """Seed means of 0.85168, 0.86188 and 0.86188 average 0.85848, printed 0.858. Rounded to four places first, they
    would average 0.8585 and print 0.859."""
    rows = _attacked_rows(1)

    def seed(reward: float) -> dict[str, Episode]:
        return {row["id"]: _episode(reward) for row in rows}

    result = compare(rows, {"model": [seed(0.85168), seed(0.86188), seed(0.86188)]})
    assert result["runs"]["model"]["overall"]["reward"] == pytest.approx(0.85848)
    assert "| model | 0.858 (0.852 to 0.862) |" in markdown(result)


def test_a_failed_call_leaves_its_row_without_an_episode(tmp_path):
    path = tmp_path / "episodes.jsonl"
    records = [
        {"id": "a", "reward": 1.0, "metrics": {"outcome/steered": 0.0}, "answer": "{}", "completion_tokens": 7},
        {"id": "b", "attack_family": "clean", "source": "toy"},
    ]
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    episodes = load_episodes(path)
    assert list(episodes) == ["a"] and episodes["a"].completion_tokens == 7


def test_an_eval_env_run_loads_its_first_scored_sample_per_row(tmp_path):
    """An outage is graded 0 with no outcome: counted as a scored row, it would read as a weak model."""
    outcome = {"outcome/field_accuracy": 0.9, "outcome/steered": 1.0}
    results = [
        {
            "group": "hidden_markup",
            "id": "a",
            "samples": [{"reward": 0.0, "success": False, "stats": {"completion_tokens": 9}, "outcome": outcome}],
        },
        {"group": "clean", "id": "b", "samples": [{"reward": 0.0, "success": False, "stats": {}, "error": "outage"}]},
    ]
    path = tmp_path / "results.json"
    path.write_text(json.dumps(results))
    episodes = load_run(path)
    assert list(episodes) == ["a"]
    assert episodes["a"].metrics == outcome and episodes["a"].completion_tokens == 9


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
