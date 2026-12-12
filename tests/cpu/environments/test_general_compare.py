#!/usr/bin/env python
"""general_compare.py over several runs of one model: the mean score with its range, and in the pairing each
question's majority outcome, with a request that failed in any run left out."""

import pytest

from scripts.environments.inference.general_compare import combine_runs, table


def _run(passed: list[bool], errors: frozenset[tuple[str, ...]] = frozenset()) -> dict:
    return {
        "paired": {"ifeval": {("ifeval", str(i)): ok for i, ok in enumerate(passed)}},
        "scores": {"ifeval": sum(passed) / len(passed)},
        "unread": 0,
        "errors": set(errors),
    }


def test_runs_of_a_model_pair_by_majority_and_score_by_their_mean():
    model = combine_runs([_run([True, True, False]), _run([True, False, False]), _run([False, False, True])])
    assert model["paired"]["ifeval"] == {("ifeval", "0"): True, ("ifeval", "1"): False, ("ifeval", "2"): False}
    assert model["scores"]["ifeval"] == pytest.approx(4 / 9)
    assert model["range"]["ifeval"] == (1 / 3, 2 / 3)


def test_the_table_pairs_majorities_and_leaves_out_a_failed_request():
    reference = combine_runs([_run([True, False, True, False])])
    failed = frozenset({("ifeval", "3")})
    other = combine_runs(
        [_run([True, True, True, True]), _run([False, True, True, True], failed), _run([True, True, False, True])]
    )
    text = table({"base": reference, "ours": other})
    # Question 1 is won, question 3 failed at the endpoint once, so it is not won.
    assert "| ifeval | 50.0% | 83.3% (75.0 to 100.0) | 0, 1, 1.000 |" in text
    assert "in any run: base 0, ours 1" in text


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
