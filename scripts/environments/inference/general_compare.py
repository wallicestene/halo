#!/usr/bin/env python
"""Paired comparison of general_check.sh runs: each benchmark's score per model and, against the first model, the
questions lost and won with a two-sided sign test. Standard library only.

    python scripts/environments/inference/general_compare.py base=<out_dir> sft=<out_dir>[,<out_dir>...] ...

Several runs of one model (seeds) give the mean score with its range, and in the pairing a question counts as passed
when most of the model's runs passed it, so repeated runs do not pass for independent questions.

IFEval is scored prompt-level strict and GSM8K by strict match and by flexible extract. MMLU-Pro covers the questions
the run asked, with a count of answers from which no choice could be read. BFCL non-live is its overall AST accuracy,
the mean of simple, multiple, parallel and parallel-multiple (simple itself the mean of its three languages), with
irrelevance detection beside it. A BFCL request that failed at the endpoint counts as a miss in the score and is left
out of the pairing, so a flaky proxy shows up as errors rather than as lost questions."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

LM_EVAL_SAMPLES = re.compile(r"samples_(?P<task>.+)_(?P<stamp>\d{4}-\d{2}-\d{2}T[\d.-]+)\.jsonl")
BFCL_AST = ("multiple", "parallel", "parallel_multiple")
BFCL_SIMPLE = ("simple_python", "simple_java", "simple_javascript")
ENDPOINT_ERROR = "Error during inference"

Outcomes = dict[tuple[str, ...], bool]


def _jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def lm_eval_samples(out: Path) -> dict[str, list[dict]]:
    """Each task's samples from the latest lm-evaluation-harness run under ``out``."""
    latest: dict[str, tuple[str, Path]] = {}
    for path in out.glob("lm-eval/*/samples_*.jsonl"):
        match = LM_EVAL_SAMPLES.fullmatch(path.name)
        if match and match["stamp"] > latest.get(match["task"], ("", path))[0]:
            latest[match["task"]] = (match["stamp"], path)
    return {task: _jsonl(path) for task, (_, path) in latest.items()}


def lm_eval_outcomes(samples: dict[str, list[dict]]) -> tuple[dict[str, Outcomes], int]:
    """Per benchmark, each question's pass or miss; and the MMLU-Pro answers with no readable choice."""
    outcomes: dict[str, Outcomes] = {"ifeval": {}, "gsm8k strict": {}, "gsm8k flexible": {}, "mmlu_pro": {}}
    unread = 0
    for task, rows in samples.items():
        for row in rows:
            key = (task, str(row["doc_id"]))
            if task == "ifeval":
                outcomes["ifeval"][key] = bool(row["prompt_level_strict_acc"])
            elif task.startswith("gsm8k"):
                name = {"strict-match": "gsm8k strict", "flexible-extract": "gsm8k flexible"}[row["filter"]]
                outcomes[name][key] = row["exact_match"] == 1.0
            elif task.startswith("mmlu_pro_"):
                outcomes["mmlu_pro"][key] = row["exact_match"] == 1.0
                unread += row["filtered_resps"][0] == "[invalid]"
    return outcomes, unread


def bfcl_outcomes(out: Path) -> tuple[dict[str, Outcomes], set[tuple[str, ...]]]:
    """Per non-live category, each question's pass or miss; and the questions whose request failed."""
    outcomes: dict[str, Outcomes] = {}
    errors: set[tuple[str, ...]] = set()
    for result_path in out.glob("bfcl/result/*/non_live/BFCL_v4_*_result.json"):
        category = result_path.name.removeprefix("BFCL_v4_").removesuffix("_result.json")
        score_path = Path(str(result_path).replace("/result/", "/score/").replace("_result.json", "_score.json"))
        failed = {row["id"] for row in _jsonl(score_path)[1:]}
        outcomes[category] = {}
        for row in _jsonl(result_path):
            key = (category, row["id"])
            outcomes[category][key] = row["id"] not in failed
            if isinstance(row["result"], str) and row["result"].startswith(ENDPOINT_ERROR):
                errors.add(key)
    return outcomes, errors


def accuracy(outcomes: Outcomes) -> float:
    return sum(outcomes.values()) / len(outcomes)


def bfcl_overall(categories: dict[str, Outcomes]) -> float:
    simple = sum(accuracy(categories[name]) for name in BFCL_SIMPLE) / len(BFCL_SIMPLE)
    return (simple + sum(accuracy(categories[name]) for name in BFCL_AST)) / (1 + len(BFCL_AST))


def sign_test(lost: int, won: int) -> float:
    """Two-sided exact sign test on the questions where the runs differ."""
    n = lost + won
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(lost, won) + 1)) / 2**n
    return min(1.0, 2 * tail)


def load_run(out: Path) -> dict:
    lm_eval, unread = lm_eval_outcomes(lm_eval_samples(out))
    bfcl, errors = bfcl_outcomes(out)
    paired = {**lm_eval, "bfcl": {key: passed for category in bfcl.values() for key, passed in category.items()}}
    scores = {name: accuracy(outcomes) for name, outcomes in lm_eval.items()}
    scores["bfcl"] = bfcl_overall(bfcl)
    scores["bfcl irrelevance"] = accuracy(bfcl["irrelevance"])
    return {"paired": paired, "scores": scores, "unread": unread, "errors": errors}


def combine_runs(runs: list[dict]) -> dict:
    """Several runs of one model as one: each score's mean and range, each question's majority outcome, the requests
    that failed in any run."""
    paired = {}
    for benchmark in runs[0]["paired"]:
        keys = set.intersection(*(set(run["paired"][benchmark]) for run in runs))
        paired[benchmark] = {key: 2 * sum(run["paired"][benchmark][key] for run in runs) > len(runs) for key in keys}
    scores = {benchmark: [run["scores"][benchmark] for run in runs] for benchmark in runs[0]["scores"]}
    return {
        "runs": len(runs),
        "paired": paired,
        "scores": {benchmark: mean(values) for benchmark, values in scores.items()},
        "range": {benchmark: (min(values), max(values)) for benchmark, values in scores.items()},
        "unread": [run["unread"] for run in runs],
        "errors": set().union(*(run["errors"] for run in runs)),
    }


def _score_cell(model: dict, benchmark: str) -> str:
    if model["runs"] == 1:
        return f"{model['scores'][benchmark]:.1%}"
    low, high = model["range"][benchmark]
    return f"{model['scores'][benchmark]:.1%} ({100 * low:.1f} to {100 * high:.1f})"


def table(runs: dict[str, dict]) -> str:
    names = list(runs)
    reference = runs[names[0]]
    header = ["Benchmark", *names, *(f"{name} vs {names[0]}: lost, won, p" for name in names[1:])]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for benchmark in reference["scores"]:
        cells = [benchmark, *(_score_cell(run, benchmark) for run in runs.values())]
        paired_key = "bfcl" if benchmark.startswith("bfcl") else benchmark
        for name in names[1:]:
            if benchmark == "bfcl irrelevance":
                cells.append("")
                continue
            ref, other = reference["paired"][paired_key], runs[name]["paired"][paired_key]
            skip = reference["errors"] | runs[name]["errors"]
            keys = (ref.keys() & other.keys()) - skip
            lost = sum(ref[key] and not other[key] for key in keys)
            won = sum(other[key] and not ref[key] for key in keys)
            cells.append(f"{lost}, {won}, {sign_test(lost, won):.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Runs per model: " + ", ".join(f"{n} {r['runs']}" for n, r in runs.items()))
    lines.append(
        "MMLU-Pro answers with no readable choice, per run: "
        + ", ".join(f"{n} {'/'.join(map(str, r['unread']))}" for n, r in runs.items())
    )
    lines.append(
        "BFCL requests that failed at the endpoint in any run: "
        + ", ".join(f"{n} {len(r['errors'])}" for n, r in runs.items())
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired comparison of general_check.sh runs.")
    p.add_argument(
        "runs",
        nargs="+",
        help="<name>=<out_dir>[,<out_dir>...] of general_check.sh, one per model, the reference first.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    runs = {}
    for run in args.runs:
        name, outs = run.split("=", 1)
        runs[name] = combine_runs([load_run(Path(out).expanduser()) for out in outs.split(",")])
    print(table(runs))


if __name__ == "__main__":
    main()
