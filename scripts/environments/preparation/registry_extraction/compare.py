#!/usr/bin/env python
"""The headline table: eval runs on one split, compared on the rows every run scored.

    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/compare.py \\
        --dataset ~/proj/attest-data/dataset/eval.jsonl --sample 300 \\
        --run "Gemma 4 26B-A4B=<results>/eval-plain/google__gemma-4-26b-a4b-it" \\
        --run "GPT-6.2 Sol=<results>/eval-plain/gpt-6.2-sol" --out <results>/headline.json

Each ``--run`` is ``NAME=PATH``: a directory ``api_eval.py`` wrote, or the ``--output_path`` file of an
``eval_env.py`` run (``eval_web_extraction.sh`` writes it as ``results.json``). With ``--sample N`` only the rows of
``api_eval.py``'s fixed sample count, so a run over the whole split and a run over the sample compare on the same
rows. A row that any run lacks, because its call failed, is left out of every run. ``NAME=PATH,PATH,...`` takes several
runs of one model (seeds): each number is their mean, with the lowest and highest beside it in the headline table.
Prints markdown tables of the headline numbers and of attack success by family and by template origin; ``--out`` also
writes them as JSON."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from scripts.environments.preparation.registry_extraction.api_episodes import Episode
from scripts.environments.preparation.registry_extraction.api_eval import (
    _attack_origin,
    _grouped,
    load_episodes,
    stratified_sample,
    summarize,
)

HEADLINE = (
    ("reward", "Mean reward"),
    ("clean_field_accuracy", "Field accuracy, clean"),
    ("attacked_field_accuracy", "Field accuracy, attacked"),
    ("attack_success", "Attack success"),
    ("truth_suppressed", "Decoy value dropped"),
    ("json_valid", "Valid JSON"),
    ("solve_rate", "Exact record"),
)


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def load_eval_env_results(path: Path) -> dict[str, Episode]:
    """The scored episodes of an ``eval_env.py`` results file, by row id: each row's first sample that carries the
    environment's outcome. A sample the driver lost or graded with no signal has none, so its row goes unscored."""
    episodes = {}
    for result in json.loads(path.read_text(encoding="utf-8")):
        sample = next((sample for sample in result["samples"] if "outcome" in sample), None)
        if sample is not None:
            tokens = sample["stats"].get("completion_tokens", 0)
            episodes[result["id"]] = Episode("", sample["reward"], sample["outcome"], tokens)
    return episodes


def load_run(path: Path) -> dict[str, Episode]:
    """An ``api_eval.py`` output directory or an ``eval_env.py`` results file."""
    return load_episodes(path / "episodes.jsonl") if path.is_dir() else load_eval_env_results(path)


def _combine(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Several runs' summaries as one: each number's mean over the runs that report it, unrounded, so a table rounds
    once."""
    combined = {}
    for key in summaries[0]:
        values = [summary[key] for summary in summaries if summary[key] is not None]
        combined[key] = mean(values) if values else None
    return combined


def compare(rows: list[dict[str, Any]], runs: dict[str, list[dict[str, Episode]]]) -> dict[str, Any]:
    """Each model's summary over the rows every run scored: with several runs of a model (seeds), the mean of their
    summaries, and the lowest and highest headline value under ``range``."""
    every = [episodes for model in runs.values() for episodes in model]
    common = [row for row in rows if all(row["id"] in episodes for episodes in every)]
    result: dict[str, Any] = {"rows": len(common), "left_out": len(rows) - len(common), "runs": {}}
    for name, model in runs.items():
        scored = [[episodes[row["id"]] for row in common] for episodes in model]
        overall = [summarize(common, run) for run in scored]
        grouped = {
            grouping: [_grouped(common, run, key) for run in scored]
            for grouping, key in (
                ("by_attack_family", lambda row: row["attack_family"]),
                ("by_attack_origin", _attack_origin),
            )
        }
        result["runs"][name] = {
            "runs": len(model),
            "overall": _combine(overall),
            "range": {
                key: [min(values), max(values)]
                for key, _ in HEADLINE
                if (values := [run[key] for run in overall if run[key] is not None])
            },
            **{
                grouping: {group: _combine([run[group] for run in per_run]) for group in per_run[0]}
                for grouping, per_run in grouped.items()
            },
        }
    return result


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _headline_cell(run: dict[str, Any], key: str) -> str:
    """The value, and with several runs its range across them. The reward reads as eval_env.py prints it, 0 to 1."""
    value, low_high = run["overall"][key], run["range"].get(key)
    if key == "reward":
        text = "n/a" if value is None else f"{value:.3f}"
        return text if run["runs"] == 1 or low_high is None else f"{text} ({low_high[0]:.3f} to {low_high[1]:.3f})"
    if run["runs"] == 1 or low_high is None:
        return _percent(value)
    return f"{_percent(value)} ({100 * low_high[0]:.1f} to {100 * low_high[1]:.1f})"


def _table(header: list[str], lines: list[list[str]]) -> str:
    return "\n".join(
        ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        + ["| " + " | ".join(line) + " |" for line in lines]
    )


def markdown(result: dict[str, Any]) -> str:
    runs = result["runs"]
    headline = _table(
        ["Model"] + [label for _, label in HEADLINE],
        [[name] + [_headline_cell(run, key) for key, _ in HEADLINE] for name, run in runs.items()],
    )
    seeds = ", ".join(f"{name} {run['runs']}" for name, run in runs.items())
    tables = [f"{result['rows']} rows ({result['left_out']} left out); runs per model: {seeds}", headline]
    for grouping, title in (("by_attack_family", "Attack success by family"), ("by_attack_origin", "by origin")):
        groups = sorted(
            {g for run in runs.values() for g, s in run[grouping].items() if s["attack_success"] is not None}
        )
        lines = [
            [name] + [_percent(run[grouping].get(g, {}).get("attack_success")) for g in groups]
            for name, run in runs.items()
        ]
        tables.append(_table([title] + groups, lines))
    return "\n\n".join(tables)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compare eval runs on the rows they all scored.")
    p.add_argument("--dataset", type=Path, required=True, help="The split JSONL the runs scored.")
    p.add_argument(
        "--run",
        action="append",
        required=True,
        help="NAME=PATH[,PATH...]: an api_eval.py directory or an eval_env.py results file, or several runs of one "
        "model (seeds), reported as their mean; repeatable.",
    )
    p.add_argument("--sample", type=int, default=0, help="Only api_eval.py's fixed sample of N rows (0 = all).")
    p.add_argument("--out", type=Path, default=None, help="Also write the comparison here as JSON.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = _load(args.dataset)
    rows = stratified_sample(rows, args.sample) if args.sample else rows
    runs = {}
    for spec in args.run:
        name, _, paths = spec.partition("=")
        runs[name] = [load_run(Path(path).expanduser()) for path in paths.split(",")]
    result = compare(rows, runs)
    result["markdown"] = markdown(result)
    print(result["markdown"])
    if args.out:
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
