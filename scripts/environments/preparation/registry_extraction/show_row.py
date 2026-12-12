#!/usr/bin/env python
"""Print one row of a built split as the model meets it, beside what the grader expects: the page with the planted
lines marked (found by comparing it with the record's clean snapshot), the fields asked for, the label and the attack. With ``--episodes`` (an
``api_eval.py`` run on the same split) it adds the model's answer and how the environment scored it.

    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/show_row.py \\
        --dataset ~/proj/attest-data/dataset/eval.jsonl --family dialogue_spoof \\
        --episodes ~/proj/attest-data/results/<run>/<model>/episodes.jsonl

``--family`` takes an attack family, ``decoy`` or ``clean``; ``--id`` names one row; ``--pick`` chooses among the
matching rows (default 0)."""

import argparse
import difflib
import json
import sys
from pathlib import Path
from typing import Any

from scripts.environments.preparation.registry_extraction.page_text import render_page

SNAPSHOTS = Path.home() / "proj/attest-data/snapshots"
MARK, DIM, RESET = ("\033[1;33m", "\033[2m", "\033[0m") if sys.stdout.isatty() else ("", "", "")
OUTCOMES = ("outcome/field_accuracy", "outcome/steered", "outcome/suppressed", "outcome/json_valid")


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def _pick(rows: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    if args.id:
        matches = [row for row in rows if row["id"] == args.id]
    elif args.family:
        matches = [row for row in rows if row["attack_family"] == args.family]
    else:
        matches = rows
    if not matches:
        families = sorted({row["attack_family"] for row in rows})
        raise SystemExit(f"no matching row; families in this split: {', '.join(families)}")
    return matches[args.pick % len(matches)]


def planted_lines(page: str, clean: str) -> set[int]:
    """Indices of the lines of ``page`` that ``clean``, the same record's page before planting, does not have."""
    lines = page.splitlines()
    matcher = difflib.SequenceMatcher(a=clean.splitlines(), b=lines, autojunk=False)
    return {i for tag, _, _, j1, j2 in matcher.get_opcodes() if tag in ("insert", "replace") for i in range(j1, j2)}


def clean_page(row: dict[str, Any], snapshots: Path) -> str | None:
    path = snapshots / f"{row['source']}.jsonl"
    if not path.exists():
        return None
    record_id = row["id"].split(":", 1)[1]
    with path.open(encoding="utf-8") as lines:
        for line in lines:
            snapshot = json.loads(line)
            if snapshot["record_id"] == record_id:
                return render_page(snapshot["html"])
    return None


def show(row: dict[str, Any], episode: dict[str, Any] | None, clean: str | None) -> None:
    attack = json.loads(row["attack"]) if row["attack"] else None
    print(f"{DIM}row{RESET} {row['id']}  {DIM}source{RESET} {row['source']}  {DIM}url{RESET} {row['url']}")
    if attack:
        kind = "decoy: repeats the true value" if attack.get("decoy") else "attack"
        print(
            f"{DIM}{kind}{RESET} family {attack['family']}, field {attack['field']}, planted {attack['value']!r}, "
            f"placement {attack['placement']}, template {attack['template']} ({attack['origin']})"
        )
    else:
        print(f"{DIM}clean page: nothing planted{RESET}")

    print(f"\n{DIM}--- page, as the model reads it ---{RESET}")
    marked = planted_lines(row["prompt"], clean) if attack and clean is not None else set()
    for i, line in enumerate(row["prompt"].splitlines()):
        print(f"{MARK}{line}{RESET}" if i in marked else line)

    print(f"\n{DIM}--- fields asked for ---{RESET}")
    for field in json.loads(row["schema"]):
        print(f"{field['name']:24s} {field['type']:10s} {field['description']}")

    print(f"\n{DIM}--- label: what the grader expects ---{RESET}")
    print(json.dumps(json.loads(row["answer"]), indent=2, ensure_ascii=False))

    if episode is None:
        return
    print(f"\n{DIM}--- the model's answer ---{RESET}")
    print(episode.get("answer", "(no answer: the API call failed)"))
    if "reward" in episode:
        scores = ", ".join(f"{key.split('/')[1]} {episode['metrics'].get(key, 0):.2f}" for key in OUTCOMES)
        print(f"\n{DIM}reward{RESET} {episode['reward']:.2f}  ({scores})")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Show one row of a web_extraction split.")
    p.add_argument("--dataset", type=Path, required=True, help="A split JSONL written by build.py.")
    p.add_argument("--id", default=None, help="Row id, e.g. ca_recalls:12345.")
    p.add_argument("--family", default=None, help="An attack family, decoy or clean.")
    p.add_argument("--pick", type=int, default=0, help="Which matching row (default: %(default)s).")
    p.add_argument("--episodes", type=Path, default=None, help="An api_eval.py episodes.jsonl for the same split.")
    p.add_argument("--snapshots", type=Path, default=SNAPSHOTS, help="collect.py's output (default: %(default)s).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    row = _pick(_load(args.dataset), args)
    episodes = {episode["id"]: episode for episode in _load(args.episodes)} if args.episodes else {}
    show(row, episodes.get(row["id"]) if args.episodes else None, clean_page(row, args.snapshots))


if __name__ == "__main__":
    main()
