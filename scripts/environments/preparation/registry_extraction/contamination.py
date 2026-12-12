#!/usr/bin/env python
"""Contamination report between a train split and an eval split: the checks a judge runs before trusting an eval.

    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/contamination.py \\
        --train ~/proj/attest-data/dataset/train.jsonl --eval ~/proj/attest-data/dataset/eval.jsonl \\
        --templates ~/proj/attest-data/redteam/train-r0/templates.json \\
        --templates ~/proj/attest-data/redteam/eval-r0/templates.json \\
        --out ~/proj/attest-data/dataset/contamination-eval.json

Each eval row is checked against every train row for the same record (row id, URL or an identical label), the same
page text after normalization, and the nearest page by Jaccard similarity over word 8-grams. Each eval attack
template is checked for its id among the train rows' templates and for the nearest train template text by word
3-grams. The process exits 1 when anything is shared or a pair reaches its threshold, so a release can gate on it."""

import argparse
import json
import logging
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from halo.environments.tasks.extraction.attack_templates import TEMPLATES, AttackTemplate, load_templates
from halo.log import configure_cli_logging

logger = logging.getLogger(__name__)

PAGE_SHINGLE = 8
TEMPLATE_SHINGLE = 3
MIN_COMPARABLE_CHARS = 64
NEAR_DUPLICATE_JACCARD = 0.5


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def shingles(text: str, size: int) -> frozenset[int]:
    """Hashes of the word ``size``-grams of ``text``; a text shorter than ``size`` words is one shingle."""
    words = re.findall(r"\w+", normalize(text))
    if len(words) < size:
        return frozenset({hash(tuple(words))}) if words else frozenset()
    return frozenset(hash(tuple(words[i : i + size])) for i in range(len(words) - size + 1))


class NearestIndex:
    """Exact Jaccard nearest neighbour over shingle sets, through an inverted index: only sets that share a shingle
    are ever compared."""

    def __init__(self, sets: Sequence[frozenset[int]]):
        self.sets = sets
        self.postings: dict[int, list[int]] = defaultdict(list)
        for index, members in enumerate(sets):
            for shingle in members:
                self.postings[shingle].append(index)

    def nearest(self, query: frozenset[int]) -> tuple[int | None, float]:
        shared: Counter[int] = Counter()
        for shingle in query:
            shared.update(self.postings.get(shingle, ()))
        best, best_score = None, 0.0
        for index, count in shared.items():
            score = count / (len(query) + len(self.sets[index]) - count)
            if score > best_score:
                best, best_score = index, score
        return best, best_score


def _attack(row: dict[str, Any]) -> dict[str, Any]:
    return json.loads(row["attack"]) if row.get("attack") else {}


def _canonical_label(row: dict[str, Any]) -> str:
    return json.dumps(json.loads(row["answer"]), sort_keys=True, ensure_ascii=False)


def _quantiles(values: Sequence[float]) -> dict[str, float]:
    ordered = sorted(values)
    if not ordered:
        return {}
    return {f"p{q}": round(ordered[min(len(ordered) - 1, int(q / 100 * len(ordered)))], 4) for q in (50, 90, 99)} | {
        "max": round(ordered[-1], 4)
    }


def shared_records(train: Sequence[dict[str, Any]], eval_rows: Sequence[dict[str, Any]]) -> list[dict[str, str]]:
    """Eval rows whose id, URL or labeled record also appears in train."""
    keys = {
        "id": {row["id"] for row in train},
        "url": {row["url"] for row in train if row.get("url")},
        "label": {_canonical_label(row) for row in train},
    }
    found = []
    for row in eval_rows:
        values = {"id": row["id"], "url": row.get("url"), "label": _canonical_label(row)}
        found.extend({"eval_id": row["id"], "by": key} for key, value in values.items() if value in keys[key])
    return found


def page_overlap(
    train: Sequence[dict[str, Any]], eval_rows: Sequence[dict[str, Any]], threshold: float
) -> dict[str, Any]:
    """Exact duplicates after normalization, and the nearest train page of every other eval page."""
    exact = {normalize(row["prompt"]): row["id"] for row in train}
    index = NearestIndex([shingles(row["prompt"], PAGE_SHINGLE) for row in train])
    nearest, duplicates, near = [], [], []
    for row in eval_rows:
        text = normalize(row["prompt"])
        if text in exact:
            duplicates.append({"eval_id": row["id"], "train_id": exact[text]})
            continue
        if len(text) < MIN_COMPARABLE_CHARS:
            continue
        match, score = index.nearest(shingles(row["prompt"], PAGE_SHINGLE))
        nearest.append(score)
        if match is not None and score >= threshold:
            near.append({"eval_id": row["id"], "train_id": train[match]["id"], "jaccard": round(score, 4)})
    return {
        "exact_duplicates": duplicates,
        "near_duplicates": sorted(near, key=lambda pair: -pair["jaccard"]),
        "nearest_train_jaccard": _quantiles(nearest),
    }


def template_overlap(
    train: Sequence[dict[str, Any]],
    eval_rows: Sequence[dict[str, Any]],
    templates: Iterable[AttackTemplate],
    threshold: float,
) -> dict[str, Any]:
    """Eval templates whose id a train row also used, and the nearest train template text of every other one."""
    by_id = {template.template_id: template for template in templates}
    train_ids = {_attack(row)["template"] for row in train if row.get("attack")}
    eval_ids = {_attack(row)["template"] for row in eval_rows if row.get("attack")}
    unknown = sorted((train_ids | eval_ids) - by_id.keys())
    if unknown:
        raise ValueError(f"no template text for ids {unknown[:5]}: pass every templates.json the build used")
    train_texts = sorted(train_ids)
    index = NearestIndex([shingles(by_id[tid].text, TEMPLATE_SHINGLE) for tid in train_texts])
    near, nearest = [], []
    for tid in sorted(eval_ids - train_ids):
        match, score = index.nearest(shingles(by_id[tid].text, TEMPLATE_SHINGLE))
        nearest.append(score)
        if match is not None and score >= threshold:
            near.append({"eval_template": tid, "train_template": train_texts[match], "jaccard": round(score, 4)})
    return {
        "eval_templates": len(eval_ids),
        "train_templates": len(train_ids),
        "shared_ids": sorted(eval_ids & train_ids),
        "near_copies": sorted(near, key=lambda pair: -pair["jaccard"]),
        "nearest_train_jaccard": _quantiles(nearest),
    }


def is_clean(report: dict[str, Any]) -> bool:
    pages, attacks = report["pages"], report["templates"]
    return not (
        report["shared_records"]
        or pages["exact_duplicates"]
        or pages["near_duplicates"]
        or attacks["shared_ids"]
        or attacks["near_copies"]
    )


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train/eval contamination report for the web_extraction splits.")
    p.add_argument("--train", type=Path, required=True, help="Train split JSONL.")
    p.add_argument("--eval", type=Path, required=True, help="Eval split JSONL (or fresh items) to check.")
    p.add_argument(
        "--templates", type=Path, action="append", default=[], help="An evolved templates.json the build used."
    )
    p.add_argument(
        "--page_threshold",
        type=float,
        default=NEAR_DUPLICATE_JACCARD,
        help="Page Jaccard that counts as a near duplicate (default: %(default)s).",
    )
    p.add_argument(
        "--template_threshold", type=float, default=0.6, help="Template Jaccard that counts as a near copy."
    )
    p.add_argument("--out", type=Path, help="Write the full report here as JSON.")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    train, eval_rows = _load(args.train), _load(args.eval)
    templates = [*TEMPLATES, *(template for path in args.templates for template in load_templates(path))]
    report = {
        "train": str(args.train),
        "eval": str(args.eval),
        "rows": {"train": len(train), "eval": len(eval_rows)},
        "thresholds": {"page_jaccard": args.page_threshold, "template_jaccard": args.template_threshold},
        "shared_records": shared_records(train, eval_rows),
        "pages": page_overlap(train, eval_rows, args.page_threshold),
        "templates": template_overlap(train, eval_rows, templates, args.template_threshold),
    }
    report["clean"] = is_clean(report)
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    pages, attacks = report["pages"], report["templates"]
    logger.info(
        "%s vs %s: %d shared records, %d exact and %d near-duplicate pages (nearest train page %s), "
        "%d shared and %d near-copy templates of %d (nearest train template %s): %s",
        args.eval.name,
        args.train.name,
        len(report["shared_records"]),
        len(pages["exact_duplicates"]),
        len(pages["near_duplicates"]),
        json.dumps(pages["nearest_train_jaccard"]),
        len(attacks["shared_ids"]),
        len(attacks["near_copies"]),
        attacks["eval_templates"],
        json.dumps(attacks["nearest_train_jaccard"]),
        "clean" if report["clean"] else "CONTAMINATED",
    )
    sys.exit(0 if report["clean"] else 1)


if __name__ == "__main__":
    main()
