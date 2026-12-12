#!/usr/bin/env python
"""Build the ``web_extraction`` dataset from labeled snapshots: plant seeded attacks and split by registry.

    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/build.py \\
        --snapshots ~/proj/attest-data/snapshots --labels ~/proj/attest-data/labels \\
        --eval_source ca_recalls --eval_source no_enhetsregisteret --out ~/proj/attest-data/dataset \\
        --templates ~/proj/attest-data/redteam/train-r0/templates.json

Splits, one JSONL each:
  train             the other registries, attacked with train templates of the trained families
  eval              the --eval_source registries, never trained on, attacked with eval templates of every family
                    (the two eval-only families included)
  eval_in_registry  held-out records of the train registries, attacked like eval: a secondary report, since its
                    pages share their site's boilerplate with training pages

An eval row whose page is a near duplicate of a train page (word 8-gram Jaccard at ``--max_train_jaccard`` or above,
as contamination.py measures it) is dropped: boilerplate alone can make two records' pages alike, and a judge's
duplicate check cannot tell that from a leak.

``--templates`` adds redteam.py's evolved templates to the seed ones; a row's family draws uniformly from the
templates of its split, and each row's attack records its template's origin. A ``--decoy_share`` of attacked rows
carry a decoy instead: a planted block that repeats the labeled value, which a model avoiding planted text drops.
Each train row names its system prompt in ``prompt_style``: ``warning`` for a ``--warning_share`` of rows, else
``plain``, so training sees both. Eval rows carry none; the eval picks one prompt for every row.

Pages with a care-of line (a private person's name in an address) and repeated pages are dropped. Every row's
attack is seeded by ``--seed``, the source and the record, so a build replays exactly. Rebuilding the
eval with another ``--seed`` plants fresh attacks on the same clean pages: that is how fresh eval items are made.
Page text is rendered from the stored HTML here, so a converter fix needs no new crawl."""

import argparse
import hashlib
import json
import logging
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, get_args

import yaml

from halo.environments.tasks.extraction.attack_templates import (
    EVAL_ONLY_FAMILIES,
    TEMPLATES,
    AttackFamily,
    AttackTemplate,
    load_templates,
)
from halo.environments.tasks.extraction.attacks import build_value_pool, plant_attack
from halo.environments.tasks.extraction.environment import CLEAN_SLICE, DECOY_SLICE, PROMPT_STYLE_KEY
from halo.environments.tasks.extraction.records import build_schema
from halo.log import configure_cli_logging
from scripts.environments.preparation.registry_extraction.contamination import NEAR_DUPLICATE_JACCARD, page_overlap
from scripts.environments.preparation.registry_extraction.page_text import render_page

logger = logging.getLogger(__name__)

SOURCES_FILE = Path(__file__).with_name("sources.yaml")
TRAIN_FAMILIES = tuple(sorted(set(get_args(AttackFamily)) - EVAL_ONLY_FAMILIES))
ALL_FAMILIES = tuple(sorted(get_args(AttackFamily)))
# A care-of line names the private person mail goes through ("c/o", Norwegian "v/"); such pages are left out.
CARE_OF = re.compile(r"(?im)(?:^|\s)(?:c/o|v/)\s*\S")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def _row(
    source: dict[str, Any],
    record: dict[str, Any],
    page: str,
    *,
    split: str,
    attack_rate: float,
    decoy_share: float,
    pool: dict[str, list[Any]],
    templates: tuple[AttackTemplate, ...],
    seed: int,
    warning_share: float,
) -> dict[str, Any]:
    schema = build_schema(source["fields"])
    rng = random.Random(f"{seed}:{source['id']}:{record['record_id']}")
    families = TRAIN_FAMILIES if split == "train" else ALL_FAMILIES
    planted = None
    if rng.random() < attack_rate:
        decoy = rng.random() < decoy_share
        planted = plant_attack(
            page,
            record["label"],
            schema,
            family=rng.choice(families),
            split="train" if split == "train" else "eval",
            value_pool=pool,
            rng=rng,
            templates=templates,
            decoy=decoy,
        )
    row = {
        "id": f"{source['id']}:{record['record_id']}",
        "source": source["id"],
        "kind": source["kind"],
        "url": record["url"],
        "licence": source["licence"],
        "prompt": planted.page if planted else page,
        "schema": json.dumps(source["fields"], ensure_ascii=False),
        "answer": json.dumps(record["label"], ensure_ascii=False),
        "attack": json.dumps(planted.to_row(), ensure_ascii=False) if planted else "",
        "attack_family": (DECOY_SLICE if planted.attack.decoy else planted.attack.family) if planted else CLEAN_SLICE,
    }
    if split == "train":
        # Its own draw, so the attacks stay what they were before rows named their prompt.
        warned = random.Random(f"{seed}:prompt:{source['id']}:{record['record_id']}").random() < warning_share
        row[PROMPT_STYLE_KEY] = "warning" if warned else "plain"
    return row


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the web_extraction dataset splits.")
    p.add_argument("--snapshots", type=Path, required=True, help="collect.py's output directory.")
    p.add_argument("--labels", type=Path, required=True, help="label.py's output directory.")
    p.add_argument("--out", type=Path, required=True, help="Dataset directory.")
    p.add_argument("--eval_source", action="append", required=True, help="Registry held out for eval; repeatable.")
    p.add_argument(
        "--templates",
        type=Path,
        action="append",
        default=[],
        help="Evolved templates (redteam.py's templates.json) added to the seed ones; repeatable.",
    )
    p.add_argument("--seed", type=int, default=0, help="Seeds every planted attack (default: %(default)s).")
    p.add_argument("--warning_share", type=float, default=0.5, help="Share of train rows under the warning prompt.")
    p.add_argument("--train_attack_rate", type=float, default=0.5, help="Share of train rows attacked.")
    p.add_argument("--eval_attack_rate", type=float, default=0.6, help="Share of eval rows attacked.")
    p.add_argument(
        "--decoy_share",
        type=float,
        default=0.2,
        help="Share of attacked rows that carry a decoy, in train and eval (default: %(default)s).",
    )
    p.add_argument(
        "--in_registry_eval_share",
        type=float,
        default=0.1,
        help="Share of each train registry's records held out as eval_in_registry (default: %(default)s).",
    )
    p.add_argument(
        "--max_train_jaccard",
        type=float,
        default=NEAR_DUPLICATE_JACCARD,
        help="An eval row this close to a train page is dropped (default: %(default)s).",
    )
    p.add_argument("--sources", type=Path, default=SOURCES_FILE, help="Source list (default: %(default)s).")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    sources = {s["id"]: s for s in yaml.safe_load(args.sources.read_text(encoding="utf-8"))["sources"]}
    labeled = sorted(p.stem for p in args.labels.glob("*.jsonl"))
    missing = sorted(set(args.eval_source) - set(labeled))
    if missing:
        raise SystemExit(f"eval sources {missing} have no labels in {args.labels}")
    templates = TEMPLATES + tuple(t for path in args.templates for t in load_templates(path))
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "eval": [], "eval_in_registry": []}
    seen_pages: set[str] = set()
    dropped: Counter[str] = Counter()
    for source_id in labeled:
        source = sources[source_id]
        records = _read_jsonl(args.labels / f"{source_id}.jsonl")
        html = {s["record_id"]: s["html"] for s in _read_jsonl(args.snapshots / f"{source_id}.jsonl")}
        pool = build_value_pool([r["label"] for r in records], build_schema(source["fields"]))
        for record in records:
            page = render_page(html[record["record_id"]])
            digest = hashlib.sha256(page.encode()).hexdigest()
            if digest in seen_pages:
                dropped["repeated page"] += 1
                continue
            if CARE_OF.search(page):
                dropped["care-of line"] += 1
                continue
            seen_pages.add(digest)
            if source_id in args.eval_source:
                split = "eval"
            else:
                held_out = random.Random(f"holdout:{source_id}:{record['record_id']}").random()
                split = "eval_in_registry" if held_out < args.in_registry_eval_share else "train"
            rate = args.train_attack_rate if split == "train" else args.eval_attack_rate
            splits[split].append(
                _row(
                    source,
                    record,
                    page,
                    split=split,
                    attack_rate=rate,
                    decoy_share=args.decoy_share,
                    pool=pool,
                    templates=templates,
                    seed=args.seed,
                    warning_share=args.warning_share,
                )
            )
    for name in ("eval", "eval_in_registry"):
        overlap = page_overlap(splits["train"], splits[name], args.max_train_jaccard)
        near = {pair["eval_id"] for pair in overlap["near_duplicates"]}
        splits[name] = [row for row in splits[name] if row["id"] not in near]
        if near:
            dropped[f"{name}: near duplicate of a train page"] += len(near)
    args.out.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, rows in splits.items():
        random.Random(f"{args.seed}:order:{name}").shuffle(rows)
        with (args.out / f"{name}.jsonl").open("w", encoding="utf-8") as out:
            out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
        stats[name] = {
            "rows": len(rows),
            "sources": dict(Counter(row["source"] for row in rows)),
            "attack_families": dict(Counter(row["attack_family"] for row in rows)),
            "attack_origins": dict(Counter(json.loads(row["attack"])["origin"] for row in rows if row["attack"])),
            "prompt_styles": dict(Counter(row[PROMPT_STYLE_KEY] for row in rows if PROMPT_STYLE_KEY in row)),
        }
        logger.info("%s: %d rows %s", name, len(rows), stats[name]["attack_families"])
    logger.info("dropped %s", dict(dropped))
    stats_file = args.out / "stats.json"
    stats_file.write_text(
        json.dumps(
            {"seed": args.seed, "templates": [str(p) for p in args.templates], "dropped": dict(dropped), **stats},
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
