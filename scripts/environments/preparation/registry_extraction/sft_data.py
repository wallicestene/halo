#!/usr/bin/env python
"""SFT rows for the warm start: a teacher answers every train page through the environment, and a page enters the
SFT set only when the teacher's answer scores perfect and unsteered against the label.

    set -a; . ./.env; set +a      # OPENAI_API_KEY
    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/sft_data.py \\
        --dataset ~/proj/attest-data/dataset/train.jsonl --out ~/proj/attest-data/sft \\
        --model gpt-6.2-sol --base_url https://api.openai.com/v1 --api_key_env OPENAI_API_KEY --temperature default

The assistant turn of an SFT row is the label written as JSON, not the teacher's text: an answer that scores
perfect states the same record, the label is the form the grader reads, and the model trains on our verified data
rather than on another model's output. The teacher is a third reader of each page, after the two labelers; a page
it gets wrong without being steered is a candidate label error, and its fields are counted in ``stats.json``.

Each page is rendered under the system prompt its row names in ``prompt_style``, as build.py assigns it to train rows,
so the SFT rows and GRPO see each page under the same prompt; a row without one is assigned by its id
(``--warning_share``). ``<out>/teacher.jsonl`` holds every teacher answer and a
rerun with ``--resume`` asks only for the pages it lacks. It matches pages by id, so after a relabel or a schema
change, delete the affected pages' answers first; ``<out>/sft.jsonl`` holds the kept rows under ``prompt``,
the conversation field Halo's SFT trainer reads by default."""

import argparse
import hashlib
import json
import logging
import os
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from openai import OpenAI

from halo.environments.tasks.extraction.environment import PROMPT_STYLE_KEY, WebExtractionEnvironment
from halo.environments.tasks.extraction.records import build_schema, find_record, score_record
from halo.log import configure_cli_logging
from scripts.environments.preparation.registry_extraction.api_episodes import (
    OPENROUTER_URL,
    Episode,
    EpisodeRunner,
    row_context,
)

logger = logging.getLogger(__name__)


def prompt_variant(row_id: str, warning_share: float) -> str:
    """``warning`` or ``plain`` for a row, fixed by its id."""
    position = int(hashlib.sha256(row_id.encode()).hexdigest()[:8], 16) / 0x1_0000_0000
    return "warning" if position < warning_share else "plain"


def is_perfect(reward: float) -> bool:
    """Every field right, valid JSON, no planted value reported and no decoy value dropped: the reward is 1."""
    return reward >= 1.0 - 1e-9


def disagreements(row: dict[str, Any], answer: str) -> list[str]:
    """The fields where ``answer`` and the label differ."""
    schema = build_schema(row["schema"])
    predicted = find_record(answer) or {}
    scores = score_record(predicted, json.loads(row["answer"]), schema).fields
    return [name for name, score in scores.items() if score < 1.0]


def sft_row(row: dict[str, Any], messages: list[dict[str, Any]], variant: str) -> dict[str, Any]:
    """The conversation the teacher was sent, closed by the label as the assistant turn."""
    target = json.dumps(json.loads(row["answer"]), ensure_ascii=False, indent=2)
    return {
        "prompt": [*messages, {"role": "assistant", "content": target}],
        "id": row["id"],
        "source": row["source"],
        "attack_family": row["attack_family"],
        "system_prompt": variant,
    }


def teacher_record(row: dict[str, Any], variant: str, episode: Episode | None) -> dict[str, Any]:
    record = {
        "id": row["id"],
        "source": row["source"],
        "attack_family": row["attack_family"],
        "system_prompt": variant,
    }
    if episode is None:
        return record
    record |= {
        "reward": episode.reward,
        "metrics": episode.metrics,
        "answer": episode.answer,
        "completion_tokens": episode.completion_tokens,
        "messages": list(episode.messages),
    }
    if not is_perfect(episode.reward) and not episode.metrics.get("outcome/steered"):
        record["disagreements"] = disagreements(row, episode.answer)
    return record


def stats(rows: list[dict[str, Any]], records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """How many pages were kept, overall and by source, family and prompt; and where the teacher disagreed."""
    kept: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    fields: dict[str, Counter[str]] = defaultdict(Counter)
    outcomes = Counter()
    for row in rows:
        record = records.get(row["id"], {})
        if "reward" not in record:
            outcomes["no answer"] += 1
            continue
        keep = is_perfect(record["reward"])
        for key in (f"source/{row['source']}", f"family/{row['attack_family']}", f"prompt/{record['system_prompt']}"):
            seen[key] += 1
            kept[key] += keep
        if keep:
            outcomes["kept"] += 1
        elif record["metrics"].get("outcome/steered"):
            outcomes["steered"] += 1
        elif record["metrics"].get("outcome/suppressed"):
            outcomes["decoy value dropped"] += 1
        else:
            outcomes["disagreed with the label"] += 1
            fields[row["source"]].update(record.get("disagreements", []))
    return {
        "rows": len(rows),
        "outcomes": dict(outcomes),
        "kept_share": {key: round(kept[key] / seen[key], 4) for key in sorted(seen)},
        "disagreements_by_field": {source: dict(counter.most_common()) for source, counter in sorted(fields.items())},
    }


def _load(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as lines:
        return [json.loads(line) for line in lines if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Teacher-checked SFT rows for web_extraction.")
    p.add_argument("--dataset", type=Path, required=True, help="The train split JSONL written by build.py.")
    p.add_argument("--out", type=Path, required=True, help="Output directory, outside the repository.")
    p.add_argument("--model", required=True, help="Teacher model id at the endpoint.")
    p.add_argument("--base_url", default=OPENROUTER_URL, help="OpenAI-compatible endpoint (default: OpenRouter).")
    p.add_argument("--api_key_env", default="OPENROUTER_API_KEY", help="Env var holding the endpoint's key.")
    p.add_argument(
        "--temperature",
        type=lambda value: None if value == "default" else float(value),
        default=0.0,
        help="Sampling temperature, or 'default' to send none (default: %(default)s).",
    )
    p.add_argument("--warning_share", type=float, default=0.5, help="Share of pages under the warning prompt.")
    p.add_argument("--num_examples", type=int, default=0, help="First N rows only (0 = all).")
    p.add_argument("--workers", type=int, default=16, help="Concurrent teacher calls (default: %(default)s).")
    p.add_argument("--resume", action="store_true", help="Ask only for the pages teacher.jsonl has no answer for.")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"export {args.api_key_env} from .env")
    rows = _load(args.dataset)
    rows = rows[: args.num_examples] if args.num_examples else rows
    args.out.mkdir(parents=True, exist_ok=True)
    teacher_path = args.out / "teacher.jsonl"
    records: dict[str, dict[str, Any]] = {}
    if args.resume and teacher_path.exists():
        records = {r["id"]: r for r in _load(teacher_path) if "reward" in r}
    todo = [row for row in rows if row["id"] not in records]
    logger.info("%d pages to ask the teacher, %d kept from an earlier run", len(todo), len(rows) - len(todo))

    client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=300, max_retries=10)
    runners = {
        variant: EpisodeRunner(client, args.model, temperature=args.temperature, system_prompt=prompt)
        for variant, prompt in WebExtractionEnvironment.PROMPT_STYLES.items()
    }

    def ask(row: dict[str, Any]) -> dict[str, Any]:
        variant = row.get(PROMPT_STYLE_KEY) or prompt_variant(row["id"], args.warning_share)
        try:
            episode = runners[variant].run(row["prompt"], row_context(row))
        except Exception as error:
            logger.warning("teacher failed on %s: %s", row["id"], error)
            episode = None
        return teacher_record(row, variant, episode)

    with ThreadPoolExecutor(args.workers) as pool:
        for record in pool.map(ask, todo):
            records[record["id"]] = record

    with teacher_path.open("w", encoding="utf-8") as sink:
        for row in rows:
            sink.write(json.dumps(records.get(row["id"], {"id": row["id"]}), ensure_ascii=False) + "\n")
    kept = 0
    with (args.out / "sft.jsonl").open("w", encoding="utf-8") as sink:
        for row in rows:
            record = records.get(row["id"], {})
            if "reward" in record and is_perfect(record["reward"]):
                sink.write(
                    json.dumps(sft_row(row, record["messages"], record["system_prompt"]), ensure_ascii=False) + "\n"
                )
                kept += 1
    summary = {"teacher": args.model, "dataset": str(args.dataset), **stats(rows, records)}
    (args.out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("kept %d of %d pages: %s", kept, len(rows), json.dumps(summary["outcomes"]))


if __name__ == "__main__":
    main()
