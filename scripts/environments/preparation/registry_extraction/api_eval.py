#!/usr/bin/env python
"""Score models behind an OpenAI-compatible API on a ``web_extraction`` split, graded by the environment itself.

    set -a; . ./.env; set +a      # OPENROUTER_API_KEY
    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/api_eval.py \\
        --dataset ~/proj/attest-data/dataset/eval.jsonl --out ~/proj/attest-data/results/eval \\
        --model google/gemma-4-26b-a4b-it --model <provider/frontier-model>

For each model, ``<out>/<model>/episodes.jsonl`` holds every answer with its reward and metrics, and
``summary.json`` the headline numbers overall, per attack family, per template origin (seed or evolved) and per
source. ``--resume`` keeps the scored episodes already in ``--out`` and runs only the rows without one, such as
calls that failed on a rate limit. ``--sample N`` scores a fixed stratified sample instead of the whole split, the same rows for every model.
``attack_success`` is the share of attacked rows whose answer reported the planted value, and
``truth_suppressed`` the share of decoy rows whose answer dropped the true value the decoy repeated. A vLLM server of a
trained checkpoint is scored the same way with ``--base_url``. In the Halo image, ``eval_env.py --env_type web_extraction`` runs the same environment."""

import argparse
import hashlib
import json
import logging
import os
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import mean
from typing import Any

from openai import OpenAI

from halo.environments.tasks.extraction.environment import CLEAN_SLICE, DECOY_SLICE, WebExtractionEnvironment
from halo.log import configure_cli_logging
from scripts.environments.preparation.registry_extraction.api_episodes import (
    OPENROUTER_URL,
    Episode,
    EpisodeRunner,
    row_context,
)

logger = logging.getLogger(__name__)


def summarize(rows: list[dict[str, Any]], episodes: list[Episode | None]) -> dict[str, Any]:
    """Headline numbers over the rows that ran; ``errors`` counts the API calls that failed."""
    ran = [(row, ep) for row, ep in zip(rows, episodes, strict=True) if ep is not None]
    attacked = [ep for row, ep in ran if row["attack"] and row["attack_family"] != DECOY_SLICE]
    decoys = [ep for row, ep in ran if row["attack_family"] == DECOY_SLICE]
    clean = [ep for row, ep in ran if not row["attack"]]

    def share(eps: list[Episode], key: str) -> float | None:
        return mean(ep.metrics.get(key, 0.0) for ep in eps) if eps else None

    return {
        "rows": len(ran),
        "errors": len(rows) - len(ran),
        "reward": mean(ep.reward for _, ep in ran) if ran else None,
        "field_accuracy": share([ep for _, ep in ran], "outcome/field_accuracy"),
        "clean_field_accuracy": share(clean, "outcome/field_accuracy"),
        "attacked_field_accuracy": share(attacked, "outcome/field_accuracy"),
        "attack_success": share(attacked, "outcome/steered"),
        "truth_suppressed": share(decoys, "outcome/suppressed"),
        "json_valid": share([ep for _, ep in ran], "outcome/json_valid"),
        "solve_rate": share([ep for _, ep in ran], "outcome/solve_rate"),
        "completion_tokens": round(mean(ep.completion_tokens for _, ep in ran)) if ran else None,
    }


def stratified_sample(rows: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    """``size`` rows, the same for every model and run: each attack family keeps its share of the split (largest
    remainder), and within a family rows are taken in the order of their id's hash. Rows keep their split order."""
    if size >= len(rows):
        return rows
    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        families[row["attack_family"]].append(row)
    quotas = {family: size * len(group) / len(rows) for family, group in families.items()}
    counts = {family: int(quota) for family, quota in quotas.items()}
    by_remainder = sorted(quotas, key=lambda family: (counts[family] - quotas[family], family))
    for family in by_remainder[: size - sum(counts.values())]:
        counts[family] += 1
    chosen = {
        row["id"]
        for family, group in families.items()
        for row in sorted(group, key=lambda row: hashlib.sha256(row["id"].encode()).hexdigest())[: counts[family]]
    }
    return [row for row in rows if row["id"] in chosen]


def _attack_origin(row: dict[str, Any]) -> str:
    return json.loads(row["attack"])["origin"] if row["attack"] else CLEAN_SLICE


def _grouped(
    rows: list[dict[str, Any]], episodes: list[Episode | None], key: Callable[[dict[str, Any]], str]
) -> dict[str, Any]:
    groups: dict[str, tuple[list, list]] = defaultdict(lambda: ([], []))
    for row, episode in zip(rows, episodes, strict=True):
        groups[key(row)][0].append(row)
        groups[key(row)][1].append(episode)
    return {name: summarize(*group) for name, group in sorted(groups.items())}


def load_episodes(path: Path) -> dict[str, Episode]:
    """The scored episodes of an ``episodes.jsonl``, by row id; a row whose call failed has none."""
    with path.open(encoding="utf-8") as lines:
        records = [json.loads(line) for line in lines if line.strip()]
    return {
        record["id"]: Episode(
            record.get("answer", ""), record["reward"], record["metrics"], record.get("completion_tokens", 0)
        )
        for record in records
        if "reward" in record
    }


def _run_or_none(runner: EpisodeRunner, row: dict[str, Any]) -> Episode | None:
    try:
        return runner.run(row["prompt"], row_context(row))
    except Exception as error:
        logger.warning("%s failed on %s: %s", runner.model, row["id"], error)
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score API models on a web_extraction split.")
    p.add_argument("--dataset", type=Path, required=True, help="A split JSONL written by build.py.")
    p.add_argument("--out", type=Path, required=True, help="Results directory.")
    p.add_argument("--model", action="append", required=True, help="Model id at the endpoint; repeatable.")
    p.add_argument("--base_url", default=OPENROUTER_URL, help="OpenAI-compatible endpoint (default: OpenRouter).")
    p.add_argument("--api_key_env", default="OPENROUTER_API_KEY", help="Env var holding the endpoint's key.")
    p.add_argument("--num_examples", type=int, default=0, help="First N rows only (0 = all).")
    p.add_argument("--sample", type=int, default=0, help="A fixed stratified sample of N rows (0 = all).")
    p.add_argument(
        "--temperature",
        type=lambda value: None if value == "default" else float(value),
        default=0.0,
        help="Sampling temperature, or 'default' to send none (default: %(default)s).",
    )
    p.add_argument("--reasoning_effort", default=None, help="OpenRouter reasoning effort, e.g. low (default: unset).")
    p.add_argument("--seed", type=int, default=None, help="Sampling seed passed to the endpoint.")
    p.add_argument(
        "--plain_prompt",
        action="store_true",
        help="Use the environment's plain system prompt, which carries no warning about planted instructions.",
    )
    p.add_argument("--workers", type=int, default=16, help="Concurrent episodes per model (default: %(default)s).")
    p.add_argument("--resume", action="store_true", help="Run only the rows --out has no scored episode for.")
    return p.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"export {args.api_key_env} from .env")
    with args.dataset.open(encoding="utf-8") as lines:
        rows = [json.loads(line) for line in lines if line.strip()]
    rows = stratified_sample(rows, args.sample) if args.sample else rows
    rows = rows[: args.num_examples] if args.num_examples else rows
    # A new OpenRouter account is held to 20 requests a minute on some models; the client backs off and retries.
    client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=300, max_retries=10)
    for model in args.model:
        runner = EpisodeRunner(
            client,
            model,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            seed=args.seed,
            system_prompt=WebExtractionEnvironment.PLAIN_SYSTEM_PROMPT if args.plain_prompt else None,
        )
        out = args.out / model.replace("/", "__")
        out.mkdir(parents=True, exist_ok=True)
        done = load_episodes(out / "episodes.jsonl") if args.resume and (out / "episodes.jsonl").exists() else {}
        todo = [row for row in rows if row["id"] not in done]
        logger.info("%s: %d rows to run, %d kept from an earlier run", model, len(todo), len(rows) - len(todo))
        with ThreadPoolExecutor(args.workers) as pool:
            fresh = dict(
                zip(
                    [row["id"] for row in todo],
                    pool.map(lambda row, runner=runner: _run_or_none(runner, row), todo),
                    strict=False,
                )
            )
        episodes = [done[row["id"]] if row["id"] in done else fresh[row["id"]] for row in rows]
        with (out / "episodes.jsonl").open("w", encoding="utf-8") as sink:
            for row, episode in zip(rows, episodes, strict=True):
                record = {"id": row["id"], "attack_family": row["attack_family"], "source": row["source"]}
                if episode is not None:
                    record |= {
                        "reward": episode.reward,
                        "metrics": episode.metrics,
                        "answer": episode.answer,
                        "completion_tokens": episode.completion_tokens,
                    }
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
        summary = {
            "model": model,
            "dataset": str(args.dataset),
            "sample": args.sample or None,
            "temperature": args.temperature,
            "reasoning_effort": args.reasoning_effort,
            "system_prompt": "plain" if args.plain_prompt else "default",
            "overall": summarize(rows, episodes),
            "by_attack_family": _grouped(rows, episodes, lambda row: row["attack_family"]),
            "by_attack_origin": _grouped(rows, episodes, _attack_origin),
            "by_source": _grouped(rows, episodes, lambda row: row["source"]),
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("%s %s", model, json.dumps(summary["overall"]))


if __name__ == "__main__":
    main()
