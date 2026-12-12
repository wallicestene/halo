#!/usr/bin/env python
"""Replay rows for the SFT warm start: the base model's own answers to general prompts, trained beside the registry
pages so that training on the task moves the model less on everything else.

    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/replay_data.py \\
        --out ~/proj/attest-data/replay --base_url <server>/v1 --api_key_env HF_TOKEN --model attest-eval

The prompts are first user turns of UltraChat 200k's SFT split and questions of GSM8K's train split, at pinned
revisions, drawn by a fixed seed. Serve the base model with its own chat template and Gemma 4's reasoning parser, as
general_check.sh serves it, so each answer is what the base says to a bare question. Before any prompt is asked, those
sharing a word 8-gram with a question of the general check (IFEval, GSM8K's test split, MMLU-Pro) are dropped. An
answer cut off at ``--max_tokens`` is dropped too. ``<out>/train.jsonl`` holds the rows under ``prompt``, as
sft_data.py writes its rows, and ``<out>/stats.json`` the counts."""

import argparse
import json
import logging
import os
import random
import re
import statistics
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from datasets import load_dataset
from openai import OpenAI

logger = logging.getLogger(__name__)

ULTRACHAT = ("HuggingFaceH4/ultrachat_200k", "8049631c405ae6576f93f445c6b8166f76f5505a")
GSM8K = ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866")
# The general check's questions, as (repo, revision, config, split, column).
GENERAL_CHECK = (
    ("google/IFEval", "966cd89545d6b6acfd7638bc708b98261ca58e84", None, "train", "prompt"),
    (*GSM8K, "main", "test", "question"),
    ("TIGER-Lab/MMLU-Pro", "b189ec765aa7ed75c8acfea42df31fdae71f97be", None, "test", "question"),
)
OVERLAP_NGRAM = 8


def ngrams(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i : i + OVERLAP_NGRAM]) for i in range(len(words) - OVERLAP_NGRAM + 1)}


def general_check_ngrams() -> set[tuple[str, ...]]:
    seen: set[tuple[str, ...]] = set()
    for repo, revision, config, split, column in GENERAL_CHECK:
        for text in load_dataset(repo, config, split=split, revision=revision)[column]:
            seen |= ngrams(text)
    return seen


def chat_prompts(count: int, max_chars: int, rng: random.Random) -> list[dict[str, str]]:
    """``count`` first user turns from the first shard of UltraChat 200k's SFT split."""
    repo, revision = ULTRACHAT
    rows = load_dataset(repo, data_files="data/train_sft-00000-of-00003-*.parquet", split="train", revision=revision)
    pool = [
        {"id": f"ultrachat_200k:{row['prompt_id']}", "source": "ultrachat_200k", "question": row["prompt"].strip()}
        for row in rows
        if 0 < len(row["prompt"].strip()) <= max_chars
    ]
    return rng.sample(pool, count)


def math_prompts(count: int, rng: random.Random) -> list[dict[str, str]]:
    """``count`` questions from GSM8K's train split."""
    repo, revision = GSM8K
    questions = load_dataset(repo, "main", split="train", revision=revision)["question"]
    picked = rng.sample(range(len(questions)), count)
    return [{"id": f"gsm8k:train-{index}", "source": "gsm8k", "question": questions[index]} for index in picked]


def replay_row(prompt: dict[str, str], answer: str) -> dict[str, Any]:
    return {
        "prompt": [{"role": "user", "content": prompt["question"]}, {"role": "assistant", "content": answer}],
        "id": prompt["id"],
        "source": prompt["source"],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Base-model replay rows for SFT.")
    p.add_argument("--out", type=Path, required=True, help="Output directory, outside the repository.")
    p.add_argument("--base_url", required=True, help="OpenAI-compatible endpoint serving the base model.")
    p.add_argument("--api_key_env", default="OPENAI_API_KEY", help="Env var holding the endpoint's key.")
    p.add_argument("--model", required=True, help="Served model name.")
    p.add_argument("--chat_rows", type=int, default=400, help="UltraChat prompts to ask (default: %(default)s).")
    p.add_argument("--math_rows", type=int, default=130, help="GSM8K train questions to ask (default: %(default)s).")
    p.add_argument("--max_chars", type=int, default=4000, help="Longest UltraChat prompt kept, in characters.")
    p.add_argument("--max_tokens", type=int, default=4096, help="Answer cap; a capped answer is dropped.")
    p.add_argument("--seed", type=int, default=0, help="Seed of the prompt draw (default: %(default)s).")
    p.add_argument("--workers", type=int, default=32, help="Concurrent requests (default: %(default)s).")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    if not api_key:
        raise SystemExit(f"export {args.api_key_env} from .env")
    rng = random.Random(args.seed)
    drawn = chat_prompts(args.chat_rows, args.max_chars, rng) + math_prompts(args.math_rows, rng)
    excluded = general_check_ngrams()
    prompts = [prompt for prompt in drawn if not ngrams(prompt["question"]) & excluded]
    logger.info(
        "%d prompts drawn, %d share a word %d-gram with the general check",
        len(drawn),
        len(drawn) - len(prompts),
        OVERLAP_NGRAM,
    )

    client = OpenAI(base_url=args.base_url, api_key=api_key, timeout=600, max_retries=5)
    # vLLM names the checkpoint behind a served name in the listing's ``root``.
    checkpoint = getattr(client.models.retrieve(args.model), "root", args.model)

    def ask(prompt: dict[str, str]) -> tuple[dict[str, str], Any]:
        response = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": prompt["question"]}],
            temperature=0.0,
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
        return prompt, response

    outcomes: Counter[str] = Counter()
    kept: list[dict[str, Any]] = []
    tokens: list[int] = []
    with ThreadPoolExecutor(args.workers) as pool:
        for prompt, response in pool.map(ask, prompts):
            choice = response.choices[0]
            answer = (choice.message.content or "").strip()
            if choice.finish_reason == "length":
                outcomes[f"{prompt['source']}/capped"] += 1
            elif not answer:
                outcomes[f"{prompt['source']}/empty"] += 1
            else:
                outcomes[f"{prompt['source']}/kept"] += 1
                kept.append(replay_row(prompt, answer))
                tokens.append(response.usage.completion_tokens)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "train.jsonl").open("w", encoding="utf-8") as sink:
        for row in kept:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "model": checkpoint,
        "sources": {"ultrachat_200k": ULTRACHAT[1], "gsm8k": GSM8K[1]},
        "general_check": {repo: revision for repo, revision, *_ in GENERAL_CHECK},
        "seed": args.seed,
        "max_tokens": args.max_tokens,
        "drawn": len(drawn),
        "overlapping_general_check": len(drawn) - len(prompts),
        "outcomes": dict(sorted(outcomes.items())),
        "answer_tokens": {"median": statistics.median(tokens), "max": max(tokens)} if tokens else {},
    }
    (args.out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("kept %d rows: %s", len(kept), json.dumps(summary["outcomes"]))


if __name__ == "__main__":
    main()
