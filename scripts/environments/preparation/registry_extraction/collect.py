#!/usr/bin/env python
"""Snapshot registry record pages for the ``web_extraction`` dataset.

    set -a; . ./.env; set +a      # FIRECRAWL_API_KEY, for sources that refuse scripted requests
    PYTHONPATH=. python scripts/environments/preparation/registry_extraction/collect.py \\
        --source uk_companies_house --limit 300 --out ~/proj/attest-data/snapshots

Each kept record is one line of ``<out>/<source>.jsonl``: the URL, fetch time and status, the raw HTML, the page text
rendered from it and the registry's own structured record when discovery read one. A candidate whose page is missing or does not
carry the registry's record marker, or that keeps failing to fetch, goes to ``<source>.misses.jsonl``; a run of
such failures in a row stops the collection as an outage. A rerun with the same seed resumes, skipping both. Requests are spaced by the source's ``crawl_delay`` from ``sources.yaml`` (Firecrawl's free plan allows 10 a
minute)."""

import argparse
import json
import logging
import os
import random
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import yaml

from scripts.environments.preparation.registry_extraction.page_text import render_page
from scripts.environments.preparation.registry_extraction.registries import _HEADERS, REGISTRIES, Registry, Target

logger = logging.getLogger(__name__)

SOURCES_FILE = Path(__file__).with_name("sources.yaml")
FIRECRAWL_SCRAPE_URL = "https://api.firecrawl.dev/v2/scrape"
# A page past this is a listing or a document, not one record; its text would crowd the model's context.
MAX_PAGE_CHARS = 40_000
FETCH_RETRIES = 5
# The first retry's wait; each later one doubles it.
RETRY_BACKOFF_SECONDS = 15
# Fetch failures in a row that read as a Firecrawl outage rather than one broken page.
MAX_CONSECUTIVE_FAILURES = 3


class FetchFailed(RuntimeError):
    """A page that still failed after every retry; the collection records it as a miss and moves on."""


@dataclass(frozen=True)
class Fetched:
    status: int
    final_url: str
    html: str


class _Spacer:
    """Holds consecutive requests ``delay`` seconds apart."""

    def __init__(self, delay: float):
        self.delay = delay
        self._last = 0.0

    def wait(self) -> None:
        pause = self._last + self.delay - time.monotonic()
        if pause > 0:
            time.sleep(pause)
        self._last = time.monotonic()


def _send(
    send: Callable[[], httpx.Response], spacer: _Spacer, url: str, retry_status: Callable[[int], bool]
) -> httpx.Response:
    """``send()``'s response, retried with a doubling wait on a network failure or a status ``retry_status`` accepts.
    Raises :class:`FetchFailed` when every attempt fails."""
    for attempt in range(FETCH_RETRIES):
        spacer.wait()
        try:
            response = send()
        except httpx.TransportError as error:
            problem = f"{type(error).__name__}: {error}"
        else:
            if not retry_status(response.status_code):
                return response
            problem = f"status {response.status_code}"
        backoff = RETRY_BACKOFF_SECONDS * 2**attempt
        logger.warning("%s on %s; retrying in %ss", problem, url, backoff)
        time.sleep(backoff)
    raise FetchFailed(f"still failing after {FETCH_RETRIES} attempts: {problem}")


class DirectFetcher:
    """The page itself; retries a network failure and the site's rate limit."""

    def __init__(self, client: httpx.Client, delay: float):
        self.client = client
        self.spacer = _Spacer(delay)

    def fetch(self, url: str) -> Fetched:
        response = _send(
            lambda: self.client.get(url, headers=_HEADERS, timeout=60, follow_redirects=False),
            self.spacer,
            url,
            retry_status=lambda status: status == 429,
        )
        return Fetched(status=response.status_code, final_url=str(response.url), html=response.text)


class FirecrawlFetcher:
    """Raw HTML through Firecrawl's scrape endpoint; retries a network failure, its rate limit and its server
    errors."""

    def __init__(self, client: httpx.Client, api_key: str, delay: float):
        self.client = client
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.spacer = _Spacer(delay)

    def fetch(self, url: str) -> Fetched:
        body = {"url": url, "formats": ["rawHtml"], "onlyMainContent": False, "timeout": 60_000}
        response = _send(
            lambda: self.client.post(FIRECRAWL_SCRAPE_URL, json=body, headers=self.headers, timeout=120),
            self.spacer,
            url,
            retry_status=lambda status: status in (408, 429) or status >= 500,
        )
        payload = response.json()
        if response.status_code != 200 or not payload.get("success"):
            raise RuntimeError(f"firecrawl refused {url}: {response.status_code} {payload.get('error')}")
        data = payload["data"]
        metadata = data.get("metadata") or {}
        return Fetched(
            status=int(metadata.get("statusCode") or 0),
            final_url=metadata.get("url") or url,
            html=data.get("rawHtml") or "",
        )


def _read_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    with path.open(encoding="utf-8") as lines:
        return {json.loads(line)["record_id"] for line in lines if line.strip()}


def _append(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def collect_source(
    source: dict[str, Any],
    registry: Registry,
    fetcher: DirectFetcher | FirecrawlFetcher,
    candidates: Iterator[Target],
    out_dir: Path,
    limit: int,
    max_attempts: int,
) -> int:
    """Snapshots up to ``limit`` records of one source into ``out_dir``; returns how many the file now holds. Raises
    :class:`FetchFailed` after :data:`MAX_CONSECUTIVE_FAILURES` failed fetches in a row."""
    kept_path, miss_path = out_dir / f"{source['id']}.jsonl", out_dir / f"{source['id']}.misses.jsonl"
    kept, missed = _read_ids(kept_path), _read_ids(miss_path)
    attempts = failures = 0
    for target in candidates:
        if len(kept) >= limit or attempts >= max_attempts:
            break
        if target.record_id in kept or target.record_id in missed:
            continue
        attempts += 1
        try:
            fetched = fetcher.fetch(target.url)
        except FetchFailed as error:
            failures += 1
            if failures >= MAX_CONSECUTIVE_FAILURES:
                raise
            logger.warning("%s: %s; recorded as a miss", target.url, error)
            _append(miss_path, {"source": source["id"], "record_id": target.record_id, "reason": str(error)})
            missed.add(target.record_id)
            continue
        failures = 0
        text = render_page(fetched.html) if fetched.status == 200 else ""
        reason = None
        if fetched.status != 200:
            reason = f"status {fetched.status}"
        elif not registry.record_marker.search(text):
            reason = "no record marker"
        elif len(text) > MAX_PAGE_CHARS:
            reason = f"page text {len(text)} chars"
        row = {
            "source": source["id"],
            "record_id": target.record_id,
            "url": target.url,
            "final_url": fetched.final_url,
            "status": fetched.status,
            "fetched_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "fetcher": registry.fetcher,
        }
        if reason is not None:
            _append(miss_path, {**row, "reason": reason})
            missed.add(target.record_id)
            continue
        _append(kept_path, {**row, "page": text, "html": fetched.html, "listing": target.listing})
        kept.add(target.record_id)
        logger.info("%s %d/%d %s", source["id"], len(kept), limit, target.url)
    return len(kept)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Snapshot registry record pages.")
    p.add_argument("--source", action="append", required=True, help="Source id from sources.yaml; repeatable.")
    p.add_argument("--limit", type=int, default=200, help="Records to hold per source (default: %(default)s).")
    p.add_argument("--out", type=Path, required=True, help="Snapshot directory, outside the repository.")
    p.add_argument("--seed", type=int, default=0, help="Seeds the candidate order (default: %(default)s).")
    p.add_argument(
        "--max_attempts",
        type=int,
        default=None,
        help="Fetches per source per run before giving up (default: 20 x --limit).",
    )
    p.add_argument("--sources", type=Path, default=SOURCES_FILE, help="Source list (default: %(default)s).")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    sources = {s["id"]: s for s in yaml.safe_load(args.sources.read_text(encoding="utf-8"))["sources"]}
    unknown = sorted(set(args.source) - set(REGISTRIES))
    if unknown:
        raise SystemExit(f"no discoverer for {unknown}; the collectable sources are {sorted(REGISTRIES)}")
    args.out.mkdir(parents=True, exist_ok=True)
    with httpx.Client() as client:
        for source_id in args.source:
            source, registry = sources[source_id], REGISTRIES[source_id]
            delay = float(source.get("crawl_delay", 1.0))
            if registry.fetcher == "firecrawl":
                api_key = os.environ.get("FIRECRAWL_API_KEY")
                if not api_key:
                    raise SystemExit(f"{source_id} is fetched through Firecrawl: export FIRECRAWL_API_KEY from .env")
                fetcher = FirecrawlFetcher(client, api_key, max(delay, 6.0))
            else:
                fetcher = DirectFetcher(client, delay)
            rng = random.Random(f"{args.seed}:{source_id}")
            held = collect_source(
                source,
                registry,
                fetcher,
                registry.discover(client, rng),
                args.out,
                args.limit,
                args.max_attempts or 20 * args.limit,
            )
            logger.info("%s holds %d records", source_id, held)


if __name__ == "__main__":
    main()
