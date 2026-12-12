#!/usr/bin/env python
"""The page collector: a network failure is retried, a page that keeps failing becomes a miss and the collection
goes on, and a run of failures stops it as an outage. Skipped where the dataset-preparation dependencies are not
installed."""

import json
import re

import httpx
import pytest

pytest.importorskip("markdownify")

from scripts.environments.preparation.registry_extraction import collect  # noqa: E402
from scripts.environments.preparation.registry_extraction.collect import (  # noqa: E402
    FETCH_RETRIES,
    MAX_CONSECUTIVE_FAILURES,
    DirectFetcher,
    Fetched,
    FetchFailed,
    collect_source,
)
from scripts.environments.preparation.registry_extraction.registries import Registry, Target  # noqa: E402

SOURCE = {"id": "toy"}
REGISTRY = Registry(discover=lambda *args: iter(()), record_marker=re.compile(r"Record \d+"))


class _Fetcher:
    def __init__(self, broken: set[str]):
        self.broken = broken

    def fetch(self, url: str) -> Fetched:
        if url in self.broken:
            raise FetchFailed("firecrawl kept failing after 5 attempts")
        return Fetched(status=200, final_url=url, html=f"<main><p>Record {url.rsplit('/', 1)[1]}</p></main>")


def _targets(count: int) -> list[Target]:
    return [Target(record_id=str(i), url=f"https://example.org/{i}", listing={}) for i in range(count)]


def _ids(path):
    return [json.loads(line)["record_id"] for line in path.open()] if path.exists() else []


def test_pages_that_keep_failing_become_misses_and_collection_goes_on(tmp_path):
    # Every other page fails, as many in all as would stop a run if they came in a row.
    broken = [str(i) for i in range(1, 2 * MAX_CONSECUTIVE_FAILURES, 2)]
    fetcher = _Fetcher({f"https://example.org/{i}" for i in broken})
    held = collect_source(SOURCE, REGISTRY, fetcher, iter(_targets(20)), tmp_path, limit=5, max_attempts=50)
    kept = _ids(tmp_path / "toy.jsonl")
    assert held == 5 and len(kept) == 5 and not set(broken) & set(kept)
    assert _ids(tmp_path / "toy.misses.jsonl") == broken


def test_a_run_of_failures_stops_the_collection_as_an_outage(tmp_path):
    fetcher = _Fetcher({f"https://example.org/{i}" for i in range(1, 1 + MAX_CONSECUTIVE_FAILURES)})
    with pytest.raises(FetchFailed):
        collect_source(SOURCE, REGISTRY, fetcher, iter(_targets(10)), tmp_path, limit=10, max_attempts=50)
    assert _ids(tmp_path / "toy.jsonl") == ["0"]
    assert _ids(tmp_path / "toy.misses.jsonl") == [str(i) for i in range(1, MAX_CONSECUTIVE_FAILURES)]


class _FlakyClient:
    """Raises ``failures`` network errors, then answers 200."""

    def __init__(self, failures: int):
        self.failures = failures
        self.calls = 0

    def get(self, url, **kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise httpx.ReadTimeout("The read operation timed out")
        return httpx.Response(200, text="<main>Record 1</main>", request=httpx.Request("GET", url))


def test_a_network_failure_is_retried_until_the_page_arrives(monkeypatch):
    monkeypatch.setattr(collect, "RETRY_BACKOFF_SECONDS", 0)
    client = _FlakyClient(failures=FETCH_RETRIES - 1)
    fetched = DirectFetcher(client, delay=0).fetch("https://example.org/1")
    assert fetched.status == 200 and client.calls == FETCH_RETRIES


def test_a_page_whose_fetch_fails_every_time_raises_fetch_failed(monkeypatch):
    monkeypatch.setattr(collect, "RETRY_BACKOFF_SECONDS", 0)
    with pytest.raises(FetchFailed, match="ReadTimeout"):
        DirectFetcher(_FlakyClient(failures=FETCH_RETRIES), delay=0).fetch("https://example.org/1")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
