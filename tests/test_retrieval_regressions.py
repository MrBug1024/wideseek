"""Regressions for W-03: enrichment must keep every page that finishes, not drop the batch.

Before the fix ``_enrich`` wrapped ``fetch_many`` in ``wait_for``; one stalled host made the whole
call time out and every ``includeText`` page came back empty.
"""
from __future__ import annotations

import asyncio
import time

import wideseek.retrieval.orchestrator as orch_mod
from wideseek.extraction.fetcher import FetchedPage
from wideseek.models import SearchHit
from wideseek.retrieval.orchestrator import Orchestrator

HTML = (
    b"<html><head><title>Fast page</title></head><body><article>"
    b"<h1>Fast page</h1><p>Completed content that must survive the deadline. "
    b"This paragraph is intentionally long enough for the extractor to accept the page "
    b"(it requires at least eighty characters of extracted text).</p>"
    b"</article></body></html>"
)


def _page(url: str) -> FetchedPage:
    return FetchedPage(
        url=url,
        final_url=url,
        status=200,
        content_type="text/html; charset=utf-8",
        body=HTML,
    )


async def test_fetch_pages_with_deadline_keeps_completed_pages(monkeypatch):
    async def fake_fetch_one(url, *, timeout=None, respect_robots=False):
        if "slow" in url:
            await asyncio.sleep(30)
        return _page(url)

    monkeypatch.setattr(orch_mod, "fetch_one", fake_fetch_one)
    t0 = time.monotonic()
    pages = await Orchestrator._fetch_pages_with_deadline(
        ["https://fast.test/a", "https://slow.test/b"], timeout=0.25
    )
    elapsed = time.monotonic() - t0
    assert [p.url for p in pages] == ["https://fast.test/a"]
    # The straggler is cancelled at the deadline instead of being awaited for 30s.
    assert elapsed < 3


async def test_fetch_pages_with_deadline_tolerates_failed_url(monkeypatch):
    async def fake_fetch_one(url, *, timeout=None, respect_robots=False):
        if "boom" in url:
            raise RuntimeError("connection reset by peer")
        return _page(url)

    monkeypatch.setattr(orch_mod, "fetch_one", fake_fetch_one)
    pages = await Orchestrator._fetch_pages_with_deadline(
        ["https://boom.test/x", "https://ok.test/y"], timeout=1.0
    )
    assert [p.url for p in pages] == ["https://ok.test/y"]


async def test_fetch_pages_with_deadline_empty_input():
    assert await Orchestrator._fetch_pages_with_deadline([], timeout=1.0) == []


async def test_enrich_keeps_text_for_pages_that_finished(monkeypatch):
    async def fake_fetch_one(url, *, timeout=None, respect_robots=False):
        if "slow" in url:
            await asyncio.sleep(30)
        return _page(url)

    monkeypatch.setattr(orch_mod, "fetch_one", fake_fetch_one)
    hits = [
        SearchHit(url="https://fast.test/a", title="Fast page"),
        SearchHit(url="https://slow.test/b", title="Slow page"),
    ]
    await Orchestrator()._enrich(hits, timeout=0.3)
    assert "Completed content that must survive" in (hits[0].text or "")
    assert hits[1].text in (None, "")
