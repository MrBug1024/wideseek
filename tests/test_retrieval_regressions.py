"""Regressions for W-03: enrichment must keep every page that finishes, not drop the batch.

Before the fix ``_enrich`` wrapped ``fetch_many`` in ``wait_for``; one stalled host made the whole
call time out and every ``includeText`` page came back empty.
"""
from __future__ import annotations

import asyncio
import time

import pytest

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

async def test_enrich_attaches_each_redirect_to_its_own_request(monkeypatch):
    urls = ["https://example.org/old?ref=one", "https://example.org/old?ref=two", "https://example.org/missed"]
    final = "https://example.org/document"
    hits = [SearchHit(url=u, title="Document") for u in urls]

    async def completed(_urls, _timeout):
        pages = [_page(u) for u in urls[:2]]
        for i, page in enumerate(pages):
            page.final_url = final
            page.body = page.body.replace(b"Completed content", f"Document variant {i}".encode())
        return list(reversed(pages))

    orch = Orchestrator()
    monkeypatch.setattr(orch, "_fetch_pages_with_deadline", completed)
    await orch._enrich(hits)
    for i, hit in enumerate(hits[:2]):
        assert hit.url == final and hit.extra["redirect_from"] == urls[i]
        assert f"Document variant {i}" in hit.text
    assert not hits[2].text


@pytest.mark.parametrize("body", [HTML, b"<html><body>Moved</body></html>", b""])
async def test_search_rechecks_final_domain_even_with_precision_filter_disabled(monkeypatch, body):
    orch = Orchestrator()
    source = "https://example.org/entry"

    async def gather(*_args):
        return {"index": [SearchHit(url=source, title="Document")]}

    async def completed(_urls, _timeout):
        page = _page(source)
        page.final_url = "https://example.net/entry"
        page.body = body
        return [page]

    monkeypatch.setattr(orch, "_gather", gather)
    monkeypatch.setattr(orch, "_fetch_pages_with_deadline", completed)
    response = await orch._search(orch_mod.SearchRequest(query="Document", include_domains=["example.org"],
                                                         include_text=True, rerank=False, strict_filter=False, debug=True))
    assert response.results == []


async def test_index_enrichment_respects_requested_date_without_a_fetch(monkeypatch):
    orch = Orchestrator()

    async def gather(*_args):
        return {"index": [SearchHit(url="https://example.org/dates", title="Revision history")]}

    async def fill_from_index(hits):
        for hit in hits:
            hit.text = "Revision history for an earlier edition."
            hit.published_date = "2020-06-01"

    monkeypatch.setattr(orch, "_gather", gather)
    monkeypatch.setattr(orch, "_mark_indexed", fill_from_index)
    response = await orch._search(orch_mod.SearchRequest(query="Revision history", start_published_date="2021-01-01",
                                                         mode="fast", livecrawl="never", rerank=False,
                                                         strict_filter=False, debug=True))
    assert response.results == []
