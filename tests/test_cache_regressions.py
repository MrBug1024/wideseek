"""Regressions for W-05: cache keys cover result-shaping fields and hits report their own latency."""
from __future__ import annotations

from dataclasses import replace

import wideseek.retrieval.orchestrator as orch_mod
from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest, SearchResponse


def test_cache_key_separates_llm_and_livecrawl_variants():
    base = SearchRequest(query="python asyncio", num_results=5)
    variants = [
        base,
        replace(base, use_llm=True),
        replace(base, use_llm=False),
        replace(base, skip_qu_llm=True),
        replace(base, livecrawl="never"),
        replace(base, livecrawl="preferred"),
    ]
    keys = {v.cache_key() for v in variants}
    assert len(keys) == len(variants)


async def test_cache_hit_reports_fresh_latency(monkeypatch):
    req = SearchRequest(query="python asyncio", num_results=5)
    cached = SearchResponse(
        query=req.query,
        results=[{"url": "https://example.com/a", "title": "A"}],
        latency_ms=4650,
    ).__dict__
    monkeypatch.setattr(orch_mod, "cache_get", lambda key: dict(cached))

    resp = await Orchestrator()._search(req)

    assert resp.cached is True
    assert resp.cached_latency_ms == 4650
    assert resp.latency_ms < 1000
    assert resp.timings["cache_hit"] == resp.latency_ms
