"""W-17: fast mode must reuse the response cache like every other mode."""

from __future__ import annotations

import pytest

from wideseek.retrieval import orchestrator as orch


@pytest.mark.asyncio
async def test_fast_mode_returns_cached_response(monkeypatch):
    cached = {
        "query": "python asyncio",
        "results": [{"url": "https://example.com/", "title": "Example"}],
        "request_id": "cached-request",
        "latency_ms": 1234,
        "timings": {"total": 1234},
        "providers_used": ["searxng:duckduckgo"],
    }
    monkeypatch.setattr(orch, "cache_get", lambda key: dict(cached))

    async def _no_understand(*args, **kwargs):  # pragma: no cover - only on regression
        raise AssertionError("fast mode should have returned the cached response")

    monkeypatch.setattr(orch.QueryUnderstanding, "understand", _no_understand)

    resp = await orch.Orchestrator()._search(orch.SearchRequest(query="python asyncio", mode="fast"))

    assert resp.cached is True
    assert resp.request_id == "cached-request"
    assert resp.results[0]["url"] == "https://example.com/"
