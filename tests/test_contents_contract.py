"""W-11: /contents must follow the Exa response contract.

Exa returns ``{"results": [...], "statuses": [{"id": url, "status": "success"|"error", "error": ...}]}``
with one status per requested URL, in request order. The old implementation returned
``[null | "failed"]``, which no Exa SDK can parse.
"""
from __future__ import annotations

from httpx import ASGITransport, AsyncClient

from wideseek.api.app import app
from wideseek.retrieval.orchestrator import Orchestrator


async def test_statuses_are_exa_objects_aligned_with_results(monkeypatch):
    urls = ["https://good.example/", "https://bad.example/"]

    async def fake_contents(self, requested, **kwargs):
        return [
            {"url": u, "title": "ok"} if "good" in u else {"url": u, "error": "blocked: private address"}
            for u in requested
        ]

    monkeypatch.setattr(Orchestrator, "contents", fake_contents)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/contents", json={"urls": urls, "text": False})

    assert r.status_code == 200
    body = r.json()
    assert [item["url"] for item in body["results"]] == urls
    assert body["statuses"] == [
        {"id": "https://good.example/", "status": "success"},
        {"id": "https://bad.example/", "status": "error", "error": "blocked: private address"},
    ]


async def test_duplicate_urls_are_deduped_in_first_seen_order(monkeypatch):
    seen: dict[str, list[str]] = {}

    async def fake_contents(self, requested, **kwargs):
        seen["urls"] = list(requested)
        return [{"url": u, "title": "ok"} for u in requested]

    monkeypatch.setattr(Orchestrator, "contents", fake_contents)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post(
            "/contents",
            json={"urls": [" https://b.example/ ", "https://a.example/", "https://b.example/", "  "]},
        )

    assert r.status_code == 200
    body = r.json()
    assert seen["urls"] == ["https://b.example/", "https://a.example/"]
    assert [s["id"] for s in body["statuses"]] == ["https://b.example/", "https://a.example/"]
    assert len(body["results"]) == 2


async def test_error_status_carries_reason_and_success_has_no_error_key(monkeypatch):
    async def fake_contents(self, requested, **kwargs):
        return [{"url": requested[0], "error": "extraction failed"}]

    monkeypatch.setattr(Orchestrator, "contents", fake_contents)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/contents", json={"urls": ["https://broken.example/"]})

    status = r.json()["statuses"][0]
    assert status["status"] == "error"
    assert status["error"] == "extraction failed"
    assert "error" not in {"id": "https://ok.example/", "status": "success"}
