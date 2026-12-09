"""Security defaults for W-02 (dev login) and W-08 (auth + status endpoints).

The rest of the suite runs with ``WIDESEEK_AUTH_REQUIRED=false`` (see tests/conftest.py) so legacy
keyless API tests keep working; these tests rebuild settings from the unmodified defaults.
"""
from __future__ import annotations

import json

from httpx import ASGITransport, AsyncClient

from wideseek.api.app import app
from wideseek.config import get_settings, reset_settings


async def _post_dev_login(client_host: tuple[str, int], headers: dict[str, str] | None = None):
    transport = ASGITransport(app=app, client=client_host)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as ac:
        return await ac.post(
            "/auth/dev-login",
            headers=headers or {},
            json={"name": "Mallory", "email": "mallory@example.com"},
        )


async def test_secure_defaults(monkeypatch):
    monkeypatch.delenv("WIDESEEK_AUTH_REQUIRED", raising=False)
    monkeypatch.delenv("WIDESEEK_DEV_LOGIN_ENABLED", raising=False)
    reset_settings()
    s = get_settings()
    assert s.auth_required is True
    assert s.dev_login_enabled is False


async def test_api_rejects_missing_key_by_default(monkeypatch):
    monkeypatch.delenv("WIDESEEK_AUTH_REQUIRED", raising=False)
    reset_settings()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as ac:
        r = await ac.post("/v1/search", json={"query": "vllm pagedattention"})
    assert r.status_code == 401
    assert "API key required" in r.json()["detail"]


async def test_dev_login_disabled_by_default(monkeypatch):
    monkeypatch.delenv("WIDESEEK_DEV_LOGIN_ENABLED", raising=False)
    reset_settings()
    r = await _post_dev_login(("127.0.0.1", 4321))
    assert r.status_code == 403
    assert "disabled" in r.json()["detail"]


async def test_dev_login_ignores_spoofed_forwarded_for(monkeypatch):
    """A non-loopback peer must not become loopback by sending X-Forwarded-For: 127.0.0.1."""
    monkeypatch.setenv("WIDESEEK_DEV_LOGIN_ENABLED", "true")
    reset_settings()
    r = await _post_dev_login(("10.9.8.7", 4321), headers={"X-Forwarded-For": "127.0.0.1"})
    assert r.status_code == 403


async def test_dev_login_works_for_loopback_peer_when_enabled(monkeypatch):
    monkeypatch.setenv("WIDESEEK_DEV_LOGIN_ENABLED", "true")
    reset_settings()
    r = await _post_dev_login(("127.0.0.1", 4321))
    assert r.status_code == 200
    body = r.json()
    assert body["authenticated"] is True
    assert "admin" in body["user"]["roles"]


async def test_health_exposes_status_without_upstream_details():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as ac:
        r = await ac.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "url" not in body["searxng"]
    assert "ai" not in body
    flat = json.dumps(body)
    for leaked in ("base_url", "model_catalog_url", "api_key_set"):
        assert leaked not in flat
    assert "store" not in body and "pages" not in flat


async def test_stats_does_not_leak_upstream_urls():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as ac:
        r = await ac.get("/stats")
    assert r.status_code == 200
    body = r.json()
    settings = body["settings"]
    assert "searxng_url" not in settings
    assert "base_url" not in settings["llm"]
    assert "model_catalog_url" not in settings["llm"]
    assert "managed_keys_count" not in body["auth"]
    for provider in body["providers"]:
        assert set(provider) <= {"name", "vertical"}
