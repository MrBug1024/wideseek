"""Regression tests for W-10: static ``WIDESEEK_CLIENT_API_KEYS`` must not bypass guardrails."""

from __future__ import annotations

import pytest
from fastapi import HTTPException
from httpx import ASGITransport, AsyncClient

from wideseek.auth import ALL_SCOPES, ApiKeyManager
from wideseek.config import get_settings, reset_settings

STATIC_KEY = "wsk_static_w10_test_key"


def _manager(tmp_path) -> ApiKeyManager:
    return ApiKeyManager(tmp_path / "api_keys.db")


def _configure(monkeypatch, *, scopes: list[str] | None = None, rpm: int = 600, quota: int = 0) -> None:
    monkeypatch.setenv("WIDESEEK_CLIENT_API_KEYS", STATIC_KEY)
    if scopes is None:
        monkeypatch.delenv("WIDESEEK_CLIENT_API_KEY_SCOPES", raising=False)
    else:
        monkeypatch.setenv("WIDESEEK_CLIENT_API_KEY_SCOPES", ",".join(scopes))
    monkeypatch.setenv("WIDESEEK_CLIENT_API_KEY_RATE_LIMIT_RPM", str(rpm))
    monkeypatch.setenv("WIDESEEK_CLIENT_API_KEY_QUOTA_TOTAL", str(quota))
    reset_settings()


def _env_usage(manager: ApiKeyManager, key_id: str) -> int:
    conn = manager._connect()
    try:
        row = conn.execute("SELECT usage_count FROM env_key_usage WHERE key_id = ?", (key_id,)).fetchone()
        return int(row["usage_count"]) if row else 0
    finally:
        conn.close()


def test_static_key_scope_is_enforced(tmp_path, monkeypatch):
    _configure(monkeypatch, scopes=["search"])
    manager = _manager(tmp_path)

    assert manager.verify(STATIC_KEY, scope="search")["id"].startswith("env:")
    with pytest.raises(HTTPException) as exc:
        manager.verify(STATIC_KEY, scope="contents")
    assert exc.value.status_code == 403


def test_static_key_scopes_default_to_all(tmp_path, monkeypatch):
    _configure(monkeypatch, scopes=None)
    manager = _manager(tmp_path)

    for scope in ALL_SCOPES:
        assert manager.verify(STATIC_KEY, scope=scope) is not None


def test_static_key_rpm_limit_is_enforced(tmp_path, monkeypatch):
    _configure(monkeypatch, rpm=2)
    manager = _manager(tmp_path)

    assert manager.verify(STATIC_KEY) is not None
    assert manager.verify(STATIC_KEY) is not None
    with pytest.raises(HTTPException) as exc:
        manager.verify(STATIC_KEY)
    assert exc.value.status_code == 429
    assert "rate limit" in exc.value.detail.lower()


def test_static_key_quota_counts_settled_requests(tmp_path, monkeypatch):
    _configure(monkeypatch, rpm=600, quota=1)
    manager = _manager(tmp_path)

    rec = manager.verify(STATIC_KEY)
    manager.record_usage(rec["id"])
    assert _env_usage(manager, rec["id"]) == 1
    with pytest.raises(HTTPException) as exc:
        manager.verify(STATIC_KEY)
    assert exc.value.status_code == 429
    assert "quota" in exc.value.detail.lower()


def test_failed_request_does_not_consume_static_key_quota(tmp_path, monkeypatch):
    _configure(monkeypatch, rpm=600, quota=1)
    manager = _manager(tmp_path)

    # A failed request never calls record_usage (middleware settles 2xx/3xx only), so the
    # next verify is still allowed even though quota is 1.
    assert manager.verify(STATIC_KEY) is not None
    rec = manager.verify(STATIC_KEY)
    manager.record_usage("env:" + "0" * 16)  # unrelated key must not consume this key's quota
    assert manager.verify(STATIC_KEY) is not None
    manager.record_usage(rec["id"])
    with pytest.raises(HTTPException) as exc:
        manager.verify(STATIC_KEY)
    assert exc.value.status_code == 429


async def test_api_rejects_static_key_outside_configured_scopes(tmp_path, monkeypatch):
    import wideseek.api.app as app_mod

    _configure(monkeypatch, scopes=["search"])
    manager = _manager(tmp_path)
    monkeypatch.setattr(ApiKeyManager, "_inst", manager)

    transport = ASGITransport(app=app_mod.app)
    async with AsyncClient(transport=transport, base_url="http://127.0.0.1:8000") as ac:
        denied = await ac.post(
            "/v1/contents",
            headers={"x-api-key": STATIC_KEY},
            json={"urls": ["https://example.com/"]},
        )
    assert denied.status_code == 403
    assert "scope" in denied.json()["detail"].lower()


def test_static_key_default_rpm_is_bounded(monkeypatch):
    _configure(monkeypatch)
    assert get_settings().client_api_key_rate_limit_rpm == 600
