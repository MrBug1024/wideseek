"""Regression tests for W-09: API key store must be atomic, shared and quota-safe."""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import HTTPException

from wideseek.auth import ApiKeyManager


def _manager(tmp_path, name="api_keys.db") -> ApiKeyManager:
    return ApiKeyManager(tmp_path / name)


def test_keys_and_quota_are_shared_between_instances(tmp_path):
    first = _manager(tmp_path)
    created = first.create_key("worker-a", quota_total=2, rate_limit_rpm=60)
    second = _manager(tmp_path)

    # Both instances see the same key and the same counter.
    assert [k["id"] for k in second.list_keys()] == [created["id"]]
    assert second.verify(created["key"])["id"] == created["id"]

    first.record_usage(created["id"])
    second.record_usage(created["id"])
    with pytest.raises(HTTPException) as exc:
        second.verify(created["key"])
    assert exc.value.status_code == 429
    assert "quota" in exc.value.detail.lower()


def test_rpm_limit_is_shared_between_instances(tmp_path):
    first = _manager(tmp_path)
    created = first.create_key("worker-b", rate_limit_rpm=2, qps_limit=10)
    second = _manager(tmp_path)

    assert first.verify(created["key"]) is not None
    assert second.verify(created["key"]) is not None
    with pytest.raises(HTTPException) as exc:
        first.verify(created["key"])
    assert exc.value.status_code == 429
    assert "rate limit" in exc.value.detail.lower()


def test_failed_requests_do_not_consume_quota(tmp_path):
    manager = _manager(tmp_path)
    created = manager.create_key("quota-after-response", quota_total=1)
    assert manager.verify(created["key"]) is not None
    # No middle-layer settlement happened (simulating a failed request): still allowed.
    assert manager.verify(created["key"]) is not None
    manager.record_usage(created["id"])
    with pytest.raises(HTTPException):
        manager.verify(created["key"])


async def test_middleware_settles_only_successful_responses(tmp_path, monkeypatch):
    import httpx

    from wideseek.auth import UsageMeterMiddleware

    manager = _manager(tmp_path)
    created = manager.create_key("metered", quota_total=10)
    monkeypatch.setattr(ApiKeyManager, "_inst", manager)

    def make_app(status: int):
        async def inner(scope, receive, send):
            scope.setdefault("state", {})["api_key_rec"] = {"id": created["id"]}
            await send({"type": "http.response.start", "status": status, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        return UsageMeterMiddleware(inner)

    for status, expected in ((500, 0), (200, 1)):
        transport = httpx.ASGITransport(app=make_app(status))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/v1/search")
        assert resp.status_code == status
        assert manager.list_keys()[0]["usage_count"] == expected



def test_legacy_json_store_is_imported_once(tmp_path):
    raw = "wsk_legacy_key_for_migration_test"
    legacy = [
        {
            "id": "legacy01",
            "name": "legacy",
            "prefix": raw[:8] + "..." + raw[-4:],
            "key_hash": hashlib.sha256(raw.encode()).hexdigest(),
            "rate_limit_rpm": 60,
            "qps_limit": 10,
            "scopes": ["search"],
            "usage_count": 3,
            "created_at": 1,
            "active": True,
        }
    ]
    (tmp_path / "api_keys.json").write_text(json.dumps(legacy), "utf-8")

    manager = ApiKeyManager(tmp_path / "api_keys.json")
    assert manager.verify(raw, scope="search")["id"] == "legacy01"
    assert (tmp_path / "api_keys.json.migrated").exists()
    assert len(manager.list_keys()) == 1

    reloaded = ApiKeyManager(tmp_path / "api_keys.json")
    assert len(reloaded.list_keys()) == 1


def test_concurrent_key_creation_is_not_lost(tmp_path):
    manager = _manager(tmp_path)

    with ThreadPoolExecutor(max_workers=8) as pool:
        keys = list(pool.map(lambda i: manager.create_key(f"k{i}"), range(20)))

    assert len({k["id"] for k in keys}) == 20
    assert len(manager.list_keys()) == 20
