"""W-13: 500/502 responses must not echo internal exception text."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from wideseek.api.app import create_app
from wideseek.retrieval import orchestrator as orch_mod

SECRET = "sqlite:////home/ylin/secret.db key=wsk_live_internal"


class _BoomOrchestrator:
    async def search(self, *_args, **_kwargs):
        raise RuntimeError(SECRET)

    async def drilldown(self, *_args, **_kwargs):
        raise RuntimeError(SECRET)


@pytest.fixture
def client(monkeypatch) -> TestClient:
    monkeypatch.setattr(orch_mod.Orchestrator, "get", classmethod(lambda cls: _BoomOrchestrator()))
    return TestClient(create_app())


def _assert_sanitized(resp, code: str) -> None:
    assert resp.status_code == 500, resp.text
    assert SECRET not in resp.text
    assert "secret.db" not in resp.text
    detail = resp.json()["detail"]
    assert detail["code"] == code
    assert detail["message"], "client-safe message must be present"


def test_search_failure_is_sanitized(client: TestClient) -> None:
    _assert_sanitized(client.post("/v1/search", json={"query": "python asyncio"}), "search_failed")


def test_drilldown_failure_is_sanitized(client: TestClient) -> None:
    resp = client.post(
        "/v1/drilldown",
        json={"url": "https://example.com/", "query": "asyncio"},
    )
    _assert_sanitized(resp, "drilldown_failed")


def test_eval_failure_is_sanitized(monkeypatch) -> None:
    import wideseek.eval.runner as runner_mod

    async def _boom(**_kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(runner_mod, "run_eval", _boom)
    client = TestClient(create_app())
    resp = client.post("/eval/run", json={"mode": "auto", "top_k": 5})
    _assert_sanitized(resp, "eval_failed")
