"""W-19: /v1/answer defaults to a JSON answer (stream=false), matching OpenAI convention."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from wideseek.api.app import create_app
from wideseek.api.schemas import AnswerRequestIn
from wideseek.retrieval.orchestrator import Orchestrator


class _FakeClient:
    model = "fake-model"

    async def chat(self, messages, **kw):
        return "answer text"

    async def stream(self, messages, **kw):
        yield "tok"


async def _fake_answer(self, query, **kw):
    return {
        "client": _FakeClient(),
        "messages": [],
        "results": [{"title": "Example", "url": "https://example.com/"}],
        "search_ms": 1,
    }


def test_schema_defaults_to_false() -> None:
    assert AnswerRequestIn(query="q").stream is False


@pytest.mark.parametrize("path", ["/v1/answer", "/answer"])
def test_default_request_returns_json(monkeypatch, path: str) -> None:
    monkeypatch.setattr(Orchestrator, "answer", _fake_answer)
    resp = TestClient(create_app()).post(path, json={"query": "q"})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("application/json")
    body = resp.json()
    assert body["answer"] == "answer text"
    assert body["model"] == "fake-model"
    assert body["citations"][0]["id"] == "1"
    assert body["citations"][0]["url"] == body["results"][0]["url"] == "https://example.com/"


def test_explicit_stream_true_still_streams(monkeypatch) -> None:
    monkeypatch.setattr(Orchestrator, "answer", _fake_answer)
    resp = TestClient(create_app()).post("/v1/answer", json={"query": "q", "stream": True})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    first = json.loads(resp.text.splitlines()[0].removeprefix("data: "))
    assert first["type"] == "results" and first["citations"][0]["url"] == first["results"][0]["url"]
    assert '"type": "token"' in resp.text
