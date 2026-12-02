"""Remote AI & LLM integration tests."""
from __future__ import annotations

import json

import pytest

from wideseek.config import get_settings, reset_settings


@pytest.fixture
def llm_settings(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_MODEL_CATALOG_URL", "http://llm.test/v1/models")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()
    s = get_settings()
    assert s.llm_configured
    assert s.llm_base_url == "http://llm.test/v1"
    assert s.llm_api_key == "sk-test"
    yield s
    reset_settings()


def _install_fake_llm(
    monkeypatch,
    *,
    json_reply: dict | None = None,
    stream_tokens: list[str] | None = None,
    capture: list | None = None,
):
    from wideseek.llm.client import LLMClient

    async def fake_chat(self, messages, **kw):
        if capture is not None:
            capture.append({"messages": messages, **kw})
        if json_reply is not None:
            return json.dumps(json_reply)
        return "".join(stream_tokens or [])

    async def fake_stream(self, messages, **kw):
        if capture is not None:
            capture.append({"messages": messages, **kw})
        for t in stream_tokens or []:
            yield t

    monkeypatch.setattr(LLMClient, "chat", fake_chat)
    monkeypatch.setattr(LLMClient, "stream", fake_stream)


async def test_catalog_auto_discovery(respx_mock, monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-cat")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://catalog.test/v1")
    monkeypatch.setenv("WIDESEEK_MODEL_CATALOG_URL", "http://catalog.test/v1/models")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "auto")
    reset_settings()

    respx_mock.get("http://catalog.test/v1/models").respond(
        200,
        json={
            "object": "list",
            "data": [
                {
                    "id": "qwen3.8-27b-uncensored-fp8",
                    "object": "model",
                    "owned_by": "openai",
                    "display_name": "qwen3.8-27b-uncensored-fp8",
                }
            ],
        },
    )
    from httpx import ASGITransport, AsyncClient

    from wideseek.api.app import app
    from wideseek.llm.client import LLMClient

    models = await LLMClient.get().discover_models(force=True)
    assert len(models) == 1 and models[0]["id"] == "qwen3.8-27b-uncensored-fp8"
    assert LLMClient.get().model == "qwen3.8-27b-uncensored-fp8"

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.get("/models")
        ui = await ac.get("/")
    assert r.status_code == 200
    body = r.json()
    assert body["configured"] is True
    assert body["active_model"] == "qwen3.8-27b-uncensored-fp8"
    assert ui.status_code == 200 and "text/html" in ui.headers.get("content-type", "")


async def test_query_understanding_llm_enhance(llm_settings, monkeypatch):
    payload = {
        "search_query": "KV cache 优化 PagedAttention",
        "expansions": ["PagedAttention KV cache optimization vLLM", "efficient memory management for LLM inference"],
        "category": None,
        "intent": "web",
        "language": "zh",
        "start_date": None,
        "end_date": None,
        "domains": [],
    }
    captured: list = []
    _install_fake_llm(monkeypatch, json_reply=payload, capture=captured)

    from wideseek.retrieval.query_understanding import QueryUnderstanding

    pq = await QueryUnderstanding().understand("大模型推理中 KV Cache 有哪些优化方法，比如 PagedAttention 的原理是什么")
    assert pq.used_llm
    assert pq.search_query == "KV cache 优化 PagedAttention"
    assert "PagedAttention KV cache optimization vLLM" in pq.neural_queries
    assert pq.lang == "zh"
    assert captured and captured[0]["json_mode"] is True


async def test_query_understanding_skips_llm_for_short_queries(llm_settings, monkeypatch):
    captured: list = []
    _install_fake_llm(monkeypatch, json_reply={}, capture=captured)
    from wideseek.retrieval.query_understanding import QueryUnderstanding

    pq = await QueryUnderstanding().understand("rust web framework")
    assert not pq.used_llm and not captured


async def test_answer_streaming_with_citations(llm_settings, monkeypatch):
    from wideseek.retrieval import orchestrator as orch_mod

    class FakeOrch:
        async def answer(self, query, **kw):
            from wideseek.llm.client import LLMClient

            return {
                "messages": [{"role": "user", "content": f"q:{query}"}],
                "client": LLMClient.get(),
                "results": [{"title": "T", "url": "https://a.com", "text": "x", "score": 0.5}],
                "timings": {},
                "search_ms": 1,
            }

    monkeypatch.setattr(orch_mod.Orchestrator, "get", classmethod(lambda cls: FakeOrch()))
    _install_fake_llm(monkeypatch, stream_tokens=["PagedAttention ", "manages KV cache in pages [1]."])

    from httpx import ASGITransport, AsyncClient

    from wideseek.api.app import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/answer", json={"query": "什么是 PagedAttention", "stream": True})
        r2 = await ac.post("/answer", json={"query": "什么是 PagedAttention", "stream": False})
    assert r.status_code == 200
    events = [json.loads(line[6:]) for line in r.text.split("\n\n") if line.startswith("data: ")]
    assert events[0]["type"] == "results" and events[0]["results"][0]["url"] == "https://a.com"
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert "pages [1]" in text and events[-1]["type"] == "done"
    assert json.loads(r2.text)["answer"].endswith("[1].")


async def test_answer_without_llm_returns_412():
    reset_settings()
    assert not get_settings().llm_configured
    from httpx import ASGITransport, AsyncClient

    from wideseek.api.app import app

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/answer", json={"query": "x", "stream": False})
    assert r.status_code == 412


def test_parse_json_tolerates_markdown_and_think_tags():
    from wideseek.llm.client import parse_json

    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('<think>reasoning...</think>\n{"a": [1, 2]}') == {"a": [1, 2]}
    assert parse_json('sure: {"a": [1,2]} done') == {"a": [1, 2]}
    assert parse_json("nope") is None
