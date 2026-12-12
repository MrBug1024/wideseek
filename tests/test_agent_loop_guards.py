"""Agent loop robustness: duplicate-call suppression, unreadable-domain memory, and stall-forced answers."""
from __future__ import annotations

import json

from wideseek.config import reset_settings


def _setup_llm_env(monkeypatch) -> None:
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()


async def test_agent_suppresses_duplicate_calls_and_forces_answer_on_stall(monkeypatch):
    _setup_llm_env(monkeypatch)
    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    tool_choices: list[str] = []
    dup_call = {"id": "c", "name": "web_search", "arguments": json.dumps({"query": "马赛克 黑客 动漫 角色"})}

    async def fake_chat_with_tools(self, messages, tools, **kw):
        tool_choices.append(kw.get("tool_choice"))
        if kw.get("tool_choice") == "none":
            return {"content": "未找到确切信息 [1]。", "tool_calls": [], "finish_reason": "stop"}
        n = len(tool_choices)
        # Degenerate model: identical parallel calls, then repeats them again next step
        calls = [{**dup_call, "id": f"c{n}_{i}"} for i in range(3)]
        return {"content": "", "tool_calls": calls, "finish_reason": "tool_calls"}

    searched: list[str] = []

    async def fake_search(self, req):
        searched.append(req.query)
        return SearchResponse(
            query=req.query,
            results=[{"title": "某动漫角色介绍", "url": "https://example.org/a", "snippet": "角色", "score": 0.6, "sources": ["toutiao"]}],
            providers_used=["toutiao"],
            latency_ms=5,
        )

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "search", fake_search)

    res = await SearchAgent().run_once([{"role": "user", "content": "马赛克黑客是谁"}])
    # The identical query is executed exactly once across the whole turn. The query faithfulness
    # guard also strips the planner's invented genre words ("动漫 角色"), which the user never
    # mentioned, so only the user's actual topic reaches a search engine.
    assert searched == ["马赛克 黑客"]
    # Step 2 was fully redundant -> step 3 forces a final answer instead of looping to MAX_STEPS
    assert tool_choices == ["auto", "auto", "none"]
    assert "未找到确切信息" in res["answer"]
    skipped = [t for t in res["trace"] if t.get("type") == "step_result" and t.get("skipped")]
    assert len(skipped) == 5
    reset_settings()


async def test_agent_remembers_unreadable_domains(monkeypatch):
    _setup_llm_env(monkeypatch)
    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator

    n = {"step": 0}

    async def fake_chat_with_tools(self, messages, tools, **kw):
        n["step"] += 1
        if n["step"] == 1:
            calls = [{"id": "r1", "name": "read_webpage", "arguments": json.dumps({"url": "https://www.toutiao.com/article/1/"})}]
        elif n["step"] == 2:
            calls = [{"id": "r2", "name": "read_webpage", "arguments": json.dumps({"url": "https://toutiao.com/group/2/"})}]
        else:
            return {"content": "改用其他公开来源。", "tool_calls": [], "finish_reason": "stop"}
        return {"content": "", "tool_calls": calls, "finish_reason": "tool_calls"}

    fetched: list[str] = []

    async def fake_drilldown(self, url, **kw):
        fetched.append(url)
        raise ValueError(f"Unable to fetch or extract {url} (HTTP 200, anti-bot/JS verification page (not bypassed))")

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "drilldown", fake_drilldown)

    events = [ev async for ev in SearchAgent().stream_turn([{"role": "user", "content": "读一下这篇头条文章"}])]
    # Second article on the same domain is not fetched again
    assert fetched == ["https://www.toutiao.com/article/1/"]
    results = [e for e in events if e["type"] == "step_result"]
    assert results[0].get("failed") and results[1].get("skipped")
    tool_msgs_hint = [e for e in results if "反爬" in (e.get("summary") or "") or "无法读取" in (e.get("summary") or "")]
    assert len(tool_msgs_hint) == 2
    reset_settings()


async def test_model_can_identify_a_social_turn_independent_of_language(monkeypatch):
    _setup_llm_env(monkeypatch)
    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient

    async def social(self, messages, tools, **kwargs):
        assert any(tool["function"]["name"] == "conversational_reply" for tool in tools)
        return {"content": "", "tool_calls": [{"id": "s", "name": "conversational_reply",
                                              "arguments": {"reply": "¡Buenas tardes!"}}]}

    monkeypatch.setattr(LLMClient, "chat_with_tools", social)
    events = [e async for e in SearchAgent().stream_turn([{"role": "user", "content": "¡Qué gusto verte!"}])]
    assert "".join(e["text"] for e in events if e["type"] == "token") == "¡Buenas tardes!"
    assert not any(e["type"] == "step_result" for e in events)
