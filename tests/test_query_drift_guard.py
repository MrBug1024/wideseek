"""Query drift guard: the Agent must never research a topic the user did not ask for.

Regression cover for "I search A, the agent goes off and searches B and C":
  * the Agent's planner queries are anchored to the user's own words,
  * off-topic queries are repaired (anchor re-attached) or rejected outright,
  * the query-understanding rewriter / deep-search planner cannot re-target the query either,
  * and if the planner keeps drifting we still search the user's actual question.
"""
from __future__ import annotations

import json

from wideseek.config import reset_settings


def _setup_llm_env(monkeypatch) -> None:
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()


# --------------------------------------------------------------------------- unit: intent guard
def test_intent_anchors_come_from_the_users_own_words():
    from wideseek.retrieval.intent_guard import build_intent

    intent = build_intent("贵阳优创办公商业管理有限公司 杨大琼 的照片")
    assert "优创" in intent.anchors
    assert "杨大琼" in intent.anchors
    # function-word fragments must never become mandatory anchors
    assert "的照片" not in intent.anchors

    tech = build_intent("SGLang 和 vLLM 的区别")
    assert set(tech.anchors) == {"SGLang", "vLLM"}
    assert "的区别" not in tech.anchors


def _assert_safe(run_q: str, intent) -> None:
    """The hard invariant: anchored to the user AND free of anything they never wrote."""
    from wideseek.retrieval.intent_guard import query_faithfulness

    assert run_q, "guard must always produce a runnable query"
    assert query_faithfulness(run_q, intent).ok, f"{run_q!r} lost the user's anchor"
    blob = run_q.lower()
    for foreign in ("youchuang", "guiyang youchuang", "sglang", "pagedattention", "上海", "杭州", "咖啡"):
        assert foreign not in blob, f"{run_q!r} still carries foreign term {foreign!r}"


def test_guard_never_returns_a_query_about_something_else():
    from wideseek.retrieval.intent_guard import build_intent, guard_query, query_faithfulness

    intent = build_intent("贵阳优创办公商业管理有限公司 杨大琼 的照片")

    # Faithful queries pass through untouched
    assert query_faithfulness("优创 杨大琼 照片", intent).ok
    assert guard_query("优创 杨大琼 照片", intent)[0] == "优创 杨大琼 照片"

    # A generic fragment of the question is rebuilt from the user's own words
    run_q, verdict = guard_query("贵阳 创办", intent)
    assert verdict.action == "rebuilt"
    _assert_safe(run_q, intent)

    # The classic hallucinated English translation is stripped down to the real target
    run_q2, verdict2 = guard_query("Guiyang Youchuang Office Commercial Management Co Ltd", intent)
    assert verdict2.action == "rebuilt"
    assert "Youchuang" in verdict2.removed or "guiyang" in verdict2.removed
    _assert_safe(run_q2, intent)

    # A query that keeps the anchor but smuggles in another entity/city gets sanitized
    run_q3, verdict3 = guard_query("优创 杨大琼 杭州 咖啡", intent)
    assert verdict3.action == "sanitized"
    assert "杭州" in verdict3.removed and "咖啡" in verdict3.removed
    _assert_safe(run_q3, intent)


def test_guard_keeps_legitimate_translations_of_the_users_terms():
    """Stripping must not destroy recall: translating the user's own words is fine."""
    from wideseek.retrieval.intent_guard import build_intent, guard_query

    intent = build_intent("vLLM 推理优化工程师 北京 招聘")
    run_q, verdict = guard_query("vllm inference optimization engineer", intent)
    assert verdict.ok, "an English rendering of the user's own terms must be allowed"
    assert run_q == "vllm inference optimization engineer"

    # ...but a different product is not: it loses the user's anchor, so it is rebuilt (Latin terms
    # are never stripped individually — only the anchor requirement decides).
    run_q2, verdict2 = guard_query("SGLang 招聘", intent)
    assert not verdict2.ok and verdict2.action == "rebuilt"
    assert "SGLang" not in run_q2
    assert "vLLM" in run_q2 or "vllm" in run_q2.lower()

    # A different city is stripped even though the anchor survived
    run_q3, verdict3 = guard_query("上海 vLLM 招聘", intent)
    assert "上海" in verdict3.removed and "上海" not in run_q3

    # A related concept that keeps the anchor is allowed (no false positives on deep research)
    run_q4, verdict4 = guard_query("vLLM PagedAttention 原理", intent)
    assert verdict4.ok and run_q4 == "vLLM PagedAttention 原理"


def test_followup_turn_inherits_anchors_only_when_needed():
    from wideseek.retrieval.intent_guard import build_intent

    # A follow-up with its own anchor must NOT inherit the previous turn's topic
    cur = build_intent("第1个岗位和SGLang方向有什么区别", fallback_text="vLLM 推理优化工程师 北京 招聘")
    assert cur.source == "current"
    assert "SGLang" in cur.anchors and "vLLM" not in cur.anchors

    # A pure follow-up with no anchor of its own inherits the previous turn's anchors
    pure = build_intent("那他的照片呢", fallback_text="杨大琼 贵阳优创")
    assert pure.source == "inherited"
    assert "杨大琼" in pure.anchors


# --------------------------------------------------------------------------- agent loop
async def test_agent_repairs_and_rejects_off_topic_queries(monkeypatch):
    _setup_llm_env(monkeypatch)
    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    question = "贵阳优创办公商业管理有限公司 杨大琼 的照片"
    n = {"step": 0}

    async def fake_chat_with_tools(self, messages, tools, **kw):
        n["step"] += 1
        if kw.get("tool_choice") == "none" or n["step"] > 1:
            return {"content": "未找到公开照片 [1]。", "tool_calls": [], "finish_reason": "stop"}
        return {
            "content": "",
            "tool_calls": [
                {"id": "a", "name": "web_search", "arguments": json.dumps({"query": "贵阳 创办"})},
                {
                    "id": "b",
                    "name": "web_search",
                    "arguments": json.dumps({"query": "Guiyang Youchuang Office Commercial Management Co Ltd"}),
                },
            ],
            "finish_reason": "tool_calls",
        }

    searched: list[str] = []

    async def fake_search(self, req):
        searched.append(req.query)
        return SearchResponse(
            query=req.query,
            results=[{"title": "优创 杨大琼", "url": "https://example.org/a", "snippet": "优创", "score": 0.7, "sources": ["toutiao"]}],
            providers_used=["toutiao"],
            latency_ms=5,
        )

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "search", fake_search)

    res = await SearchAgent().run_once([{"role": "user", "content": question}])

    # Every query that reached a search engine targets the user's actual question.
    assert searched, "the turn must still search the user's topic"
    for q in searched:
        assert ("优创" in q) or ("杨大琼" in q), f"unanchored query executed: {q!r}"
        assert "Youchuang" not in q and "Guiyang" not in q
        # the planner's vague "贵阳 创办" fragment must not survive as a standalone query
        assert q.strip() != "贵阳 创办"
    guarded = [t for t in res["trace"] if t.get("type") == "step_result" and t.get("guard")]
    assert len(guarded) == 2, "both off-topic queries must be reported as guarded"
    reset_settings()


async def test_agent_falls_back_to_the_actual_question_when_planner_keeps_drifting(monkeypatch):
    _setup_llm_env(monkeypatch)
    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    question = "贵阳优创办公商业管理有限公司 杨大琼 的照片"

    async def fake_chat_with_tools(self, messages, tools, **kw):
        if kw.get("tool_choice") == "none":
            return {"content": "未找到 [1]。", "tool_calls": [], "finish_reason": "stop"}
        return {
            "content": "",
            "tool_calls": [
                {"id": "x", "name": "web_search", "arguments": json.dumps({"query": "杭州 咖啡 店 推荐"})},
            ],
            "finish_reason": "tool_calls",
        }

    searched: list[str] = []

    async def fake_search(self, req):
        searched.append(req.query)
        return SearchResponse(
            query=req.query,
            results=[{"title": "优创", "url": "https://example.org/a", "snippet": "优创", "score": 0.7, "sources": ["toutiao"]}],
            providers_used=["toutiao"],
            latency_ms=5,
        )

    async def fake_stream(self, messages, **kw):
        yield "未找到公开照片 [1]。"

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(LLMClient, "stream", fake_stream)
    monkeypatch.setattr(Orchestrator, "search", fake_search)

    await SearchAgent().run_once([{"role": "user", "content": question}])

    # The unrelated topic never reaches a search engine, and the user's topic always does.
    assert searched, "the user's topic must be searched"
    for q in searched:
        assert "咖啡" not in q, f"off-topic query executed: {q!r}"
        assert ("优创" in q) or ("杨大琼" in q), f"unanchored query executed: {q!r}"
    reset_settings()


# --------------------------------------------------------------------------- query understanding
async def test_qu_llm_cannot_retarget_the_query(monkeypatch):
    _setup_llm_env(monkeypatch)
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.query_understanding import QueryUnderstanding

    async def fake_chat_json(self, messages, **kw):
        return {
            "search_query": "Guiyang Youchuang Office Commercial Management Co Ltd",
            "core_entities": ["Guiyang Youchuang", "优创"],
            "expansions": ["杭州 咖啡 店", "优创 杨大琼"],
            "category": "company",
            "intent": "company",
            "language": "zh",
        }

    monkeypatch.setattr(LLMClient, "chat_json", fake_chat_json)
    pq = await QueryUnderstanding().understand("贵阳优创办公商业管理有限公司 杨大琼 的照片", use_llm=True)

    assert ("优创" in pq.search_query) or ("杨大琼" in pq.search_query)
    for q in pq.neural_queries:
        assert ("优创" in q) or ("杨大琼" in q), f"drifted variant survived: {q!r}"
        assert "Youchuang" not in q and "咖啡" not in q
    reset_settings()


async def test_strict_mode_refuses_to_search_a_concept_the_user_never_mentioned(monkeypatch):
    """Default config: no unanchored query ever reaches an engine (concept exploration is opt-in)."""
    _setup_llm_env(monkeypatch)
    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    n = {"step": 0}

    async def fake_chat_with_tools(self, messages, tools, **kw):
        n["step"] += 1
        if kw.get("tool_choice") == "none" or n["step"] > 2:
            return {"content": "完成 [1][2]。", "tool_calls": [], "finish_reason": "stop"}
        if n["step"] == 1:
            return {"content": "", "tool_calls": [{"id": "a", "name": "web_search", "arguments": json.dumps({"query": "vLLM 架构"})}], "finish_reason": "tool_calls"}
        return {"content": "", "tool_calls": [{"id": "b", "name": "web_search", "arguments": json.dumps({"query": "PagedAttention 原理"})}], "finish_reason": "tool_calls"}

    searched: list[str] = []

    async def fake_search(self, req):
        searched.append(req.query)
        return SearchResponse(
            query=req.query,
            results=[{"title": "vLLM", "url": f"https://example.org/{len(searched)}", "snippet": "vLLM", "score": 0.7, "sources": ["toutiao"]}],
            providers_used=["toutiao"],
            latency_ms=5,
        )

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "search", fake_search)

    await SearchAgent().run_once([{"role": "user", "content": "vLLM 的架构是什么"}])
    assert searched[0] == "vLLM 架构"
    assert all("PagedAttention" not in q for q in searched), f"foreign concept executed: {searched}"
    assert all("vLLM" in q or "vllm" in q.lower() for q in searched)
    reset_settings()


def test_orchestrator_drops_drifted_query_variants():
    from wideseek.models import ParsedQuery
    from wideseek.retrieval.orchestrator import Orchestrator

    pq = ParsedQuery(
        original="贵阳优创办公商业管理有限公司 杨大琼 的照片",
        search_query="优创 杨大琼 照片",
        neural_queries=["优创 杨大琼 照片", "Guiyang Youchuang Office Co Ltd", "贵阳 创办"],
    )
    out = Orchestrator._enforce_faithful_queries(pq)
    assert out.search_query == "优创 杨大琼 照片"
    assert out.neural_queries[0] == out.search_query
    for q in out.neural_queries:
        assert ("优创" in q) or ("杨大琼" in q), f"drifted variant survived: {q!r}"
        assert "Youchuang" not in q and "Guiyang" not in q


# --------------------------------------------------------------------------- company / 法人 lookups
def test_corporate_role_questions_are_routed_and_never_filtered_as_spam():
    """Regression: "XX公司 法人是谁" used to have its only answer sources (企查查/天眼查/爱企查)
    filtered out as directory spam, because the registry-intent detector did not know 法人."""
    from wideseek.retrieval.fusion import wants_corp_registry
    from wideseek.retrieval.query_understanding import QueryUnderstanding

    qu = QueryUnderstanding()
    for q in (
        "优创办公 法人是谁",
        "贵阳优创办公商业管理有限公司 法人是谁",
        "北京人和致远科技有限公司 法定代表人",
        "某某公司 股东 注册资本",
        "优创 法人",
    ):
        pq = qu.heuristic(q)
        assert wants_corp_registry(pq), f"registry sources would be filtered out for {q!r}"
        assert pq.category == "company", f"{q!r} should route to the company vertical"


def test_registry_pages_for_the_right_company_survive_the_precision_gate():
    from wideseek.models import SearchHit
    from wideseek.retrieval.quality import filter_irrelevant_hits
    from wideseek.retrieval.query_understanding import QueryUnderstanding

    pq = QueryUnderstanding().heuristic("贵阳优创办公商业管理有限公司 法人是谁")
    hits = [
        SearchHit(url="https://www.qcc.com/firm/a.html", title="贵阳优创办公商业管理有限公司 - 企查查", snippet="法定代表人：杨大琼", source="searxng", sources=["searxng"], score=0.8),
        # correct company, but the page title simply does not repeat the city
        SearchHit(url="https://aiqicha.baidu.com/c/b", title="优创办公商业管理有限公司_爱企查", snippet="法人：杨大琼", source="searxng", sources=["searxng"], score=0.8),
        SearchHit(url="https://news.example.com/c", title="优创办公董事长杨大琼出席活动", snippet="优创办公 法人 杨大琼", source="searxng", sources=["searxng"], score=0.7),
        # same brand word, different company / different city
        SearchHit(url="https://www.qcc.com/firm/d.html", title="江苏普力优创科技有限公司", snippet="法定代表人：张三", source="searxng", sources=["searxng"], score=0.8),
        SearchHit(url="https://www.qcc.com/firm/e.html", title="优创科技(中国)有限公司", snippet="法定代表人：李四", source="searxng", sources=["searxng"], score=0.8),
        SearchHit(url="https://x.example.com/f", title="杭州咖啡店推荐", snippet="好喝的咖啡", source="searxng", sources=["searxng"], score=0.6),
    ]
    kept, _ = filter_irrelevant_hits(hits, pq, strict=True)
    kept_urls = {h.url for h in kept}
    assert "https://www.qcc.com/firm/a.html" in kept_urls
    assert "https://aiqicha.baidu.com/c/b" in kept_urls, "correct company without the city must be kept"
    assert "https://news.example.com/c" in kept_urls
    assert "https://www.qcc.com/firm/d.html" not in kept_urls
    assert "https://www.qcc.com/firm/e.html" not in kept_urls
    assert "https://x.example.com/f" not in kept_urls


def test_company_question_is_never_rebuilt_into_a_useless_fragment():
    """Regression: the guard used to strip 法人/注册资本 during a rebuild, turning a company
    question into a bare brand name, and to cut 法定代表人 in half."""
    from wideseek.retrieval.intent_guard import build_intent, guard_query

    it = build_intent("贵阳优创办公商业管理有限公司 法人是谁")
    run_q, _ = guard_query("贵阳 创办", it)
    assert "贵阳优创办公商业管理有限公司" in run_q, f"full legal name lost: {run_q!r}"
    assert "法人" in run_q, f"requested facet lost: {run_q!r}"

    it2 = build_intent("北京人和致远科技有限公司 法定代表人")
    # an anchored query is left alone ...
    assert guard_query("人和致远 招聘", it2)[0] == "人和致远 招聘"
    # ... but one that lost the anchor is rebuilt with the full legal name AND the facet
    run_q2, _ = guard_query("北京 科技 招聘", it2)
    assert "北京人和致远科技有限公司" in run_q2, f"full legal name lost: {run_q2!r}"
    assert "法定代表人" in run_q2, f"法定代表人 must stay intact: {run_q2!r}"

    # 法定代表人 must never be cut in half by the stripper
    it2b = build_intent("贵阳优创办公商业管理有限公司 法人是谁")
    kept, _ = guard_query("优创办公商业管理 法定代表人", it2b)
    assert "法定代表人" in kept and "法定代表 " not in kept

    # a short trade name that jieba shreds must still become an anchor
    it3 = build_intent("优创办公 法人")
    assert it3.anchors, "brand rescue failed for a partial company name"

    # ...but a pronoun sentence must never be mistaken for a trade name
    it4 = build_intent("那他的照片呢", fallback_text="杨大琼 贵阳优创")
    assert it4.source == "inherited"
    assert all("那他" not in a for a in it4.anchors)
