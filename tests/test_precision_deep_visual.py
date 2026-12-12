"""Comprehensive tests for Agent-native search quality:
1. Smart intent-driven provider routing (broad relevant coverage, zero blind shotgunning)
2. Canonical content deduplication (1000 reposts -> single most authoritative/original source)
3. Strict relevance gating (zero-noise guarantee, never backfilling grade-0 garbage)
4. Multi-hop Deep Search (mode="deep")
5. Visual / Photo Deep Search (binary metadata extraction, VLM forensics, /v1/search/image, MCP & Agent)
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import struct
import zlib

from fastapi.testclient import TestClient

from wideseek.api.app import create_app
from wideseek.config import reset_settings
from wideseek.models import ParsedQuery, SearchHit
from wideseek.providers.registry import Registry
from wideseek.providers.searxng import SearxngProvider
from wideseek.retrieval.quality import authority_profile, deduplicate_canonical, filter_irrelevant_hits
from wideseek.retrieval.query_understanding import QueryUnderstanding
from wideseek.retrieval.visual_search import extract_image_metadata, visual_deep_search


def _hit(url: str, title: str, snippet: str = "", source: str = "searxng:google", rank: int = 0, **kw) -> SearchHit:
    return SearchHit(url=url, title=title, snippet=snippet, source=source, rank=rank, score=0.75, **kw)


# --------------------------------------------------------------------------- 1. Smart Intent-Driven Routing
def test_smart_routing_avoids_irrelevant_providers():
    reset_settings()
    reg = Registry.get()
    qu = QueryUnderstanding()

    # Domain-scoped fast path: site:arxiv.org must NOT waste time on toutiao/google_news/wikipedia/csdn
    pq_site = qu.heuristic("PagedAttention site:arxiv.org")
    names_site = {p.name for p in reg.for_query(pq_site)}
    assert {"arxiv", "searxng", "neural"}.issubset(names_site)
    assert not ({"toutiao", "google_news", "wikipedia", "csdn", "seznam"} & names_site)

    # Academic routing supplements the general web. Language alone does not imply news.
    pq_paper = qu.heuristic("Attention Is All You Need 论文")
    names_paper = {p.name for p in reg.for_query(pq_paper)}
    assert {"arxiv", "semantic_scholar", "openalex", "searxng"}.issubset(names_paper)
    assert {"toutiao", "seznam"} <= names_paper
    assert "google_news" not in names_paper
    assert "csdn" not in names_paper

    # Non-AI code query: must NOT trigger huggingface or google_news
    pq_rust = qu.heuristic("Rust Actix web framework github")
    names_rust = {p.name for p in reg.for_query(pq_rust)}
    assert {"github", "stackoverflow", "searxng"}.issubset(names_rust)
    assert "huggingface" not in names_rust
    assert "google_news" not in names_rust

    # AI code query: SHOULD trigger github + huggingface
    pq_ai_code = qu.heuristic("vLLM PagedAttention LLM inference github")
    names_ai = {p.name for p in reg.for_query(pq_ai_code)}
    assert {"github", "huggingface", "searxng"}.issubset(names_ai)


async def test_searxng_blocks_noisy_engines_like_naver_and_gentoo(respx_mock):
    payload = {
        "results": [
            {"url": "https://docs.python.org/3/", "title": "Python Docs", "content": "Official Python docs", "engine": "google", "score": 3.0},
            {"url": "https://blog.naver.com/spam/1", "title": "Korean Spam", "content": "irrelevant", "engine": "naver", "score": 5.0},
            {"url": "https://wiki.gentoo.org/wiki/Python", "title": "Gentoo Python", "content": "gentoo", "engine": "gentoo", "score": 4.0},
            {"url": "https://news.example.com/1", "title": "Random News", "content": "news", "engine": "brave.news", "score": 4.0},
        ],
    }
    respx_mock.get("http://sx.test/search").respond(200, json=payload)
    hits = await SearxngProvider("http://sx.test", ["general"], 5, 10).search(
        ParsedQuery(original="Python docs", search_query="Python docs", lang="en"), 10
    )
    assert [h.url for h in hits] == ["https://docs.python.org/3/"]


# --------------------------------------------------------------------------- 2. Canonical Content Dedup & Authority
def test_canonical_dedup_collapses_syndicated_reposts_to_single_authoritative_origin():
    pq = ParsedQuery(original="深度解析 DeepSeek R1 推理模型发布", search_query="DeepSeek R1 推理模型 发布", core_entities=["DeepSeek"])
    repost_body = "DeepSeek 正式发布新一代推理模型 DeepSeek-R1，在数学与代码基准测试中大幅突破并全面开源权重与技术报告。"
    hits = [
        _hit(
            "https://baijiahao.baidu.com/s?id=1001",
            "重磅！DeepSeek 正式发布 R1 推理模型全面开源 - 百度百家号",
            f"来源：澎湃新闻。{repost_body}",
            rank=0,
            published_date=dt.date(2025, 1, 22),
        ),
        _hit(
            "https://www.sohu.com/a/2002_123",
            "DeepSeek 正式发布 R1 推理模型全面开源_搜狐网",
            f"转载自澎湃新闻：{repost_body}",
            rank=1,
            published_date=dt.date(2025, 1, 22),
        ),
        _hit(
            "https://www.163.com/dy/article/3003.html",
            "DeepSeek 正式发布 R1 推理模型全面开源 - 网易新闻",
            repost_body,
            rank=2,
            published_date=dt.date(2025, 1, 23),
        ),
        _hit(
            "https://news.qq.com/rain/a/4004",
            "震惊！行业地震了（改写标题）",
            repost_body,  # completely rewritten title, identical body!
            rank=3,
            published_date=dt.date(2025, 1, 23),
        ),
        _hit(
            "https://www.thepaper.cn/newsDetail_forward_9999",
            "DeepSeek 正式发布 R1 推理模型全面开源 - 澎湃新闻",
            repost_body,
            rank=4,
            published_date=dt.date(2025, 1, 20),
        ),
    ]
    out, collapsed = deduplicate_canonical(hits, pq)
    assert len(out) == 1
    assert collapsed == 4
    assert out[0].url == "https://www.thepaper.cn/newsDetail_forward_9999"
    assert out[0].extra["duplicate_count"] == 4
    assert out[0].extra["authority_tier"] == "authoritative"
    assert out[0].published_date == dt.date(2025, 1, 20)
    assert len(out[0].extra.get("also_seen_on") or []) >= 3


def test_canonical_dedup_collapses_same_arxiv_paper_across_providers():
    pq = ParsedQuery(original="vLLM PagedAttention paper", search_query="vLLM PagedAttention", category="research paper")
    hits = [
        _hit(
            "https://www.semanticscholar.org/paper/abc123",
            "Efficient Memory Management for Large Language Model Serving with PagedAttention",
            "vLLM PagedAttention memory management",
            source="semantic_scholar",
            rank=0,
            extra={"arxiv_id": "2309.06180", "citations": 2500},
        ),
        _hit(
            "https://arxiv.org/pdf/2309.06180",
            "Efficient Memory Management for Large Language Model Serving with PagedAttention (PDF)",
            "vLLM PagedAttention PDF",
            source="searxng:google",
            rank=1,
            extra={"pdf_url": "https://arxiv.org/pdf/2309.06180"},
        ),
        _hit(
            "https://arxiv.org/abs/2309.06180",
            "Efficient Memory Management for Large Language Model Serving with PagedAttention",
            "vLLM PagedAttention abstract",
            source="arxiv",
            rank=2,
            extra={"arxiv_id": "2309.06180", "pdf_url": "https://arxiv.org/pdf/2309.06180"},
        ),
    ]
    out, collapsed = deduplicate_canonical(hits, pq)
    assert len(out) == 1
    assert collapsed == 2
    assert out[0].url == "https://arxiv.org/abs/2309.06180"
    assert out[0].extra["citations"] == 2500
    assert out[0].extra["pdf_url"] == "https://arxiv.org/pdf/2309.06180"


def test_authority_profile_detects_official_entity_domain():
    pq = ParsedQuery(original="vLLM docs", search_query="vLLM docs", core_entities=["vLLM"])
    official = _hit("https://docs.vllm.ai/en/latest/", "vLLM Documentation", "vLLM official docs")
    repost = _hit("https://blog.csdn.net/u1/article/123", "vLLM 部署指南", "本文转载自 docs.vllm.ai")
    p_off = authority_profile(official, pq)
    p_rep = authority_profile(repost, pq)
    assert p_off.tier == "primary" and p_off.is_official_entity
    assert p_rep.tier == "aggregator" and p_rep.is_repost
    assert p_off.score > p_rep.score + 0.5


# --------------------------------------------------------------------------- 3. Strict Relevance Noise Gate
def test_strict_relevance_gate_drops_zero_overlap_and_stale_neural_hits():
    pq = ParsedQuery(original="SGLang RadixAttention benchmark", search_query="SGLang RadixAttention benchmark", core_entities=["SGLang"])
    hits = [
        _hit("https://github.com/sgl-project/sglang", "SGLang: Fast Serving Framework", "RadixAttention benchmark throughput", source="github"),
        _hit("https://example.com/cooking", "Best Pasta Recipes 2025", "Boil water and add salt", source="seznam"),
        _hit("https://old-cache.example/misc", "Generic System Benchmark", "Old unrelated cached page", source="neural", sources=["neural"]),
    ]
    clean, dropped = filter_irrelevant_hits(hits, pq, strict=True)
    assert [h.url for h in clean] == ["https://github.com/sgl-project/sglang"]
    assert dropped == 2


async def test_orchestrator_never_backfills_grade_zero_noise(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest

    async def fake_gather(self, providers, pq, limit, pageno=1):
        return {
            "searxng:google": [
                _hit("https://docs.vllm.ai/en/latest/", "vLLM Official Docs", "vLLM PagedAttention official guide", rank=0),
                _hit("https://spam.example.com/vllm-clickbait", "vLLM unrelated clickbait", "vLLM buy cheap seo", rank=1),
                _hit("https://spam2.example.com/vllm-ad", "vLLM random ad", "vLLM coupon code", rank=2),
            ]
        }

    async def fake_chat(self, messages, **kw):
        return json.dumps({"grades": [{"i": 0, "s": 3}, {"i": 1, "s": 0}, {"i": 2, "s": 0}]})

    monkeypatch.setattr(Orchestrator, "_gather", fake_gather)
    monkeypatch.setattr(Orchestrator, "_enrich", lambda self, hits, timeout=None: __import__("asyncio").sleep(0))
    monkeypatch.setattr(LLMClient, "chat", fake_chat)

    resp = await Orchestrator.get().search(SearchRequest(query="vLLM PagedAttention", num_results=8, mode="auto", skip_qu_llm=True))
    # Only the genuine grade-3 result survives; grade-0 noise is NEVER backfilled!
    assert [r["url"] for r in resp.results] == ["https://docs.vllm.ai/en/latest/"]
    assert resp.filtered_noise_count >= 2
    reset_settings()


# --------------------------------------------------------------------------- 4. Deep Multi-Hop Search
async def test_deep_search_executes_hop2_followup_and_citation_drilldown(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.extraction.fetcher import FetchedPage
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval import orchestrator as orch_mod
    from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest

    async def fake_chat_json(self, messages, **kw):
        user_txt = str(messages[-1].get("content") or "")
        if "search query analyser" in user_txt:
            return {
                "search_query": "PEP 703 Python 3.13 free-threaded",
                "core_entities": ["PEP 703"],
                "expansions": ["Python 3.13 disable GIL"],
                "category": "documentation",
                "intent": "web",
                "language": "en",
            }
        if "Deep Search planner" in user_txt:
            return {
                "followup_queries": ["PEP 703 nogil Sam Gross"],
                "drill_indices": [0],
            }
        return {"grades": [{"i": 0, "s": 3}, {"i": 1, "s": 3}, {"i": 2, "s": 2}]}

    async def fake_gather(self, providers, pq, limit, pageno=1):
        if "Sam Gross" in pq.search_query:
            return {
                "searxng:google": [
                    _hit("https://discuss.python.org/t/pep-703-accepted", "PEP 703 Accepted - Sam Gross", "Steering Council accepted PEP 703 free-threaded Python", rank=0)
                ]
            }
        return {
            "searxng:google": [
                _hit(
                    "https://docs.python.org/3/whatsnew/3.13.html",
                    "What's New In Python 3.13",
                    "Experimental free-threaded build mode (PEP 703).",
                    rank=0,
                    text="Python 3.13 introduces PEP 703 free-threaded mode without the GIL.",
                    links={"citations": [{"url": "https://peps.python.org/pep-0703/", "title": "PEP 703 Specification", "domain": "peps.python.org"}], "subpages": []},
                )
            ]
        }

    async def fake_fetch_many(urls, **kw):
        out = []
        for u in urls:
            if "pep-0703" in u:
                html = b"<html><head><title>PEP 703 - Making the Global Interpreter Lock Optional</title></head><body><article><h1>PEP 703 Specification</h1><p>PEP 703 specifies biased reference counting, deferred reference counting, immortal objects, and mimalloc heap partitioning for free-threaded CPython 3.13 builds without the GIL.</p></article></body></html>"
            else:
                html = b"<html><head><title>Steering Council Acceptance of PEP 703</title></head><body><article><h1>PEP 703 Discussion</h1><p>The Python Steering Council announced formal acceptance of Sam Gross's PEP 703 proposal across three rollout phases starting with experimental support in Python 3.13.</p></article></body></html>"
            out.append(FetchedPage(url=u, final_url=u, status=200, content_type="text/html", body=html))
        return out

    monkeypatch.setattr(LLMClient, "chat_json", fake_chat_json)
    monkeypatch.setattr(Orchestrator, "_gather", fake_gather)
    monkeypatch.setattr(orch_mod, "fetch_many", fake_fetch_many)

    resp = await Orchestrator.get().search(SearchRequest(query="Python 3.13 free-threaded PEP 703", mode="deep", num_results=6))
    assert resp.search_type == "deep"
    urls = [r["url"] for r in resp.results]
    primary = next(r for r in resp.results if r["url"] == "https://peps.python.org/pep-0703/")
    assert primary["highlight_source"] == "page"
    assert any("deferred reference counting" in text for text in primary["highlights"])
    assert "https://discuss.python.org/t/pep-703-accepted" in urls
    stages = [s["stage"] for s in resp.deep_trace]
    assert stages == ["decompose", "hop1", "hop2", "finalize"]
    reset_settings()


# --------------------------------------------------------------------------- 5. Visual / Photo Deep Search
def _make_png_with_text(width: int = 32, height: int = 24, text_meta: dict[str, str] | None = None) -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + b"\xff\x80\x40" * width for _ in range(height))
    idat = zlib.compress(raw_scanlines)
    parts = [b"\x89PNG\r\n\x1a\n", chunk(b"IHDR", ihdr)]
    for k, v in (text_meta or {}).items():
        parts.append(chunk(b"tEXt", k.encode("latin-1") + b"\x00" + v.encode("utf-8")))
    parts.append(chunk(b"IDAT", idat))
    parts.append(chunk(b"IEND", b""))
    return b"".join(parts)


def test_extract_image_metadata_reads_png_dimensions_and_text_chunks():
    png = _make_png_with_text(640, 480, {"Author": "WideSeek Photographer", "Description": "Tokyo Tower Night"})
    meta = extract_image_metadata(png)
    assert meta["mime"] == "image/png"
    assert meta["width"] == 640 and meta["height"] == 480
    assert meta["png_text"]["Author"] == "WideSeek Photographer"
    assert meta["png_text"]["Description"] == "Tokyo Tower Night"


async def test_visual_deep_search_and_api_and_mcp(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.llm.client import LLMClient
    from wideseek.mcp_server import MCPDispatcher
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    png = _make_png_with_text(100, 80, {"Title": "Eiffel Tower"})
    data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")

    async def fake_chat_json(self, messages, **kw):
        return {
            "summary": "照片展示了法国巴黎埃菲尔铁塔夜景。",
            "category": "landmark",
            "ocr_text": ["TOUR EIFFEL"],
            "entities": [{"name": "Eiffel Tower", "type": "place", "confidence": "high"}],
            "visual_clues": ["iron lattice tower", "Paris landmark"],
            "search_queries": ["Eiffel Tower Paris official history", "埃菲尔铁塔 介绍"],
            "image_query": "Eiffel Tower",
        }

    async def fake_search(self, req):
        return SearchResponse(
            query=req.query,
            results=[
                {
                    "title": "Eiffel Tower Official Site",
                    "url": "https://www.toureiffel.paris/en",
                    "snippet": "Official website of the Eiffel Tower in Paris.",
                    "score": 0.96,
                    "sources": ["searxng:google"],
                    "authority": {"tier": "primary", "label": "官方来源", "score": 0.98},
                },
                {
                    "title": "Eiffel Tower Official Site - 搜狐网",
                    "url": "https://www.sohu.com/a/eiffel_dup",
                    "snippet": "Official website of the Eiffel Tower in Paris.",
                    "score": 0.72,
                    "sources": ["toutiao"],
                },
            ],
            providers_used=["searxng:google", "toutiao"],
            total_candidates=4,
            deduped_count=1,
            filtered_noise_count=1,
            latency_ms=12,
        )

    monkeypatch.setattr(LLMClient, "chat_json", fake_chat_json)
    monkeypatch.setattr(Orchestrator, "search", fake_search)
    monkeypatch.setattr(Orchestrator, "_enrich", lambda self, hits, timeout=None: __import__("asyncio").sleep(0))

    # 1. Direct visual_deep_search
    res = await visual_deep_search(image_base64=data_url, query="这是哪里？", deep=True)
    assert res["visual_analysis"]["category"] == "landmark"
    assert res["visual_analysis"]["entities"][0]["name"] == "Eiffel Tower"
    assert len(res["results"]) == 1  # Sohu repost collapsed into official toureiffel.paris!
    assert res["results"][0]["url"] == "https://www.toureiffel.paris/en"

    # 2. REST API /v1/search/image
    app = create_app()
    client = TestClient(app)
    r = client.post("/v1/search/image", json={"imageBase64": data_url, "query": "这是哪里？"})
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["url"] == "https://www.toureiffel.paris/en"

    # 3. MCP tool wideseek_visual_search
    disp = MCPDispatcher()
    tl = await disp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert "wideseek_visual_search" in {t["name"] for t in tl["result"]["tools"]}
    tc = await disp.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "wideseek_visual_search", "arguments": {"image_base64": data_url}},
        }
    )
    assert not tc["result"]["isError"]
    parsed = json.loads(tc["result"]["content"][0]["text"])
    assert parsed["visual_analysis"]["category"] == "landmark"
    reset_settings()


async def test_multimodal_agent_emits_visual_analysis_and_passes_image(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient

    png = _make_png_with_text(64, 64, {"Description": "Test Photo"})
    data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")

    async def fake_chat_json(self, messages, **kw):
        return {
            "summary": "测试照片描述",
            "category": "product",
            "ocr_text": ["MODEL-X9"],
            "entities": [{"name": "MODEL-X9", "type": "product", "confidence": "high"}],
            "visual_clues": ["silver chassis"],
            "search_queries": ["MODEL-X9 specs"],
            "image_query": "MODEL-X9",
        }

    captured_msgs = []

    async def fake_chat_with_tools(self, messages, tools, **kw):
        captured_msgs.extend(messages)
        return {"content": "这是 MODEL-X9 产品。", "tool_calls": [], "finish_reason": "stop"}

    monkeypatch.setattr(LLMClient, "chat_json", fake_chat_json)
    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)

    events = [
        ev
        async for ev in SearchAgent().stream_turn(
            [{"role": "user", "content": "这是什么产品？", "images": [data_url]}]
        )
    ]
    vis_events = [e for e in events if e.get("type") == "visual_analysis"]
    assert len(vis_events) == 1
    assert vis_events[0]["analysis"]["ocr_text"] == ["MODEL-X9"]
    # Verify multimodal image content was passed to chat_with_tools
    user_msg = [m for m in captured_msgs if m.get("role") == "user"][-1]
    assert isinstance(user_msg["content"], list)
    assert any(p.get("type") == "image_url" for p in user_msg["content"])
    reset_settings()


# --------------------------------------------------------------------------- 6. Chinese Entity / Company / Polysemy Precision Regression
def test_chinese_company_and_person_precision_gate_eliminates_all_real_noise():
    qu = QueryUnderstanding()
    pq = qu.heuristic("白巧 贵阳优创办公商业管理有限公司")
    # Real genuine matches from sogou
    real_hits = [
        _hit(
            "https://www.qixin.com/financing/a20b11c3",
            "贵阳优创办公商业管理有限公司-启信宝",
            "贵阳优创办公商业管理有限公司工商注册信息、股东及高管信息",
            source="searxng:sogou",
        ),
        _hit(
            "https://jy.hnust.edu.cn/detail/company?company_id=277595",
            "贵阳优创办公商业管理有限公司",
            "贵阳优创办公商业管理有限公司校园招聘与公司简介",
            source="searxng:sogou",
        ),
        _hit(
            "https://m.ubaike.cn/show_30641238.html",
            "贵阳优创办公商业管理有限公司_李忠文_工商注册信息_红盾查询网",
            "贵阳优创办公商业管理有限公司法定代表人及经营范围",
            source="searxng:sogou",
        ),
    ]
    # Exact noise categories that previously leaked into results
    noise_hits = [
        _hit("https://ygymgroup.com/about", "Company Profile - About Us - YGYM Translation Service Co., Ltd.", "Professional translation services Co., Ltd.", source="seznam"),
        _hit("https://cz.henanyugong.com/", "O nás – Henan Yugong Stroje Co., Ltd", "Henan Yugong Stroje Co., Ltd", source="seznam"),
        _hit("https://rainbow-hongqiao.com/gy", "Case Study - Guiyang Longdongbao International Airport", "Guiyang airport project", source="seznam"),
        _hit("https://zh.wikipedia.org/wiki/贵州大学", "贵州大学 - 维基百科", "位于中国贵州省贵阳市的综合性大学，1902年创办", source="wikipedia"),
        _hit("https://zh.wikipedia.org/wiki/徐秉龙", "徐秉龙 - 维基百科", "出生于贵阳的中国内地男歌手", source="wikipedia"),
        _hit("https://baijiahao.baidu.com/s?id=1", "贵州人和致远数据服务有限责任公司董事长罗磊", "贵州大数据扶贫公司", source="neural", sources=["neural"]),
        _hit("https://uhpc.yhmqgrc.com/", "贵阳UHPC挂板生产厂家", "贵阳建材有限公司生产厂家", source="toutiao"),
        _hit("https://newsghexport.shobserver.cn/1", "最后1天!仲盛这场抹茶甜品节别错过", "白巧抹茶慕斯、白巧克力甜品限时品尝", source="toutiao"),
        _hit("https://static.zhoudaosh.com/1", "好时巧克力被爆或退出中国市场", "牛奶巧克力与白巧克力产品仍在商超销售", source="toutiao"),
        _hit("https://appdetail.netwin.cn/1", "茉莉奶白致歉!奶茶喝出完整塑料袋", "茶饮品牌开放加盟", source="toutiao"),
        _hit("https://www.qcc.com/firm_js.html", "江苏普力优创科技有限公司 - 企查查", "江苏普力优创科技有限公司位于江苏省苏州市", source="toutiao"),
        _hit("https://www.qcc.com/firm_cn.html", "优创科技(中国)有限公司 - 企查查", "优创科技(中国)有限公司注册于上海市", source="toutiao"),
        _hit("https://www.foodtalks.cn/company/1", "优创材料-FoodTalks食品公司库", "食品包装材料企业优创材料", source="toutiao"),
        _hit("https://www.zhipin.com/gongsi/1", "「广州白巧志贸易招聘」-BOSS直聘", "广州白巧志贸易有限公司招聘运营", source="toutiao"),
        _hit("https://zhuanlan.zhihu.com/p/661436384", "在去过三次贵阳之后，我决定写一篇贵阳旅游攻略", "贵阳十大景点游玩攻略", source="searxng:bing"),
        _hit("https://toutiao.com/article/999", "小南洋餐厅金秋时令菜系雅致上线", "寻桂品秋赏味淮扬菜", source="toutiao"),
    ]
    clean, dropped = filter_irrelevant_hits(real_hits + noise_hits, pq, strict=True)
    clean_urls = {h.url for h in clean}
    assert clean_urls == {h.url for h in real_hits}
    assert dropped == len(noise_hits)


def test_exact_quoted_phrase_and_routing_and_bing_company_truncation():
    from wideseek.providers.searxng import _filter_truncated_serp

    qu = QueryUnderstanding()
    # 1. Exact quoted phrase enforcement
    pq_q = qu.heuristic('"优创办公" 贵阳')
    hits = [
        _hit("https://a.example/1", "贵阳优创办公商业管理有限公司", "位于贵阳市"),
        _hit("https://b.example/2", "贵阳高新区办公楼租赁", "贵阳优质办公空间"),
    ]
    clean, dropped = filter_irrelevant_hits(hits, pq_q, strict=True)
    assert [h.url for h in clean] == ["https://a.example/1"]
    assert dropped == 1

    # 2. Romanized multiword names can be searched on the general Latin-script index.
    reset_settings()
    reg = Registry.get()
    pq_sme = qu.heuristic("贵阳优创办公商业管理有限公司")
    assert "wikipedia" not in {p.name for p in reg.for_query(pq_sme)}
    pq_pinyin = qu.heuristic("Guiyang Youchuang Office Commercial Management Co Ltd")
    assert "seznam" in {p.name for p in reg.for_query(pq_pinyin)}

    # 3. Bing truncating company name to city prefix ("贵阳") is completely rejected
    bing_city_decoys = [
        _hit("https://baike.baidu.com/item/贵阳市", "贵阳市_百度百科", "贵州省省会", source="searxng:bing"),
        _hit("https://www.guiyang.gov.cn/", "贵阳市人民政府", "贵阳政务网", source="searxng:bing"),
        _hit("https://zhuanlan.zhihu.com/p/661436384", "贵阳旅游攻略", "贵阳景点推荐", source="searxng:bing"),
    ]
    assert _filter_truncated_serp("贵阳优创办公商业管理有限公司", bing_city_decoys) == []

