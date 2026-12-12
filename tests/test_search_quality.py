"""Tests for search quality upgrades: Bing decoy guard, enterprise-farm demotion,
image/person routing, new free & external providers, graded LLM rerank, and Round-2 agent refinement."""
from __future__ import annotations

import json

from wideseek.config import reset_settings
from wideseek.keywords import tokenize_for_match, web_query
from wideseek.models import ParsedQuery, SearchHit
from wideseek.providers.images import So360ImageProvider, _clean_image_query
from wideseek.providers.registry import Registry
from wideseek.providers.searxng import _filter_truncated_serp, _worth_en_variant
from wideseek.providers.toutiao import _extract_toutiao_items
from wideseek.retrieval.fusion import fuse
from wideseek.retrieval.query_understanding import QueryUnderstanding
from wideseek.retrieval.rerank import llm_rerank


def _mk(url: str, title: str, snippet: str = "", source: str = "searxng:360search", rank: int = 0, **kw) -> SearchHit:
    return SearchHit(url=url, title=title, snippet=snippet, source=source, rank=rank, score=0.7, **kw)


# --------------------------------------------------------------------------- 1. Bing decoy guard & @en variant
def test_bing_decoy_guard_rejects_dictionary_and_truncated_serps():
    # Classic cn.bing.com single-character truncation for a Chinese person name
    dict_hits = [
        _mk("https://baike.baidu.com/item/%E6%9D%A8/53911", "杨（汉语汉字）_百度百科", source="searxng:bing", rank=0),
        _mk("https://zdic.net/hans/%E6%9D%A8", "杨 yáng - 汉典", source="searxng:bing", rank=1),
        _mk("https://www.hanyuguoxue.com/zidian/zi-26472", "杨（yáng）- 杨的意思与解释 | 汉语国学", source="searxng:bing", rank=2),
    ]
    assert _filter_truncated_serp("杨大琼 LinkedIn", dict_hits) == []

    # First-word truncation ('Python FastAPI 教程' -> Python.org only, ignoring FastAPI)
    trunc_hits = [
        _mk("https://www.python.org/", "Welcome to Python.org", "The official home of Python", source="searxng:bing", rank=0),
        _mk("https://www.python.org/downloads/", "Download Python", "Python releases", source="searxng:bing", rank=1),
        _mk("https://docs.python.org/", "Python 3.15 documentation", "Python docs", source="searxng:bing", rank=2),
    ]
    assert _filter_truncated_serp("Python FastAPI 教程", trunc_hits) == []

    # Genuine multi-term match is preserved
    real_hits = [
        _mk("https://arxiv.org/abs/1706.03762", "Attention Is All You Need - arXiv", "Transformer architecture", source="searxng:bing", rank=0),
        _mk("https://proceedings.neurips.cc/paper/7181", "Attention is All you Need - NeurIPS", "Vaswani et al.", source="searxng:bing", rank=1),
    ]
    assert len(_filter_truncated_serp("Attention Is All You Need", real_hits)) == 2


def test_worth_en_variant_blocks_bare_platform_word():
    # Stripping Chinese person name '杨大琼' leaving bare 'linkedin' must NOT trigger @en search
    assert not _worth_en_variant("杨大琼 LinkedIn", "杨大琼 LinkedIn", "linkedin")
    assert not _worth_en_variant("罗磊 照片", "罗磊 照片", "photo")
    # Real bilingual technical query SHOULD still trigger @en search
    assert _worth_en_variant("docker compose 安装 教程", "docker compose 安装 教程", "docker compose install tutorial")
    assert _worth_en_variant("小米 SU7 Ultra 评测", "小米 SU7 Ultra 评测", "su7 ultra review")
    # Lossy dictionary translation of Chinese proper-noun fragments must NOT trigger @en noise
    assert not _worth_en_variant("河南实验中学 红色校服 视频", "河南实验中学 红色校服 视频", "experiment")


# --------------------------------------------------------------------------- 2. Keywords & Query Understanding
def test_web_query_compresses_long_chinese_conversation():
    q = "杨大琼，曾经在贵州人和致远数据服务有限责任公司任职过，后面离职去了北京，后来又去了深圳，请找到他的领英信息"
    out = web_query(q)
    assert "杨大琼" in out
    assert "领英" in out
    assert "有限责任公司" not in out
    assert len(out) < len(q)


def test_tokenize_for_match_keeps_cjk_pairs():
    toks = tokenize_for_match("罗磊 贵州人和致远数据服务 照片")
    assert "罗磊" in toks
    assert "人和" in toks
    assert "致远" in toks


def test_qu_routes_person_and_photo_without_hijacking_to_company():
    qu = QueryUnderstanding()
    pq_photo = qu.heuristic("搜索贵州人和致远数据服务有限责任公司法人 罗磊的个人照片")
    assert pq_photo.category == "image"
    assert "images" in pq_photo.verticals
    assert "company" not in pq_photo.verticals

    pq_linkedin = qu.heuristic("杨大琼，曾经在贵州人和致远数据服务有限责任公司任职过，请找到他的领英信息")
    assert pq_linkedin.category == "people"
    assert "people" in pq_linkedin.verticals
    assert "company" not in pq_linkedin.verticals

    pq_comp = qu.heuristic("字节跳动 公司简介")
    assert pq_comp.category == "company"


# --------------------------------------------------------------------------- 3. Enterprise-farm demotion & non-destructive filtering
def test_fuse_demotes_and_caps_enterprise_directories_for_non_company_queries():
    hits = [
        _mk("https://www.qcc.com/firm_1.html", "贵州人和致远数据服务有限责任公司-企查查", rank=0, category="company"),
        _mk("https://aiqicha.baidu.com/human_1", "罗磊-贵州人和致远-爱企查", rank=1, category="company"),
        _mk("https://shuidi.cn/company-1.html", "贵州人和致远-水滴信用", rank=2, category="company"),
        _mk("https://m.qixin.com/company/1", "贵州人和致远-启信宝", rank=3, category="company"),
        _mk(
            "https://www.sohu.com/a/317607237_717699",
            "大数据赋能精准扶贫：罗磊创办的人和数据",
            "长江商学院校友罗磊专访",
            rank=4,
            category="news",
            media={"images": [{"url": "https://img.sohu.com/luolei.jpg", "type": "image_search"}]},
        ),
        _mk(
            "https://baijiahao.baidu.com/s?id=1686859413190648360",
            "我的扶贫故事丨贵州人和致远董事长罗磊",
            "配图报道",
            rank=5,
            category="general",
            media={"images": [{"url": "https://pics4.baidu.com/luolei.jpg", "type": "image_search"}]},
        ),
    ]
    pq = ParsedQuery(
        original="罗磊 贵州人和致远 照片",
        search_query="罗磊 贵州人和致远 照片",
        category="image",
        explicit_category=True,
        verticals=["images"],
        core_entities=["罗磊"],
    )
    out = fuse({"searxng:360search": hits}, pq, limit=6)
    # Real news & baijiahao articles with images MUST outrank enterprise directories AND NOT be dropped by category="image"
    assert out[0].url in ("https://www.sohu.com/a/317607237_717699", "https://baijiahao.baidu.com/s?id=1686859413190648360")
    assert out[1].url in ("https://www.sohu.com/a/317607237_717699", "https://baijiahao.baidu.com/s?id=1686859413190648360")
    # At most 1-2 enterprise directories should survive when better results exist
    corp_urls = [h.url for h in out[:3] if any(d in h.url for d in ("qcc.com", "aiqicha", "shuidi", "qixin"))]
    assert len(corp_urls) <= 1


def test_fuse_filters_dictionary_spam():
    hits = [
        _mk("https://zdic.net/hans/%E6%9D%A8", "杨 yáng - 汉典", rank=0),
        _mk("https://www.hanyuguoxue.com/zidian/zi-26472", "杨（yáng）- 汉语国学", rank=1),
        _mk("https://www.linkedin.com/in/yangdaqiong", "杨大琼 个人主页", rank=2),
    ]
    out = fuse({"searxng:bing": hits}, ParsedQuery(original="杨大琼 领英", search_query="杨大琼 领英"), limit=5)
    assert [h.url for h in out] == ["https://www.linkedin.com/in/yangdaqiong"]


# --------------------------------------------------------------------------- 4. New providers (Toutiao, 360 Images, External APIs)
def test_extract_toutiao_items():
    fake_html = """<html><body>
    <script type="application/json">{"data":{"display":{"title":{"text":"<em>罗磊</em>专访：大数据赋能乡村振兴","url":"https://www.thepaper.cn/news/123"},"summary":{"text":"贵州人和致远董事长罗磊分享实践"}},"publish_time":1700000000,"image_url":"https://img.example.cn/1.jpg","source":"澎湃新闻"}}</script>
    </body></html>"""
    items = _extract_toutiao_items(fake_html, 5)
    assert len(items) == 1
    assert "罗磊" in items[0]["title"]
    assert items[0]["url"] == "https://www.thepaper.cn/news/123"
    assert items[0]["thumbnail"] == "https://img.example.cn/1.jpg"


async def test_so360_image_provider_parses_and_filters(respx_mock):
    assert "有限责任公司" not in _clean_image_query("贵州人和致远数据服务有限责任公司 罗磊 照片")
    respx_mock.get("https://image.so.com/j").respond(
        200,
        json={
            "total": 2,
            "list": [
                {
                    "title": "无关汽车新闻",
                    "img": "https://img.car.cn/1.jpg",
                    "thumb": "https://img.car.cn/t1.jpg",
                    "link": "https://car.cn/1.html",
                    "width": 800,
                    "height": 600,
                },
                {
                    "title": "贵州人和致远董事长罗磊专访配图",
                    "img": "https://pics4.baidu.com/luolei.jpg",
                    "thumb": "https://pics4.baidu.com/luolei_t.jpg",
                    "link": "https://baijiahao.baidu.com/s?id=1686859413190648360",
                    "width": 1080,
                    "height": 720,
                },
            ],
        },
    )
    pq = ParsedQuery(original="罗磊 贵州人和致远 照片", search_query="罗磊 贵州人和致远 照片", category="image", verticals=["images"])
    hits = await So360ImageProvider().search(pq, 5)
    assert len(hits) == 1
    assert hits[0].media["images"][0]["url"] == "https://pics4.baidu.com/luolei.jpg"


def test_registry_routes_free_global_and_domestic_providers():
    reset_settings()
    reg = Registry.get()

    pq_en = ParsedQuery(original="Python 3.13 free-threaded GIL", search_query="Python 3.13 free-threaded GIL")
    names_en = {p.name for p in reg.for_query(pq_en)}
    assert {"searxng", "seznam", "neural"}.issubset(names_en)
    assert "google_news" not in names_en  # evergreen tech query must not blindly trigger news
    assert not ({"serper", "bocha", "tavily", "brave"} & names_en)

    pq_zh = ParsedQuery(original="小米 SU7 Ultra 评测", search_query="小米 SU7 Ultra 评测")
    names_zh = {p.name for p in reg.for_query(pq_zh)}
    assert {"searxng", "toutiao", "seznam", "neural"}.issubset(names_zh)
    assert "google_news" not in names_zh

    pq_img = ParsedQuery(original="SpaceX Starship photo", search_query="SpaceX Starship photo", category="image", verticals=["images"])
    names_img = {p.name for p in reg.for_query(pq_img)}
    assert {"so360_images", "wikimedia_images"}.issubset(names_img)

    pq_med = ParsedQuery(original="CRISPR clinical trial", search_query="CRISPR clinical trial", category="medical", verticals=["medical"])
    assert "pubmed" in {p.name for p in reg.for_query(pq_med)}

    pq_ds = ParsedQuery(original="Qwen3 weights dataset", search_query="Qwen3 weights dataset", category="dataset", verticals=["dataset"])
    assert "huggingface" in {p.name for p in reg.for_query(pq_ds)}

    pq_soc = ParsedQuery(original="Rust async discussion", search_query="Rust async discussion", verticals=["social"])
    assert "hackernews" in {p.name for p in reg.for_query(pq_soc)}
    pq_soc_zh = ParsedQuery(original="Rust 异步框架 V2EX 讨论", search_query="Rust 异步框架 讨论", verticals=["social"])
    assert {"v2ex", "hackernews"}.issubset({p.name for p in reg.for_query(pq_soc_zh)})


def test_spa_shell_detection_and_challenge_guard():
    from wideseek.extraction.fetcher import looks_like_spa_shell

    assert looks_like_spa_shell('<html><body><div id="__next"></div><script src="/app.js"></script></body></html>')
    assert not looks_like_spa_shell("<html><body><article><h1>Normal Static Article</h1><p>Full text here.</p></article></body></html>")
    # Challenge / CAPTCHA pages MUST NEVER trigger headless rendering
    assert not looks_like_spa_shell('<html><body><div id="app"></div><div>Please verify you are human - Cloudflare Turnstile</div></body></html>')
    assert not looks_like_spa_shell('<html><body><div id="root"></div><script>grecaptcha.render()</script></body></html>')


async def test_mcp_dispatcher_exposes_agent_reader_and_image_tools():
    from wideseek.mcp_server import MCPDispatcher

    disp = MCPDispatcher()
    resp = await disp.handle_message({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools = {t["name"]: t for t in resp["result"]["tools"]}
    assert {"wideseek_search", "wideseek_read_webpage", "wideseek_search_images", "wideseek_drilldown"}.issubset(tools)
    assert "time_range" in tools["wideseek_search"]["inputSchema"]["properties"]


# --------------------------------------------------------------------------- 5. Graded LLM rerank & Autonomous Multi-Step Agent
async def test_graded_llm_rerank_demotes_grade_zero_noise(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.llm.client import LLMClient

    async def fake_chat(self, messages, **kw):
        return json.dumps({"grades": [{"i": 1, "s": 3}, {"i": 0, "s": 0}]})

    monkeypatch.setattr(LLMClient, "chat", fake_chat)

    hits = [
        _mk("https://www.qcc.com/firm_1.html", "贵州人和致远-企查查", "注册资本", rank=0),
        _mk("https://baijiahao.baidu.com/s?id=1", "贵州人和致远董事长罗磊专访照片", "罗磊受访现场照片", rank=1),
    ]
    ranked = await llm_rerank("罗磊 贵州人和致远 照片", hits)
    assert ranked[0].url == "https://baijiahao.baidu.com/s?id=1"
    assert ranked[0].extra["llm_grade"] == 3
    assert ranked[1].extra["llm_grade"] == 0
    assert ranked[1].final_score < 0.2
    reset_settings()


async def test_autonomous_agent_iterates_search_and_reads_webpage(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    step_calls = {"n": 0}

    async def fake_chat_with_tools(self, messages, tools, **kw):
        step_calls["n"] += 1
        if step_calls["n"] == 1:
            return {
                "content": "先搜索 Python 3.13 free-threaded 相关资料",
                "tool_calls": [
                    {"id": "call_1", "name": "web_search", "arguments": json.dumps({"query": "Python 3.13 free-threaded GIL"})},
                ],
                "finish_reason": "tool_calls",
            }
        if step_calls["n"] == 2:
            # Parallel multi-step: refine search AND open authoritative webpage
            return {
                "content": "补充搜索 PEP 703 并读取官方文档提取细节",
                "tool_calls": [
                    {"id": "call_2", "name": "web_search", "arguments": json.dumps({"query": "PEP 703 free-threaded CPython"})},
                    {"id": "call_3", "name": "read_webpage", "arguments": json.dumps({"url": "https://docs.python.org/3/whatsnew/3.13.html", "focus_query": "free-threaded"})},
                ],
                "finish_reason": "tool_calls",
            }
        return {
            "content": "Python 3.13 实验性支持了 PEP 703 提出的无 GIL（free-threaded）模式 [1][2]。",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    searched_queries: list[str] = []
    read_urls: list[str] = []

    async def fake_search(self, req):
        searched_queries.append(req.query)
        if len(searched_queries) == 1:
            return SearchResponse(
                query=req.query,
                results=[
                    {
                        "title": "What's New In Python 3.13",
                        "url": "https://docs.python.org/3/whatsnew/3.13.html",
                        "snippet": "Experimental free-threaded build mode (PEP 703).",
                        "score": 0.92,
                        "sources": ["searxng:google", "seznam"],
                    }
                ],
                providers_used=["searxng:google", "seznam"],
                latency_ms=10,
            )
        return SearchResponse(
            query=req.query,
            results=[
                {
                    "title": "PEP 703 – Making the Global Interpreter Lock Optional in CPython",
                    "url": "https://peps.python.org/pep-0703/",
                    "snippet": "Detailed design for optional GIL.",
                    "score": 0.95,
                    "sources": ["searxng:google"],
                }
            ],
            providers_used=["searxng:google"],
            latency_ms=10,
        )

    async def fake_drilldown(self, url, **kw):
        read_urls.append(url)
        return {
            "page": {
                "title": "What's New In Python 3.13",
                "url": url,
                "description": "Official release notes",
                "text": "CPython 3.13 adds experimental support for running with the global interpreter lock disabled (PEP 703).",
                "highlights": ["experimental support for running with the global interpreter lock disabled"],
                "outline": [{"level": 1, "title": "Free-threaded CPython"}],
                "media": {},
                "links": {"citations": []},
            },
            "subpages": [],
        }

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "search", fake_search)
    monkeypatch.setattr(Orchestrator, "drilldown", fake_drilldown)

    res = await SearchAgent().run_once([{"role": "user", "content": "Python 3.13 无 GIL 模式是怎么实现的？"}])
    assert res["steps"] == 2
    assert searched_queries == ["Python 3.13 free-threaded GIL", "PEP 703 free-threaded CPython"]
    assert read_urls == ["https://docs.python.org/3/whatsnew/3.13.html"]
    assert "[1]" in res["answer"]
    assert len(res["results"]) == 2
    assert "PEP 703" in (res["results"][0].get("text") or "")
    reset_settings()
