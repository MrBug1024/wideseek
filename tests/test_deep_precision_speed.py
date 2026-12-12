"""Regression & capability tests for deep precision, speed, and clue-driven excavation upgrades."""
from __future__ import annotations

import asyncio
import json

from wideseek.config import reset_settings
from wideseek.models import ParsedQuery, SearchHit
from wideseek.providers.base import SearchProvider
from wideseek.providers.deep_sources import (
    ArchiveOrgProvider,
    CrossRefProvider,
    GithubIssuesProvider,
    JuejinProvider,
    PackageRegistryProvider,
)
from wideseek.retrieval.deep_dig import discover_verified_clues
from wideseek.retrieval.fusion import fuse
from wideseek.retrieval.intent_guard import build_intent, guard_query
from wideseek.retrieval.quality import extract_query_anchors, filter_irrelevant_hits
from wideseek.retrieval.query_understanding import QueryUnderstanding
from wideseek.utils import detect_lang


def _hit(url: str, title: str, snippet: str = "", source: str = "searxng:360search", rank: int = 0, **kw) -> SearchHit:
    return SearchHit(url=url, title=title, snippet=snippet, source=source, rank=rank, score=0.75, **kw)


# --------------------------------------------------------------------------- 1. Anchors & Zero CJK Shredding
def test_compound_brands_and_2char_proper_brands_are_preserved():
    it = build_intent("人和数据江南")
    assert "人和数据" in it.anchors
    assert "江南" in it.anchors

    # Proper 2-char Chinese brands containing common characters ("华为", "阿里", "中兴") must never be rejected
    for brand_q, expected in (("华为 昇腾 芯片", "华为"), ("阿里 通义千问 开源", "阿里"), ("中兴 5G 专利", "中兴")):
        b_it = build_intent(brand_q)
        assert expected in b_it.anchors, f"{expected!r} missing from {b_it.anchors}"

    # Sanitizing a query must NEVER shred CJK words into space-separated single characters ("人 和 数据")
    sanitized, verdict = guard_query("人和致远数据 江南 副总经理 简历", it)
    assert sanitized is not None
    assert "人 和" not in sanitized
    assert "人和数据" in sanitized and "江南" in sanitized and "副总经理" in sanitized

    # With evidence-verified co-referent alias, canonical full name passes intact while foreign entities stay blocked
    it_aliased = it.with_verified_aliases(["贵州人和致远数据服务有限责任公司", "人和致远"])
    kept, v_ok = guard_query("贵州人和致远数据服务有限责任公司 江南 副总经理 简历", it_aliased)
    assert v_ok.ok and kept == "贵州人和致远数据服务有限责任公司 江南 副总经理 简历"

    blocked, v_blk = guard_query("江苏普力优创科技有限公司 杭州 咖啡", it_aliased)
    assert not v_blk.ok and "江苏" not in (blocked or "") and "咖啡" not in (blocked or "")


# --------------------------------------------------------------------------- 2. Multi-Anchor Co-Occurrence Precision
def test_multi_anchor_gate_eliminates_all_single_anchor_decoys_for_renhe_jiangnan():
    pq = QueryUnderstanding().heuristic("人和数据江南")
    spec = extract_query_anchors(pq)
    assert "人和数据" in spec.distinctive_terms and "江南" in spec.distinctive_terms

    genuine = [
        _hit(
            "https://baijiahao.baidu.com/s?id=1669729755512010625",
            "贵州人和致远数据服务有限责任公司副总经理江南：“企业随着贵阳大数据一起发展壮大”",
            "2016年3月，江南加入人和数据，如今成为人和数据执股人之一。",
            rank=0,
        ),
        _hit(
            "https://baike.baidu.com/item/%E6%B1%9F%E5%8D%97/60918421",
            "江南（贵州人和致远数据服务有限责任公司党支部书记）_百度百科",
            "江南，贵州人和致远数据服务有限责任公司副总经理、党支部书记。",
            source="searxng:duckduckgo",
            rank=1,
        ),
        _hit(
            "https://cn.linkedin.com/in/jiangnan-renhe",
            "江南 - 人和数据 人和未来 | 领英",
            "贵州人和致远数据服务有限责任公司 副总经理",
            source="searxng:duckduckgo",
            rank=2,
        ),
    ]
    decoys = [
        _hit("https://m.thepaper.cn/baijiahao_9952312", "长江扶贫案例", "人和数据参与贵州大数据扶贫", source="neural", sources=["neural"]),
        _hit("http://www.cixi.gov.cn/art/1.html", "江南吐鲁番 海韵葡萄香_慈溪市人民政府", "慈溪葡萄节活动", source="toutiao"),
        _hit("https://shouyou.3dmgame.com/gl/199510.html", "《江南百景图》数据丢失解决方法", "游戏存档数据找回", source="neural", sources=["neural"]),
        _hit("http://yuanchuang.10jqka.com.cn/20250626/c669193438.shtml", "中科江南：截至2024年底，公司研发人员共696人", "财务数据披露", source="neural", sources=["neural"]),
        _hit("https://www.360kuai.com/pc/9d37", "江南大学萌新数据:26级新生5620人", "男女比例数据分析", source="searxng:360search"),
        _hit("https://gy.newhouse.fang.com/loupan/3314141070.htm", "清镇盛世江南-贵阳清镇盛世江南楼盘详情", "楼盘价格数据", source="neural", sources=["neural"]),
        _hit("https://www.chanmama.com/awemeRank/1.html", "属于四川人的江南古镇_抖音短视频数据查询与分析", "蝉妈妈数据", source="searxng:360search"),
        _hit("http://westlake.hangzhou.gov.cn/art/1.html", "天香人和富贵来", "杭州西湖文化专栏", source="toutiao"),
        _hit("https://zhenghedata.com/", "郑和数据 - 首页", "数据分析平台", source="searxng:duckduckgo"),
    ]
    clean, dropped = filter_irrelevant_hits(genuine + decoys, pq, strict=True)
    assert {h.url for h in clean} == {h.url for h in genuine}
    assert dropped == len(decoys)


def test_comparison_queries_keep_single_entity_official_papers_and_bad_api_urls_dropped():
    pq = QueryUnderstanding().heuristic("对比 vLLM、SGLang 与 TensorRT-LLM 的核心架构差异")
    hits = [
        _hit("https://arxiv.org/abs/2309.06180", "Efficient Memory Management for Large Language Model Serving with PagedAttention", "vLLM serving system architecture"),
        _hit("https://arxiv.org/abs/2312.07104", "SGLang: Efficient Execution of Structured Language Model Programs", "RadixAttention for SGLang"),
        _hit("https://api.crossref.org/v1/works/10.18653%2Fv1%2F2026.findings-eacl.168/transform", "Raw CrossRef Transform", "vLLM SGLang"),
    ]
    out = fuse({"searxng:duckduckgo": hits}, pq, limit=5)
    urls = [h.url for h in out]
    assert "https://arxiv.org/abs/2309.06180" in urls
    assert "https://arxiv.org/abs/2312.07104" in urls
    assert all("api.crossref.org" not in u for u in urls)


# --------------------------------------------------------------------------- 3. Tech Specs, Lang Detect & Official Rank
def test_short_ascii_lang_and_official_pep_outranks_cached_github_issue():
    assert detect_lang("Python 3.13 PEP 703") == "en"
    qu = QueryUnderstanding()
    pq = qu.heuristic("Python 3.13 PEP 703")
    assert pq.lang == "en"
    assert "PEP 703" in pq.core_entities
    assert "docs" in pq.verticals
    # Crisp keyword query skips blocking LLM rewrite
    assert not qu._worth_llm(qu.heuristic("贵阳优创办公商业管理有限公司 法人"))
    # Long conversational sentence still triggers LLM rewrite
    assert qu._worth_llm(qu.heuristic("请帮我查一下，杨大琼曾经在贵州人和致远任职过，后来离职去了哪里？"))

    pep_official = _hit(
        "https://peps.python.org/pep-0703/",
        "PEP 703 – Making the Global Interpreter Lock Optional in CPython",
        "Python 3.13 free-threaded build specification (PEP 703).",
        source="seznam",
        rank=0,
    )
    gh_issue_seznam = _hit(
        "https://github.com/actions/setup-python/issues/771",
        "PEP 703: actions/setup-python python3.13t builds",
        "Support Python 3.13 disable-gil builds for PEP 703.",
        source="seznam",
        rank=1,
    )
    gh_issue_neural = _hit(
        "https://github.com/actions/setup-python/issues/771",
        "PEP 703: actions/setup-python python3.13t builds",
        "Support Python 3.13 disable-gil builds for PEP 703.",
        source="neural",
        rank=0,
    )
    out = fuse({"seznam": [pep_official, gh_issue_seznam], "neural": [gh_issue_neural]}, pq, limit=5)
    assert out[0].url == "https://peps.python.org/pep-0703/"


# --------------------------------------------------------------------------- 4. Clue-Driven Deep Excavation & Straggler Cutoff
def test_discover_verified_clues_mines_full_company_alias_and_buried_links():
    pq = QueryUnderstanding().heuristic("人和数据江南")
    intent = build_intent(pq.original)
    h1 = _hit(
        "https://baijiahao.baidu.com/s?id=1669729755512010625",
        "贵州人和致远数据服务有限责任公司副总经理江南：“企业随着贵阳大数据一起发展壮大”",
        "2016年3月，江南加入人和数据，负责对外宣传与人力资源。",
        links={
            "citations": [
                {"url": "https://www.baidu.com/duty/", "title": "使用百度前必读", "domain": "baidu.com"},
                {"url": "https://baike.baidu.com/item/%E6%B1%9F%E5%8D%97/60918421", "title": "江南 贵州人和致远数据服务有限责任公司", "domain": "baike.baidu.com"},
            ],
            "subpages": [],
        },
    )
    clues = discover_verified_clues(pq, [h1], intent)
    assert "贵州人和致远数据服务有限责任公司" in clues.verified_aliases
    assert any("贵州人和致远数据服务有限责任公司" in fq and "江南" in fq for fq in clues.followup_queries)
    buried_urls = [lk["url"] for lk in clues.buried_links]
    assert "https://baike.baidu.com/item/%E6%B1%9F%E5%8D%97/60918421" in buried_urls
    assert all("baidu.com/duty" not in u for u in buried_urls)


async def test_auto_mode_runs_clue_driven_micro_excavation(monkeypatch):
    reset_settings()
    from types import SimpleNamespace

    from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest

    seen_queries: list[str] = []
    providers = [SimpleNamespace(name="searxng"), SimpleNamespace(name="fixture_archive")]
    monkeypatch.setattr(Orchestrator.get().registry, "for_query", lambda pq: providers)

    async def fake_gather(self, providers, pq, limit, pageno=1):
        seen_queries.append(pq.search_query)
        if "贵州人和致远数据服务有限责任公司" in pq.search_query:
            assert {p.name for p in providers} == {"searxng", "fixture_archive"}
            assert pq.literal_web_query is None
            return {
                "fixture_archive": [
                    _hit(
                        "https://baike.baidu.com/item/%E6%B1%9F%E5%8D%97/60918421",
                        "江南（贵州人和致远数据服务有限责任公司党支部书记）_百度百科",
                        "江南，贵州人和致远数据服务有限责任公司副总经理。",
                        source="searxng:duckduckgo",
                        rank=0,
                    ),
                    _hit(
                        "https://cn.linkedin.com/in/jiangnan-renhe",
                        "江南 - 人和数据 人和未来 | 领英",
                        "贵州人和致远数据服务有限责任公司副总经理江南。",
                        source="searxng:duckduckgo",
                        rank=1,
                    ),
                ]
            }
        return {
            "searxng:360search": [
                _hit(
                    "https://baijiahao.baidu.com/s?id=1669729755512010625",
                    "贵州人和致远数据服务有限责任公司副总经理江南专访",
                    "江南加入人和数据，随贵阳大数据一起发展壮大。",
                    source="searxng:360search",
                    rank=0,
                    text="贵州人和致远数据服务有限责任公司副总经理江南于2016年加入人和数据。",
                ),
            ]
        }

    monkeypatch.setattr(Orchestrator, "_gather", fake_gather)
    monkeypatch.setattr(Orchestrator, "_enrich", lambda self, hits, timeout=None: asyncio.sleep(0))

    resp = await Orchestrator.get().search(
        SearchRequest(query="人和数据江南", mode="auto", num_results=6, use_llm=False, skip_qu_llm=True)
    )
    urls = [r["url"] for r in resp.results]
    assert "https://baike.baidu.com/item/%E6%B1%9F%E5%8D%97/60918421" in urls
    assert "https://cn.linkedin.com/in/jiangnan-renhe" in urls
    assert any(t.get("stage") == "auto_excavate" for t in resp.deep_trace)
    assert len(seen_queries) == 2
    reset_settings()


async def test_gather_cancels_slow_straggler_provider_after_core_hits_arrive():
    from wideseek.retrieval.orchestrator import Orchestrator

    class FastProvider(SearchProvider):
        def __init__(self, name: str, n: int):
            self.name = name
            self.n = n

        async def search(self, pq: ParsedQuery, limit: int, **kw) -> list[SearchHit]:
            return [_hit(f"https://{self.name}.test/{i}", f"{pq.search_query} {i}", source=self.name, rank=i) for i in range(self.n)]

    class HungProvider(SearchProvider):
        name = "hung_secondary"

        async def search(self, pq: ParsedQuery, limit: int, **kw) -> list[SearchHit]:
            await asyncio.sleep(9.0)
            return []

    orch = Orchestrator()
    pq = ParsedQuery(original="vLLM", search_query="vLLM")
    import time

    t0 = time.monotonic()
    res = await orch._gather([FastProvider("searxng", 10), FastProvider("toutiao", 8), HungProvider()], pq, limit=10)
    elapsed = time.monotonic() - t0
    assert "searxng" in res and "toutiao" in res
    assert elapsed < 3.5, f"straggler cutoff should cancel hung provider quickly, took {elapsed:.2f}s"


# --------------------------------------------------------------------------- 5. Deep Vertical Providers Parsing
async def test_deep_vertical_providers_parse_structured_json(respx_mock):
    respx_mock.post("https://api.juejin.cn/search_api/v1/search").respond(
        200,
        json={
            "data": [
                {
                    "result_model": {
                        "article_info": {
                            "article_id": "77015567",
                            "title": "vLLM PagedAttention 显存调度源码深度剖析",
                            "brief_content": "深入解析 vLLM PagedAttention BlockTable 实现原理。",
                            "ctime": "1735689600",
                            "digg_count": 128,
                        },
                        "author_user_info": {"user_name": "ai_eng"},
                        "tags": [{"tag_name": "LLM"}],
                    }
                }
            ]
        },
    )
    respx_mock.get("https://api.github.com/search/issues").respond(
        200,
        json={
            "items": [
                {
                    "html_url": "https://github.com/vllm-project/vllm/issues/4242",
                    "title": "vLLM PagedAttention KV cache OOM fix",
                    "body": "Fix PagedAttention block allocation bug in vLLM.",
                    "comments": 19,
                    "state": "closed",
                    "repository_url": "https://api.github.com/repos/vllm-project/vllm",
                    "user": {"login": "dev1"},
                }
            ]
        },
    )
    respx_mock.get("https://pypi.org/pypi/vllm/json").respond(
        200,
        json={
            "info": {
                "name": "vllm",
                "version": "0.8.0",
                "summary": "High-throughput LLM inference engine with PagedAttention",
                "package_url": "https://pypi.org/project/vllm/",
                "project_urls": {"Documentation": "https://docs.vllm.ai/", "Source": "https://github.com/vllm-project/vllm"},
            }
        },
    )
    respx_mock.get("https://api.crossref.org/works").respond(
        200,
        json={
            "message": {
                "items": [
                    {
                        "DOI": "10.1145/3600006.3613165",
                        "title": ["Efficient Memory Management for LLM Serving with PagedAttention"],
                        "abstract": "<p>vLLM PagedAttention serving paper.</p>",
                        "is-referenced-by-count": 1200,
                        "container-title": ["SOSP"],
                        "published": {"date-parts": [[2023, 10, 23]]},
                    }
                ]
            }
        },
    )
    respx_mock.get("https://archive.org/advancedsearch.php").respond(
        200,
        json={
            "response": {
                "docs": [
                    {
                        "identifier": "vllm-pagedattention-report",
                        "title": "vLLM PagedAttention Architecture Whitepaper",
                        "description": "Archived technical report on vLLM PagedAttention.",
                        "date": "2024-01-01",
                    }
                ]
            }
        },
    )

    pq_zh = QueryUnderstanding().heuristic("vLLM PagedAttention 源码")
    j_hits = await JuejinProvider().search(pq_zh, 5)
    assert j_hits and j_hits[0].url == "https://juejin.cn/post/77015567"

    pq_en = QueryUnderstanding().heuristic("vLLM PagedAttention bug")
    iss_hits = await GithubIssuesProvider().search(pq_en, 5)
    assert iss_hits and iss_hits[0].url == "https://github.com/vllm-project/vllm/issues/4242"

    pkg_hits = await PackageRegistryProvider().search(pq_en, 5)
    assert pkg_hits and pkg_hits[0].url == "https://pypi.org/project/vllm/"
    assert any("docs.vllm.ai" in c["url"] for c in (pkg_hits[0].links or {}).get("citations", []))

    cr_hits = await CrossRefProvider().search(pq_en, 5)
    assert cr_hits and cr_hits[0].url == "https://doi.org/10.1145/3600006.3613165"

    ia_hits = await ArchiveOrgProvider().search(pq_en, 5)
    assert ia_hits and ia_hits[0].url == "https://archive.org/details/vllm-pagedattention-report"


# --------------------------------------------------------------------------- 6. Agent Evidence-Grounded Alias Harvesting
async def test_agent_harvests_verified_alias_for_step2_followup(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.agent.chat import SearchAgent
    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    step_n = {"n": 0}

    async def fake_chat_with_tools(self, messages, tools, **kw):
        step_n["n"] += 1
        if step_n["n"] == 1:
            return {
                "content": "",
                "tool_calls": [{"id": "c1", "name": "web_search", "arguments": json.dumps({"query": "人和数据 江南"})}],
                "finish_reason": "tool_calls",
            }
        if step_n["n"] == 2:
            # Step 2 uses the verified full legal company name discovered from Step 1!
            return {
                "content": "",
                "tool_calls": [
                    {
                        "id": "c2",
                        "name": "web_search",
                        "arguments": json.dumps({"query": "贵州人和致远数据服务有限责任公司 江南 简历"}),
                    }
                ],
                "finish_reason": "tool_calls",
            }
        return {"content": "江南是贵州人和致远数据服务有限责任公司副总经理 [1][2]。", "tool_calls": [], "finish_reason": "stop"}

    executed: list[str] = []

    async def fake_search(self, req):
        executed.append(req.query)
        if len(executed) == 1:
            return SearchResponse(
                query=req.query,
                results=[
                    {
                        "title": "贵州人和致远数据服务有限责任公司副总经理江南专访",
                        "url": "https://baijiahao.baidu.com/s?id=1669729755512010625",
                        "snippet": "2016年3月江南加入人和数据。",
                        "score": 0.85,
                        "sources": ["searxng:360search"],
                    }
                ],
                providers_used=["searxng:360search"],
                latency_ms=10,
            )
        return SearchResponse(
            query=req.query,
            results=[
                {
                    "title": "江南（贵州人和致远数据服务有限责任公司党支部书记）_百度百科",
                    "url": "https://baike.baidu.com/item/%E6%B1%9F%E5%8D%97/60918421",
                    "snippet": "副总经理、党支部书记。",
                    "score": 0.92,
                    "sources": ["searxng:duckduckgo"],
                }
            ],
            providers_used=["searxng:duckduckgo"],
            latency_ms=10,
        )

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "search", fake_search)

    res = await SearchAgent().run_once([{"role": "user", "content": "人和数据江南"}])
    assert executed == ["人和数据 江南", "贵州人和致远数据服务有限责任公司 江南 简历"]
    assert len(res["results"]) == 2
    reset_settings()


def test_llm_client_disables_reasoning_and_recovers_strict_400_errors():
    from wideseek.llm.client import LLMClient

    c = LLMClient()
    eb = c._build_extra_body(False)
    assert eb is not None and eb.get("reasoning_effort") == "none"

    kw = {
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "extra_body": dict(eb),
    }
    assert c._strip_rejected_param(
        "invalid request: text.format.type only supports 'json_schema'; 'json_object' is not supported",
        kw,
    )
    assert "response_format" not in kw and c._supports_json_mode is False

    assert c._strip_rejected_param("the request parameter temperature is invalid: only 1 is allowed", kw)
    assert kw["temperature"] == 1.0

    assert c._strip_rejected_param("unknown parameter reasoning_effort", kw)
    assert "reasoning_effort" not in kw.get("extra_body", {}) and c._supports_reasoning_effort is False

