"""Search-capability improvements: scoped routing, zero-result rescue, docs/repo ranking,
chat-history hygiene and Exa-style answer citations. Offline and deterministic."""
from __future__ import annotations

import asyncio
import base64

import pytest

from wideseek.agent.chat import strip_sources_footer
from wideseek.api.app import _answer_citations
from wideseek.models import ParsedQuery, SearchHit
from wideseek.providers.registry import Registry
from wideseek.providers.searxng import SearxngProvider
from wideseek.retrieval.fusion import fuse_with_stats
from wideseek.retrieval.quality import apply_rerank_floor, filter_irrelevant_hits


def _hit(url: str, title: str, snippet: str = "", source: str = "searxng", rank: int = 0) -> SearchHit:
    return SearchHit(url=url, title=title, snippet=snippet, source=source, rank=rank, score=0.5)


def test_scoped_open_web_domain_gets_global_complement_provider():
    pq = ParsedQuery(original="rate limiting", search_query="rate limiting", include_domains=["cloudflare.com"])
    names = {p.name for p in Registry.get().for_query(pq)}
    assert {"searxng", "neural", "seznam"}.issubset(names)


def test_scoped_cjk_domain_does_not_use_seznam():
    pq = ParsedQuery(original="限流 算法", search_query="限流 算法", include_domains=["cloudflare.com"])
    assert "seznam" not in {p.name for p in Registry.get().for_query(pq)}


def test_searxng_breaker_needs_repeated_failures(monkeypatch):
    prov = SearxngProvider("http://127.0.0.1:1", ["general"], 0.1)

    async def failing(*_a, **_k):
        return [], False

    monkeypatch.setattr(prov, "_search", failing)
    pq = ParsedQuery(original="hello world", search_query="hello world")
    assert asyncio.run(prov.search(pq, 5)) == [] and prov._down_until == 0.0
    assert asyncio.run(prov.search(pq, 5)) == [] and prov._down_until == 0.0
    assert asyncio.run(prov.search(pq, 5)) == []
    assert prov._down_until > 0.0


def test_weak_rescue_is_capped_and_never_pads_a_good_pool(isolated_settings):
    isolated_settings.rescue_max_hits = 1
    hits = [_hit(f"https://unit.test/{i}", "query") for i in range(3)]
    for h, score in zip(hits, [0.10, 0.15, 0.01], strict=True):
        h.rerank_score = score
    assert apply_rerank_floor(hits) == [hits[1]] and hits[1].extra["low_confidence"]
    hits[0].rerank_score = 0.9
    assert apply_rerank_floor(hits) == [hits[0]]
    assert apply_rerank_floor([hits[2]]) == []


def test_rescue_respects_quotes():
    pq = ParsedQuery(original='"zxqv unique phrase" docs', search_query='"zxqv unique phrase" docs')
    hits = [_hit("https://a.test/p", "docs page", "zxqv unique")]
    assert filter_irrelevant_hits(hits, pq, rescue_limit=5) == ([], 1)


@pytest.mark.parametrize("project", ["riverquill", "cedarmesh"])
def test_repo_ranking_uses_query_and_repository_shape(project):
    pq = ParsedQuery(original=f"{project} repository", search_query=f"{project} repository", category="github")
    other = _hit("https://journal.test/posts/42", f"Installing {project}", rank=0)
    repo = _hit(f"https://forge.test/team/{project}", f"team/{project}", rank=1)
    cands, _ = fuse_with_stats({"web": [other, repo]}, pq, 5, strict_filter=False, dedup_canonical=False)
    assert cands[0].url == repo.url


@pytest.mark.parametrize("project", ["riverquill", "cedarmesh"])
def test_docs_ranking_depends_on_structure_topic_and_setting(project, isolated_settings):
    pq = ParsedQuery(original=f"{project} merge", search_query=f"{project} merge", category="documentation")

    def rank():
        blog = _hit("https://community.test/post/1", f"Using {project} merge", rank=0)
        docs = _hit("https://manuals.test/reference/join", f"{project}.merge reference", rank=1)
        unrelated = _hit("https://manuals.test/docs/help", "Contact us", rank=2)
        return fuse_with_stats({"web": [blog, docs, unrelated]}, pq, 5, strict_filter=False, dedup_canonical=False)[0]

    assert rank()[0].url.endswith("/reference/join")
    isolated_settings.tech_official_doc_bonus = 0
    assert rank()[0].url.endswith("/post/1")


def test_strip_sources_footer_removes_trailing_block_only():
    txt = "Answer body [1].\n\n---\nSources:\n[1] A - https://a.example\n[2] B - https://b.example"
    assert strip_sources_footer(txt) == "Answer body [1]."
    plain = "No footer here.\nSources are great."
    assert strip_sources_footer(plain) == plain


def test_answer_citations_are_one_based_and_skip_urlless():
    res = [
        {"url": "https://a.example", "title": "A", "published_date": "2025-01-01", "snippet": "s"},
        {"title": "no url"},
        {"url": "https://b.example", "title": "B"},
    ]
    cites = _answer_citations(res)
    assert [c["id"] for c in cites] == ["1", "3"]
    assert cites[0]["publishedDate"] == "2025-01-01"

# --------------------------------------------------------------------------- orchestrator: scoped relaxation + low-confidence rescue
async def test_zero_hit_relaxation_keeps_domain_scope(monkeypatch):
    from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest

    seen: list[ParsedQuery] = []

    async def fake_gather(self, providers, pq, limit, pageno=1):
        seen.append(pq)
        if len(seen) == 1:
            return {"searxng": []}
        return {"searxng": [_hit("https://docs.vllm.ai/en/latest/", "vLLM PagedAttention docs", "vLLM PagedAttention design")]}

    async def no_enrich(self, hits, timeout=None):
        return None

    monkeypatch.setattr(Orchestrator, "_gather", fake_gather)
    monkeypatch.setattr(Orchestrator, "_enrich", no_enrich)
    req = SearchRequest(
        query="vLLM PagedAttention scheduler memory fragmentation internals",
        num_results=5,
        mode="auto",
        skip_qu_llm=True,
        include_domains=["docs.vllm.ai"],
    )
    resp = await Orchestrator().search(req)
    assert len(seen) == 2, "relaxation must run even when domains are set"
    assert seen[1].include_domains == seen[0].include_domains == ["docs.vllm.ai"]
    assert [r["url"] for r in resp.results] == ["https://docs.vllm.ai/en/latest/"]


async def test_search_flags_a_weak_hit_and_drops_the_irrelevant_hit(monkeypatch):
    from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest

    async def fake_gather(self, providers, pq, limit, pageno=1):
        return {
            "searxng": [
                _hit("https://blog.acme-ai.dev/a", "Speculative decoding overview", "How speculative decoding speeds up inference", rank=0),
                _hit("https://food.acme-ai.dev/b", "Cooking pasta", "Boil water", rank=1),
            ]
        }

    async def no_enrich(self, hits, timeout=None):
        return None

    monkeypatch.setattr(Orchestrator, "_gather", fake_gather)
    monkeypatch.setattr(Orchestrator, "_enrich", no_enrich)
    req = SearchRequest(query="speculative decoding eagle3 acceptance latency", num_results=5, mode="auto", skip_qu_llm=True)
    resp = await Orchestrator().search(req)
    urls = [r["url"] for r in resp.results]
    assert "https://food.acme-ai.dev/b" not in urls
    assert urls == ["https://blog.acme-ai.dev/a"]
    assert resp.results[0]["extra"].get("low_confidence") is True

# --------------------------------------------------------------------------- Google News redirect resolution
def _legacy_token(url: str) -> str:
    data = url.encode()
    size = len(data)
    prefix = bytearray()
    while size > 127:
        prefix.append((size & 127) | 128)
        size >>= 7
    prefix.append(size)
    payload = b"\x08\x13\x22" + prefix + data + b"\xd2\x01\x00"
    return base64.urlsafe_b64encode(payload).decode().rstrip("=")


def test_legacy_feed_urls_include_full_multibyte_lengths():
    from wideseek.providers.news_redirect import decode_token_offline, wrapper_token

    target = "https://publisher.test/" + "article" * 23
    wrapper = f"https://news.google.com/rss/articles/{_legacy_token(target)}?oc=5"
    assert decode_token_offline(wrapper_token(wrapper), "publisher.test") == target
    assert decode_token_offline(_legacy_token("https://publisher.test/"), "publisher.test") is None
    assert decode_token_offline(_legacy_token("https://other.test/x"), "publisher.test") is None
    assert wrapper_token(target) is None
    assert decode_token_offline("AU_yqLOpaqueNewFormatTokenWithoutUrl") is None


async def test_opaque_feed_publisher_metadata_and_deadline(monkeypatch, isolated_settings):
    import wideseek.providers.news_redirect as nr
    from wideseek.extraction.fetcher import FetchedPage

    a, b = ["https://news.google.com/rss/articles/" + token for token in ("opaqueA", "opaqueB")]
    url = "https://journal.test/story"
    cancelled = asyncio.Event()

    async def article(wrapper, **kwargs):
        if wrapper == b:
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return FetchedPage(url=wrapper, final_url=wrapper, status=200, content_type="text/html",
                           body=f'<link rel="canonical" href="{url}">'.encode())

    monkeypatch.setattr(nr, "fetch_one", article)
    items = [{"url": u, "publisher_domain": "journal.test"} for u in (a, b)]
    await nr.resolve_items(items, budget=0.2)
    assert items[0]["url"] == url and items[0]["redirect_from"] == a
    assert items[1]["url"] == b and cancelled.is_set()
    isolated_settings.news_resolve_redirects = False
    disabled = [{"url": a, "publisher_domain": "journal.test"}]
    await nr.resolve_items(disabled, budget=1)
    assert disabled == [{"url": a, "publisher_domain": "journal.test"}]


def test_feed_corroboration_requires_unique_publisher_article_and_preserves_sources():
    def rank(*urls):
        feed = _hit("https://news.google.com/rss/articles/opaque", "New star catalog - Chronicle")
        feed.extra["unresolved_publisher"] = "chronicle.test"
        feed.author = "Chronicle"
        pool = {"rss": [feed], "web": [_hit(u, "New star catalog") for u in urls]}
        pq = ParsedQuery(original="new star catalog", search_query="new star catalog")
        return fuse_with_stats(pool, pq, 10, strict_filter=False, dedup_canonical=False)[0]

    unique = rank("https://chronicle.test/story", "https://elsewhere.test/story")
    assert unique[0].url == "https://chronicle.test/story" and set(unique[0].sources) == {"rss", "web"}
    ambiguous = rank("https://chronicle.test/one", "https://chronicle.test/two")
    assert any("rss/articles/opaque" in h.url for h in ambiguous)


@pytest.mark.parametrize("query,title,penalized", [
    ("FY26 earnings", "FY2026 results", False),
    ("2026 财年报告", "2026 年发布的 FY27 指引", True),
    ("FY99 earnings", "1999 fiscal year", False),
    ("2026 elections", "Annual overview", False),
])
def test_year_consistency_uses_period_in_title_over_tracking_fields(query, title, penalized):
    from wideseek.retrieval.fusion import _matches_year, _named_years

    hit = _hit("https://journal.test/report?utm_campaign=2026", title)
    assert _matches_year(hit, _named_years(query)) != penalized


def test_other_year_pages_are_demoted_but_evergreen_and_matching_pages_are_not():
    pq = ParsedQuery(original="某公司 2026 财年 营收", search_query="某公司 2026 财年 营收")
    lists = {
        "searxng": [
            _hit("https://news.acme-ai.dev/fy2027-guidance", "某公司 2027 财年 营收指引", "营收 财年 指引", rank=0),
            _hit("https://news.acme-ai.dev/fy2026-results", "某公司 2026 财年 营收公告", "营收 财年 公告 完整版", rank=1),
            _hit("https://news.acme-ai.dev/about-revenue", "某公司 营收 财年 说明", "营收 财年 说明页", rank=2),
        ]
    }
    cands, _ = fuse_with_stats(lists, pq, limit=5, strict_filter=False, dedup_canonical=False)
    order = [c.url.rsplit("/", 1)[-1] for c in cands]
    assert order.index("fy2026-results") < order.index("fy2027-guidance")
    assert order.index("about-revenue") < order.index("fy2027-guidance")


def test_year_penalty_skipped_when_explicit_date_range_present():
    import datetime as dt

    pq = ParsedQuery(
        original="revenue 2023-2025", search_query="revenue 2023-2025",
        start_date=dt.date(2023, 1, 1), end_date=dt.date(2025, 12, 31),
    )
    lists = {"searxng": [_hit("https://news.acme-ai.dev/r24", "Revenue 2024 annual report", "revenue annual report 2024", rank=0)]}
    cands, _ = fuse_with_stats(lists, pq, limit=5, strict_filter=False, dedup_canonical=False)
    assert cands
    cands_unrestricted, _ = fuse_with_stats(
        {"searxng": [_hit("https://news.acme-ai.dev/r24", "Revenue 2024 annual report", "revenue annual report 2024")]},
        ParsedQuery(original="revenue", search_query="revenue"), 5, strict_filter=False,
    )
    assert cands[0].fused_score == cands_unrestricted[0].fused_score
