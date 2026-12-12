"""Regressions for source-scoped recall, grounded article links and category inference."""
from __future__ import annotations

import asyncio
from datetime import date
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from wideseek.api.app import app
from wideseek.models import ParsedQuery, SearchHit, guess_category
from wideseek.providers.neural import NeuralProvider
from wideseek.providers.registry import Registry
from wideseek.providers.wechat import WechatArticlesProvider
from wideseek.retrieval.fusion import apply_filters
from wideseek.retrieval.query_understanding import QueryUnderstanding
from wideseek.taxonomy import CATALOG, CATEGORIES, CATEGORY_ALIASES, CATEGORY_META, normalize_category

HOST = WechatArticlesProvider.publisher
ENGINE = WechatArticlesProvider.engine
ENDPOINT = "http://sx.test/search"


def test_catalog_views_and_explicit_alias_boundary(monkeypatch):
    assert len(set(CATEGORIES)) == len(CATALOG)
    assert CATEGORIES == [row["id"] for row in CATEGORY_META]
    spellings = [s for entry in CATALOG for s in (entry.id, *entry.aliases)]
    assert len(set(spellings)) == len(spellings)
    assert all(normalize_category(alias) == entry.id for entry in CATALOG for alias in entry.aliases)
    monkeypatch.setitem(CATEGORY_ALIASES, "quillbook", "jobs")
    assert normalize_category(" QUILLBOOK ") == "jobs"
    assert QueryUnderstanding().heuristic("quillbook").category != "jobs"
    assert guess_category("https://example.org/quillbook/index.html") != "jobs"


def test_document_evidence_precedes_weak_location(monkeypatch):
    monkeypatch.setattr("wideseek.lexicon.infer_topic", lambda text: "dataset" if "field observations" in text else None)
    assert guess_category("https://news.institute.edu/finance/42", "field observations") == "dataset"


async def test_inferred_category_keeps_cross_category_local_hits_and_scope():
    url = "https://journal.example/field-records"

    class Store:
        async def search_pages(self, query, limit, **filters):
            assert filters["include_domains"] == ["journal.example"]
            if filters.get("category"):
                return []
            return [({"norm_url": url, "url": url, "category": "blog", "title": query}, 0.9)]

    pq = ParsedQuery("field records", "field records", category="dataset", include_domains=["journal.example"])
    provider = NeuralProvider(Store())
    inferred = await provider.search(pq, 3)
    outside = SearchHit(url="https://other.example/dataset", category="dataset")
    assert [h.url for h in apply_filters([*inferred, outside], pq)] == [url]
    pq.explicit_category = True
    assert await provider.search(pq, 3) == apply_filters(inferred, pq) == []
    assert QueryUnderstanding().heuristic("field records filetype:pdf").explicit_category


def _qp(**kw):
    return ParsedQuery(original="river delta survey", search_query="river delta survey", **kw)


def test_publisher_scope_routing(isolated_settings):
    def names(pq):
        return {p.name for p in Registry.get().for_query(pq)}

    name = WechatArticlesProvider.name
    assert name not in names(_qp())
    assert name not in names(_qp(category="blog", explicit_category=True))
    assert name not in names(_qp(include_domains=["other.example"]))
    assert name not in names(_qp(include_domains=[HOST], exclude_domains=["qq.com"]))
    assert {name, "searxng", "neural"} <= names(_qp(include_domains=[HOST]))
    isolated_settings.providers[name] = False
    assert name not in names(_qp(include_domains=[HOST]))


def _row(url, title="River delta survey", **fields):
    return {"engine": ENGINE, "title": title, "url": url, "content": "River delta survey field observations.", **fields}


async def test_article_wire_formats_and_no_redirect_crawl(respx_mock):
    direct = f"https://{HOST}/s/Ab_C-d"
    signed = f"https://{HOST}/s?__biz=abcdef&mid=417&idx=1&sn=def"
    first = "https://weixin.sogou.com/link?url=first"
    second = "https://weixin.sogou.com/link?url=second"
    blocked = "https://weixin.sogou.com/link?url=blocked"
    third = "https://weixin.sogou.com/link?url=third"
    third_url = f"https://{HOST}/s/JKLM"
    route = respx_mock.get(ENDPOINT).respond(json={"results": [
        _row(direct, author="Field station", publishedDate="2026-11-01T03:04:00", thumbnail="https://images.example/1.jpg"),
        _row(first), _row(second), _row(blocked), _row(third), _row(signed),
        _row(f"https://{HOST}/mp/verify"), _row(f"https://{HOST}.other.example/s/foo"), _row("http://127.0.0.1/"),
        _row(f"https://{HOST}/s/extra", engine="other index"),
    ]})
    respx_mock.get(first).respond(302, headers={"location": signed})
    respx_mock.get(second).respond(302, headers={"location": "http://127.0.0.1/private"})
    respx_mock.get(blocked).respond(200, html='<html><form action="/verify"></form></html>')
    respx_mock.get(third).respond(200, html=f'<html><head><link rel="canonical" href="{third_url}"></head></html>')
    p = WechatArticlesProvider("http://sx.test", 2.0)
    hits = await p.search_page(_qp(include_domains=[HOST]), 10, 2)
    assert [h.url for h in hits] == [direct, signed, third_url]
    assert hits[0].author == "Field station" and hits[0].published_date == date(2026, 11, 1)
    assert hits[0].extra["thumbnail"].endswith("/1.jpg") and hits[1].extra["redirect_from"] == first
    assert hits[1].author is hits[1].published_date is None
    assert dict(route.calls.last.request.url.params) == {"q": "river delta survey", "engines": ENGINE, "format": "json", "pageno": "2"}
    assert {call.request.url.host for call in respx_mock.calls} == {"sx.test", "weixin.sogou.com"}


async def test_publisher_resolver_preserves_ready_hits_on_timeout(respx_mock, monkeypatch, isolated_settings):
    direct = f"https://{HOST}/s/Delta"
    wrapper = "https://weixin.sogou.com/link?url=slow"
    respx_mock.get(ENDPOINT).respond(json={"results": [_row(wrapper), _row(direct)]})
    cancelled = asyncio.Event()

    async def slow(*args, **kw):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    isolated_settings.enrich_time_budget = 0.05
    monkeypatch.setattr("wideseek.providers.wechat.fetch_one", slow)
    hits = await WechatArticlesProvider("http://sx.test", 1).search(_qp(include_domains=[HOST]), 5)
    assert [h.url for h in hits] == [direct] and cancelled.is_set()


@pytest.mark.parametrize("has_fallback", [False, True])
async def test_search_api_publisher_failure_isolated(respx_mock, isolated_settings, has_fallback):
    isolated_settings.searxng_url = "http://sx.test"
    isolated_settings.providers = {"searxng": True, "sogou_wechat": True}
    isolated_settings.index_on_search = False
    target = f"https://{HOST}/s/Survey"
    calls = []

    def engine(req):
        calls.append(req.url.params.get("engines"))
        if calls[-1] == ENGINE:
            return httpx.Response(200, json={"unresponsive_engines": [[ENGINE, "parsing error"]], "results": []})
        web = [_row(target, engine="index")] if has_fallback else []
        return httpx.Response(200, json={"results": web + [_row("https://other.example/post", engine="index")]})

    respx_mock.get(ENDPOINT).mock(side_effect=engine)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        body = {"query": "river delta survey", "mode": "fast", "livecrawl": "never", "use_llm": False, "debug": True}
        open_search = await client.post("/v1/search", json=body)
        assert open_search.status_code == 200 and calls == [None]
        assert open_search.json()["manualSearchLinks"] == []
        calls.clear()
        body["query"] += f" site:{HOST}"
        res = await client.post("/v1/search", json=body)
    assert res.status_code == 200 and calls.count(ENGINE) == calls.count(None) == 1
    payload = res.json()
    assert [r["url"] for r in payload["results"]] == ([target] if has_fallback else [])
    if has_fallback:
        assert payload["manualSearchLinks"] == []
    else:
        (link,) = payload["manualSearchLinks"]
        parts = urlsplit(link["url"])
        assert parts.hostname == "www.sogou.com" and parse_qs(parts.query)["query"] == ["river delta survey"]


async def test_chinese_publisher_query_through_api_uses_source_operator_and_topic_separately(respx_mock, isolated_settings):
    isolated_settings.searxng_url = "http://sx.test"
    isolated_settings.providers = {"searxng": True, "sogou_wechat": True}
    isolated_settings.index_on_search = False
    query = "河流观测"
    target = f"https://{HOST}/s/MonthlySurvey"
    seen = {}

    def engine(req):
        params = req.url.params
        name = params.get("engines")
        seen[name] = params["q"]
        rows = [_row(target, title=query, content=query)] if name == ENGINE else []
        return httpx.Response(200, json={"results": rows})

    respx_mock.get(ENDPOINT).mock(side_effect=engine)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/v1/search", json={"query": query, "includeDomains": [HOST], "type": "fast",
                                                    "use_llm": False, "livecrawl": "never", "debug": True})
    assert resp.status_code == 200, resp.text
    assert seen == {ENGINE: query, None: f"{query} site:{HOST}"}
    assert [row["url"] for row in resp.json()["results"]] == [target]
    assert resp.json()["manualSearchLinks"] == []
