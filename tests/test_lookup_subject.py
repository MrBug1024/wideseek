"""Regressions at the provider, retrieval and citation boundaries for literal lookups."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock
from urllib.parse import quote

import httpx
import pytest

from wideseek.agent.chat import SearchAgent, _EvidencePool
from wideseek.extraction.fetcher import FetchedPage
from wideseek.models import SearchHit
from wideseek.providers.registry import Registry
from wideseek.providers.searxng import SearxngProvider
from wideseek.retrieval.intent_guard import build_intent, guard_query, query_faithfulness
from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest, SearchResponse
from wideseek.retrieval.quality import filter_irrelevant_hits
from wideseek.retrieval.query_understanding import QueryUnderstanding
from wideseek.retrieval.subject import lookup_subject


@pytest.mark.parametrize("handle", ["K19385062", "@quill.7_lane", "@nivo-22", "@123456"])
def test_literal_identity_cannot_be_weakened_by_rewrite_or_alias(handle):
    question = f"{handle}在 Arbor 上发表的作品"
    intent = build_intent(question).with_verified_aliases(["Arbor"])
    assert intent.subject and intent.primary == handle
    for wrong in ("Arbor", handle + "X", handle + ".alt", "site:" + handle.lstrip("@")):
        assert not query_faithfulness(wrong, intent).ok
        run, verdict = guard_query(wrong, intent)
        assert run and query_faithfulness(run, intent).ok and not verdict.ok
    assert query_faithfulness(f"作品{handle}的新记录", intent).ok
    followup = build_intent("那他的照片呢", fallback_text=question)
    assert followup.subject == intent.subject


@pytest.mark.parametrize("value", ["Q9138571", "@echo.z8_lane"])
def test_identity_requires_a_source_field_or_whole_profile_path(value):
    name = value.lstrip("@")
    pq = QueryUnderstanding().heuristic(f"{value}最近在 Nexa 发布的作品")
    good = [SearchHit("https://hub.example/item/8", author=name, title="观察日记"),
            SearchHit(f"https://docs.example/users/%40{name}", title="作品列表"),
            SearchHit("https://mirror.example/p", snippet=f"作者是{value}。")]
    bad = [SearchHit(f"https://hub.example/p/{name}x", title=name + "_old"),
           SearchHit(f"https://hub.example/?q={name}#{name}", title="Nexa 作品"),
           SearchHit("https://hub.example/page", snippet=f"https://hub.example/?q={name}"),
           SearchHit("https://hub.example/7", author=name[:-1] + "9", title="Nexa 教程")]
    kept, dropped = filter_irrelevant_hits(bad + good, pq, rescue_limit=10)
    assert {h.url for h in kept} == {h.url for h in good} and dropped == len(bad)
    assert pq.category == "general"


@pytest.mark.parametrize("person,site", [("林晓岚", "Nivo"), ("陈思远", "Vexa")])
def test_publication_clues_are_optional_but_subject_survives(person, site):
    question = f"{person}是一名工程师，曾在云桥工作，可能在{site}发表过文章，我想找到她的公开资料"
    pq = QueryUnderstanding().heuristic(question)
    intent = build_intent(question)
    assert pq.category == "people" and intent.primary == person
    assert guard_query(site, intent)[0] == f"{person} {site.lower()}"
    assert Orchestrator._shorter_query(pq) == person
    hits = [SearchHit("https://notes.example/p", title="一则实验记录", author=person),
            SearchHit("https://dir.example/" + quote(person), title="个人资料"),
            SearchHit("https://lab.example/staff", title=person, snippet="云桥 工程师"),
            SearchHit("https://portal.example/help", title=f"{site}工程师指南", snippet="云桥"),
            SearchHit("https://portal.example/other", title="其他工程师的资料", author="云桥")]
    assert filter_irrelevant_hits(hits, pq, rescue_limit=10)[0] == hits[:3]


def test_single_subject_defers_to_multi_entity_and_non_handle_queries():
    for query in ("K987654 和 Z123456", "林晓岚与陈思远", "白巧 贵阳优创办公商业管理有限公司",
                  "标准 RFC 9110", "2026-12-02", "联系 alice@example.org", "SGLang 与 vLLM"):
        assert lookup_subject(query) is None


async def test_enabled_index_name_is_context_until_scoped(monkeypatch, isolated_settings):
    import wideseek.providers.registry as reg
    from wideseek.providers.base import SearchProvider

    class Index(SearchProvider):
        name = "birch"

        async def search(self, pq, limit):
            calls.append((self.name, pq.search_query, pq.include_domains, pq.exclude_domains))
            await asyncio.wait_for(other_started.wait(), timeout=1)
            return []

    class Web(Index):
        name = "other"

        async def search(self, pq, limit):
            other_started.set()
            return await super().search(pq, limit)

    calls = []
    other_started = asyncio.Event()
    isolated_settings.providers["birch"] = True
    pq = QueryUnderstanding().heuristic("林晓岚是一名工程师，可能在 Birch 写过文章，想找她的资料")
    pq.exclude_domains = ["ignored.example"]
    monkeypatch.setattr(Registry.get(), "_providers", {"birch": Index()})
    monkeypatch.setattr(reg, "_DOMAIN_PROVIDER_MAP", [("one.example", "birch")])
    assert "birch" not in {p.name for p in Registry.get().for_query(pq)}
    pq.include_domains = ["one.example"]
    assert "birch" in {p.name for p in Registry.get().for_query(pq)}
    await Orchestrator()._gather([Index(), Web()], pq, 8)
    assert sorted(calls) == [(name, pq.search_query, ["one.example"], ["ignored.example"]) for name in ("birch", "other")]


async def test_miss_reads_only_independent_consensus_within_scope(monkeypatch, isolated_settings):
    import wideseek.retrieval.orchestrator as mod

    identifier = "P7851396"
    pq = QueryUnderstanding().heuristic(f"{identifier} 的文章")
    pq.include_domains = ["pages.example"]
    isolated_settings.rescue_max_hits = 1
    orch = Orchestrator()
    urls = [f"https://{host}.example/{n}" for n, host in enumerate(["other", "pages", "pages", "pages"])]
    rows = [SearchHit(url=url, title="观察记录", rank=i) for i, url in enumerate(urls)]
    pools = [{"searxng:first": rows, "searxng:first@en": rows, "neural": rows}, {"second": rows[:2]}]
    seen = []

    async def fetch(url, **kwargs):
        seen.append((url, kwargs))
        content = ("<html><title>观察记录</title><body><article>" + "这是公开的研究笔记。" * 60
                   + f"署名 {identifier}。" + "</article></body></html>").encode()
        return FetchedPage(url=url, final_url=url, status=200, body=content, content_type="text/html")

    monkeypatch.setattr(mod, "fetch_one", fetch)
    subject = lookup_subject(pq.original)
    verified = await orch._verify_lookup_leads(pools, pq, subject)
    assert [u for u, _ in seen] == [urls[1]] and seen[0][1].get("respect_robots") is not False
    assert [h.url for h in verified] == [urls[1]]
    item = orch._to_dict(verified[0], SearchRequest(pq.original), pq)
    assert identifier in item['snippet'] and _EvidencePool(subject).upsert(item) == 1
    assert not await orch._verify_lookup_leads(pools[:1], pq, subject)
    assert not await orch._verify_lookup_leads(pools, pq, lookup_subject("R1928675"))


async def test_provider_skips_lossy_translation_and_keeps_authored_result(monkeypatch, respx_mock):
    pq = QueryUnderstanding().heuristic("林晓岚，曾在Nivo发表过文章")
    requests = []

    def respond(request):
        requests.append(request.url.params['q'])
        hits = [{"engine": "catalog", "url": f"https://catalog.example/{i}", "title": "资料汇总"} for i in range(10)]
        hits.append({"engine": "catalog", "url": "https://journal.example/p", "author": "林晓岚", "title": "实验随笔"})
        return httpx.Response(200, json={"results": hits})

    respx_mock.get("http://sx.test/search").mock(side_effect=respond)
    rows = await SearxngProvider("http://sx.test", ["general"], 1).search(pq, 15)
    kept, _ = filter_irrelevant_hits(rows, pq)
    assert pq.original in requests and 1 <= len(requests) <= 2
    assert all("林晓岚" in q for q in requests)
    assert {h.url for h in kept} == {"https://journal.example/p"}
    assert all(h.author == "林晓岚" for h in kept)


async def test_agent_guards_original_subject_across_tools_and_stable_ids(monkeypatch):
    from wideseek.config import reset_settings
    from wideseek.llm.client import LLMClient

    monkeypatch.setenv("WIDESEEK_API_KEY", "offline-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://model.example")
    reset_settings()
    name = "林晓岚"
    page = {"title": "平台使用手册", "url": "https://platform.example/help", "score": 0.99}
    work = {"title": "观察笔记", "url": "https://journal.example/p", "author": name, "snippet": "工程师随笔", "score": 0.9,
            "published_date": "2025-01-17"}
    transcript = []

    async def chat(self, msgs, tools, **kw):
        if not transcript:
            transcript.append(True)
            return {"content": "", "tool_calls": [
                {"name": "web_search", "id": "s", "arguments": '{"query":"Mero"}'},
                {"name": "read_webpage", "id": "r", "arguments": json.dumps({"url": page['url']})},
            ]}
        transcript.extend(json.loads(m['content']) for m in msgs if m['role'] == 'tool')
        return {"content": "有一篇同名署名的观察笔记，任职信息需要另行核实 [1]。", "tool_calls": []}

    search = AsyncMock(return_value=SearchResponse("Mero", [page, work]))
    drill = AsyncMock(return_value={"page": page, "subpages": [work, page]})
    monkeypatch.setattr(LLMClient, "chat_with_tools", chat)
    monkeypatch.setattr(Orchestrator, "search", search)
    monkeypatch.setattr(Orchestrator, "drilldown", drill)
    events = [ev async for ev in SearchAgent().stream_turn([{"role": "user", "content": f"{name}是一名工程师，可能在Mero写过文章"}])]
    assert name in search.await_args.args[0].query
    sources = [ev for ev in events if ev['type'] == 'sources'][-1]['results']
    assert [r['url'] for r in sources] == [work['url']] and events[-1]['sources_count'] == 1
    obs = transcript[1]['results'][0]
    assert obs['source_id'] == '[1]' and obs['author'] == name and obs['published_date'] == work['published_date']
    assert transcript[2]['subpages'][0]['source_id'] == '[1]' and 'source_id' not in transcript[2]
    assert "[0]" not in str(transcript) and page['title'] not in str(transcript)


@pytest.mark.parametrize("kind,date_field", [("BlogPosting", "datePublished"), ("VideoObject", "uploadDate")])
def test_work_credits_and_dates_belong_to_the_primary_work(kind, date_field):
    from wideseek.extraction.extractor import extract_html

    url = "https://press.example/works/41"
    who = "Y8794361"
    primary = {"@type": kind, "url": url, "name": "星图记录", "author": {"name": "笔名", "identifier": who},
               date_field: "2025-01-17", "dateModified": "2026-05-10"}
    other = {**primary, "url": "https://press.example/works/42", "author": {"name": "另一个作者"}}

    def page(graph):
        raw = f'<html><head><script type="application/ld+json">{json.dumps(graph)}</script></head><body></body></html>'
        return extract_html(FetchedPage(url, status=200, content_type="text/html", body=raw.encode()))

    ex = page({"@graph": [other, primary]})
    work = ex.extra['work']
    assert ex.ok and work[date_field] == "2025-01-17" and work['title'] == primary['name']
    assert work['authors'] == [{"name": "笔名", "identifier": who}]
    assert "datePublished" not in page({**primary, date_field: None}).extra['work']
    assert "work" not in page(other).extra
    item = {"url": url, "extra": {"work": work}}
    assert _EvidencePool(lookup_subject(who)).upsert(item) == 1
    assert _EvidencePool(lookup_subject("R7819535")).upsert(item) == 0


async def test_empty_account_lookup_never_emits_an_unverified_work_or_citation(monkeypatch):
    from wideseek.config import reset_settings
    from wideseek.llm.client import LLMClient

    monkeypatch.setenv("WIDESEEK_API_KEY", "offline-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://model.example")
    reset_settings()
    handle = "V67293018"
    chat = AsyncMock(side_effect=[
        {"content": "", "tool_calls": [{"id": "a", "name": "web_search", "arguments": json.dumps({"query": handle})}]},
        {"content": "作品 X 是最新的 [1]", "tool_calls": []},
    ])
    search = AsyncMock(return_value=SearchResponse(handle, []))
    monkeypatch.setattr(LLMClient, "chat_with_tools", chat)
    monkeypatch.setattr(Orchestrator, "search", search)
    from wideseek.api.app import create_app

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url="http://test") as client:
        response = await client.post("/v1/agent/chat", json={
            "messages": [{"role": "user", "content": f"{handle}最近发布的作品"}], "stream": False,
        })
    response.raise_for_status()
    result = response.json()
    assert result['results'] == [] and "[1]" not in result['answer'] and handle in result['answer']
    assert search.await_count == 1


@pytest.mark.parametrize("mode,crawl,expected_probes", [("fast", "fallback", 0), ("auto", "never", 0), ("auto", "fallback", 1)])
async def test_fallback_probe_only_on_a_crawlable_miss(monkeypatch, isolated_settings, mode, crawl, expected_probes):
    isolated_settings.index_on_search = False
    orch = Orchestrator()
    handle = "F81746293"
    monkeypatch.setattr(orch, "_gather", AsyncMock(return_value={}))
    monkeypatch.setattr(orch, "_mark_indexed", AsyncMock())
    probe = AsyncMock(return_value=[])
    monkeypatch.setattr(orch, "_verify_lookup_leads", probe)
    await orch._search(SearchRequest(f"{handle} 最近的作品", mode=mode, livecrawl=crawl, debug=True, use_llm=False))
    assert probe.await_count == expected_probes
    assert orch._gather.await_count <= (1 if mode == 'fast' else 2)


def test_plain_handle_marker_and_short_tokens_stay_meaningful():
    intent = build_intent("查看 @m 的作品")
    assert guard_query("m", intent)[0] == "@m"
    subject = lookup_subject("@m")
    assert subject and not subject.evidence_fields(url="https://notes.example/1", snippet="m")
    assert subject.evidence_fields(url="https://notes.example/1", author="m") == ("author",)
    pq = QueryUnderstanding().heuristic("@m")
    assert filter_irrelevant_hits([SearchHit("https://notes.example/1", title="everyone")], pq) == ([], 1)


async def test_namesake_only_first_pass_uses_relation_once_and_keeps_independent_byline(monkeypatch, isolated_settings):
    query = "陈思远是一名设计师，曾在云桥工作，也可能在Vexa写过文章"
    subject = lookup_subject(query)
    assert subject and subject.clues == ("云桥", "设计师")
    orch = Orchestrator()
    calls = []

    async def gather(providers, pq, limit, page):
        calls.append(pq.search_query)
        if len(calls) == 1:
            return {"catalog": [SearchHit("https://notes.example/1", title="札记", author="陈思远")]}
        return {"journal": [SearchHit("https://local.example/p", title="陈思远访谈", snippet="云桥 设计师")]}

    isolated_settings.index_on_search = False
    monkeypatch.setattr(orch, "_gather", gather)
    monkeypatch.setattr(orch, "_mark_indexed", AsyncMock())
    resp = await orch._search(SearchRequest(query, livecrawl="never", debug=True, use_llm=False))
    assert calls == [query, "陈思远 云桥"]
    assert [r["url"] for r in resp.results] == ["https://local.example/p", "https://notes.example/1"]
    assert tuple(resp.results[0]["extra"]["matched_clues"]) == subject.clues
    assert not resp.results[1]["extra"]["matched_clues"]


async def test_mention_keeps_unscoped_web_recall_with_full_query(monkeypatch, isolated_settings):
    import wideseek.providers.registry as registry_mod

    isolated_settings.providers["birch"] = True
    monkeypatch.setattr(registry_mod, "_DOMAIN_PROVIDER_MAP", [("press.example", "birch")])
    pq = QueryUnderstanding().heuristic("陈思远，可能在 Birch 写过文章")
    sx = SearxngProvider("http://sx.test", ["general"], 1)
    calls = []

    async def lookup(pq, limit, q, **kw):
        calls.append(q)
        return [SearchHit("https://notes.example/a", author="陈思远")], True

    monkeypatch.setattr(sx, "_search", lookup)
    hits = await sx.search(pq, 10)
    assert calls[0] == pq.original and len(calls) <= 2
    assert all("site:" not in q and "陈思远" in q for q in calls)
    assert {h.url for h in hits} == {"https://notes.example/a"}
