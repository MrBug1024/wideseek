"""Contracts shared by the search API and the built-in web_search tool."""
from __future__ import annotations

import asyncio
import datetime as dt
import json
from dataclasses import replace
from unittest.mock import AsyncMock

import httpx
import pytest

from wideseek.agent.chat import SearchAgent, _EvidencePool
from wideseek.api.app import create_app
from wideseek.auth import ApiKeyManager
from wideseek.db import ConsoleDB
from wideseek.models import ParsedQuery, SearchHit
from wideseek.providers.deep_sources import CrossRefProvider
from wideseek.providers.searxng import SearxngProvider
from wideseek.retrieval.fusion import apply_filters, fuse_with_stats
from wideseek.retrieval.orchestrator import Orchestrator
from wideseek.retrieval.quality import filter_irrelevant_hits
from wideseek.retrieval.query_understanding import QueryUnderstanding


async def test_literal_lane_survives_model_scope_and_slow_rewrite(monkeypatch):
    from wideseek.llm.client import LLMClient

    question = "In the gallery catalogue which edition of brownleaf 4.19 lists the Neris vases?"
    pq = QueryUnderstanding().heuristic(question)
    reply = {"search_query": "brownleaf 4.19 site:guessed.example", "domains": ["guessed.example"],
             "start_date": "2025-01-01", "end_date": "2025-06-30"}
    monkeypatch.setattr(LLMClient, "chat_json", AsyncMock(return_value=reply))
    await QueryUnderstanding()._llm_enhance(pq)
    assert pq.used_llm and pq.literal_web_query == question
    assert not pq.include_domains and pq.start_date is pq.end_date is None
    assert "site:" not in pq.search_query

    sx = SearxngProvider("http://sx.test", ["general"], .1)
    slow_started, cancelled = asyncio.Event(), asyncio.Event()
    seen = []

    async def lookup(pq, limit, q, *, variant, lang, pageno):
        seen.append((q, pageno))
        if variant:
            slow_started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        await slow_started.wait()
        return [SearchHit("https://independent.example/catalogue", title="Neris vases")], True

    monkeypatch.setattr(sx, "_search", lookup)
    hits = await sx.search_page(pq, 8, 2)
    assert seen == [(question, 2), (pq.search_query, 2)]
    assert cancelled.is_set() and [h.title for h in hits] == ["Neris vases"] and sx._fail_streak == 0


async def test_operator_and_requested_dates_survive_followup(respx_mock):
    original = '"clay mark" site:press.example -site:ads.press.example filetype:pdf inurl:plate'
    pq = QueryUnderstanding().heuristic(original)
    assert pq.include_domains == ["press.example"] and pq.exclude_domains == ["ads.press.example"]
    seen = []

    def record(request):
        seen.append(request.url.params)
        return httpx.Response(200, json={"results": []})

    respx_mock.get("http://sx.test/search").mock(side_effect=record)
    sx = SearxngProvider("http://sx.test", ["general"], 1)
    pq.start_date = dt.date.today() - dt.timedelta(days=3)
    for parsed in (pq, replace(pq, search_query="plate", literal_web_query=None)):
        await sx.search(parsed, 10)
    assert len(seen) == 2
    for params in seen:
        assert params['time_range'] == 'week'
        for part in ('"clay mark"', 'site:press.example', '-site:ads.press.example', 'filetype:pdf', 'inurl:plate'):
            assert params['q'].count(part) == 1


async def test_inferred_freshness_is_only_a_secondary_hint(respx_mock):
    pq = ParsedQuery("river levels", "river levels", category="news", verticals=["news"])
    seen = []

    def search(request):
        seen.append((request.url.params.get('time_range'), request.url.params['categories']))
        return httpx.Response(200, json={"results": []})

    respx_mock.get("http://sx.test/search").mock(side_effect=search)
    await SearxngProvider("http://sx.test", ["general"], 1).search(pq, 10)
    assert seen == [(None, "general"), ("month", "general,news")]
    old = SearchHit("https://journal.example/report", published_date=dt.date(2000, 1, 1))
    assert apply_filters([old], pq) == [old]


def test_rewrites_retries_and_transports_cannot_multiply_a_vote():
    pq = ParsedQuery("catalogue", "catalogue")
    url = "https://one.example/n12"
    page = SearchHit(url, title="catalogue", rank=4)
    best = replace(page, rank=1)
    independent = replace(page, url="https://two.example/p", rank=0)
    base = {"alder": [best], "searxng:birch": [independent], "cedar": [independent]}
    echoes = {**base, "searxng:alder@en": [page, page], "alder@hop1_1@context": [best]}

    def score(pool):
        hits, _ = fuse_with_stats(pool, pq, 10, dedup_canonical=False, strict_filter=False)
        return [(h.url, h.fused_score, len(h.sources)) for h in hits]

    expected = score(base)
    assert score(echoes) == score(dict(reversed(echoes.items()))) == expected
    assert [r[2] for r in expected] == [2, 1]
    assert (page.rank, best.rank, best.sources) == (4, 1, [])


async def test_deep_result_survives_truncated_first_screen_and_merged_engine_projection(respx_mock):
    word = "Alderstone"
    wrong = [{"url": f"https://noise.example/{i}", "title": word, "engine": "birch"} for i in range(9)]
    target = {"url": "https://press.example/plates", "title": word + " tintypes", "engine": "birch",
              "engines": ["cedar", "birch", "cedar"], "positions": [10, 1]}
    respx_mock.get("http://sx.test/search").respond(json={"results": [*wrong, target]})
    rows = await SearxngProvider("http://sx.test", ["general"], 1).search(ParsedQuery("Alderstone tintypes", "Alderstone tintypes"), 12)
    assert [(r.url, r.source) for r in rows] == [(target['url'], "searxng:birch"), (target['url'], "searxng:cedar")]


def test_release_label_matches_exact_version_and_reflected_query_supplies_no_evidence():
    pq = QueryUnderstanding().heuristic("Cinder 4.19.2 pigment")
    rows = [SearchHit("https://press.example/release", title="Cinder release 4.19.2", snippet="pigment"),
            SearchHit("https://old.example/release", title="Cinder release 4.19.21", snippet="pigment"),
            SearchHit("https://dir.example/find?q=Cinder+4.19.2+pigment", title="Index")]
    kept, _ = filter_irrelevant_hits(rows, pq, rescue_limit=10)
    assert kept == rows[:1]


@pytest.mark.parametrize(('landing', 'scope', 'expected'), [
    ('https://journal.example/work/24', [], 'https://journal.example/work/24'),
    ('https://journal.example/work/24', ['doi.org'], 'https://doi.org/10.1234/fern'),
    ('http://127.0.0.1/private', [], 'https://doi.org/10.1234/fern'),
])
async def test_registered_public_landing_page_uses_wire_metadata(respx_mock, landing, scope, expected):
    item = {'DOI': '10.1234/fern', 'title': ['Fern catalogue'], 'resource': {'primary': {'URL': landing}}}
    route = respx_mock.get('https://api.crossref.org/works').respond(json={'message': {'items': [item]}})
    rows = await CrossRefProvider().search(ParsedQuery('fern catalogue', 'fern catalogue', include_domains=scope), 3)
    assert 'resource' in route.calls.last.request.url.params['select'].split(',')
    assert [h.url for h in rows] == [expected]


async def test_account_key_and_builtin_web_tool_find_the_same_tail_identifier(respx_mock, isolated_settings):
    question = 'I saw a link to an archive and need the maker of plate K98147265 in the coastal collection?'
    target = 'https://new-journal.example/plate/17'
    isolated_settings.providers = {'searxng': True}
    isolated_settings.searxng_url = 'http://sx.test'
    isolated_settings.auth_required = True
    isolated_settings.index_on_search = False
    db = ConsoleDB.get()
    owner = db.upsert_user_by_sub('test-key-owner')
    key = ApiKeyManager.get().create_key('search', user_id=owner['id'])
    seen = []

    def fetch(request):
        query = request.url.params['q']
        seen.append(query)
        rows = [{'url': 'https://dir.example/17', 'engine': 'cedar', 'title': 'Archive index'}]
        if query == question:
            rows.append({'url': target, 'engine': 'cedar', 'title': 'Coastal plate K98147265',
                         'content': 'An entry in the coastal collection. The maker of plate K98147265 is Vale.'})
        return httpx.Response(200, json={'results': rows})

    respx_mock.get('http://sx.test/search').mock(side_effect=fetch)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app()), base_url='http://test') as client:
        r = await client.post('/v1/search', headers={'x-api-key': key['key']}, json={
            'query': question, 'type': 'fast', 'livecrawl': 'never', 'use_llm': False, 'debug': True,
        })
        r.raise_for_status()
    assert [h['url'] for h in r.json()['results']] == [target] and seen.count(question) == 1
    assert [row['query_text'] for row in db.query_requests(owner_id=owner['id'])['items']] == [question]
    obs, _ = await SearchAgent()._exec_tool(Orchestrator.get(), _EvidencePool(), 'web_search', {'query': question}, mode='fast')
    rows = json.loads(obs)['results']
    assert [h['url'] for h in rows] == [target] and 'Vale' in rows[0]['snippet']


def test_versions_in_url_series_require_a_matching_peer_and_keep_cross_edition_titles():
    from wideseek.retrieval.quality import _prefer_requested_edition

    base = "https://docs.example/reference/cinder-"
    older = SearchHit(base + "2.9/handbook/colour", title="Pigment reference")
    note = replace(older, url=base + "2.9/transition", title="Corrections for 2.19")
    requested = SearchHit(base + "2.19/index.html", title="Pigment reference")
    other = replace(older, url="https://another.example/cinder-2.9/field-notes")
    pages = [older, other, note, requested]
    assert _prefer_requested_edition(pages, "Cinder 2.19 pigments") == [other, note, requested]
    assert _prefer_requested_edition(pages[:-1], "Cinder 2.19 pigments") == pages[:-1]
    assert _prefer_requested_edition(pages, "Cinder 2.19 and 2.9 pigments") == pages
