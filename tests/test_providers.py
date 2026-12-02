"""Provider parsing tests with mocked HTTP (respx)."""
from __future__ import annotations

import pytest

from wideseek.models import ParsedQuery
from wideseek.providers.arxiv import ArxivProvider
from wideseek.providers.hackernews import HackerNewsProvider
from wideseek.providers.scholar import OpenAlexProvider
from wideseek.providers.searxng import SearxngProvider

ARXIV_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <opensearch:totalResults xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">2</opensearch:totalResults>
  <entry><id>http://arxiv.org/abs/1706.03762v7</id><title>Attention Is All You Need</title>
    <summary>The dominant sequence transduction models.</summary><published>2017-06-12T17:57:34Z</published>
    <author><name>Ashish Vaswani</name></author><link title="pdf" href="https://arxiv.org/pdf/1706.03762v7"/>
    <category term="cs.CL"/><arxiv:doi>10.48550/arXiv.1706.03762</arxiv:doi></entry>
  <entry><id>http://arxiv.org/abs/2104.04692v3</id><title>Not All Attention Is All You Need</title>
    <summary>Beyond the success story.</summary><published>2021-04-09T17:28:06Z</published><author><name>Hanwen Zha</name></author></entry>
</feed>"""


@pytest.fixture
def pq():
    return ParsedQuery(original="Attention Is All You Need", search_query="Attention Is All You Need", verticals=["academic"], category="research paper")


async def test_arxiv_provider_parses_atom(respx_mock, pq):
    respx_mock.get("https://export.arxiv.org/api/query").respond(200, text=ARXIV_XML, headers={"content-type": "application/atom+xml"})
    hits = await ArxivProvider().search(pq, 5)
    assert len(hits) == 2
    assert hits[0].url == "http://arxiv.org/abs/1706.03762v7"
    assert hits[0].category == "research paper" and hits[0].extra["pdf_url"].endswith("1706.03762v7")
    assert hits[0].published_date.isoformat() == "2017-06-12"
    assert "Ashish Vaswani" in (hits[0].author or "")


async def test_arxiv_phrase_fallback_to_terms(respx_mock, pq):
    # first call (phrase) -> 0 results, second call (AND terms) -> 1 result
    route = respx_mock.get("https://export.arxiv.org/api/query")
    empty = ARXIV_XML.replace("</feed>", "</feed>").split("<entry>")[0] + "</feed>"
    route.side_effect = [
        __import__("httpx").Response(200, text=empty, headers={"content-type": "application/atom+xml"}),
        __import__("httpx").Response(200, text=ARXIV_XML, headers={"content-type": "application/atom+xml"}),
    ]
    hits = await ArxivProvider().search(ParsedQuery(original="OpenAI GPT-4 Technical Report", search_query="OpenAI GPT-4 Technical Report"), 5)
    assert hits and "1706.03762" in hits[0].url


async def test_searxng_groups_by_engine_and_ranks_within(respx_mock, pq):

    payload = {
        "results": [
            {"url": "https://a.com/1", "title": "A1", "content": "x", "engine": "mdn", "score": 3.0},
            {"url": "https://b.com/1", "title": "B1", "content": "y", "engine": "bing", "score": 1.5},
            {"url": "https://b.com/2", "title": "B2", "content": "z", "engine": "bing", "score": 2.0, "publishedDate": "Mon, 02 Dec 2026 01:00:00 GMT"},
        ],
        "unresponsive_engines": [["baidu", "parsing error"]],
    }
    respx_mock.get("http://sx.test/search").respond(200, json=payload)
    hits = await SearxngProvider("http://sx.test", ["general"], 5, 10).search(ParsedQuery(original="q", search_query="q"), 10)
    bing = [h for h in hits if h.source == "searxng:bing"]
    assert [h.rank for h in bing] == [0, 1]  # ranked by score within bing (b.com/2 first)
    assert bing[0].url == "https://b.com/2" and bing[0].published_date.isoformat() == "2026-12-02"
    assert bing[0].score == 1.0  # normalised within engine


async def test_searxng_english_variant_second_query(respx_mock):
    calls = []

    def handler(request):
        calls.append(request.url.params["q"])

        return __import__("httpx").Response(200, json={"results": []})

    respx_mock.get("http://sx.test/search").mock(side_effect=handler)
    pq = ParsedQuery(original="docker compose 安装", search_query="docker compose 安装", lang="zh")
    await SearxngProvider("http://sx.test", ["general"], 5, 10).search(pq, 10)
    assert calls == ["docker compose 安装", "docker compose install"]


async def test_hackernews_uses_discussion_url_for_social_intent(respx_mock):

    payload = {"hits": [{"url": "https://blog.example/arc", "title": "Arc browser thoughts", "points": 500, "num_comments": 120, "created_at": "2024-01-02T03:04:05Z", "author": "alice", "objectID": "123"}]}
    respx_mock.get("https://hn.algolia.com/api/v1/search").respond(200, json=payload)
    pq = ParsedQuery(original="HN 上关于 Arc browser 的讨论", search_query="HN 上关于 Arc browser 的讨论", verticals=["social"])
    hits = await HackerNewsProvider().search(pq, 5)
    assert hits[0].url == "https://news.ycombinator.com/item?id=123" and hits[0].extra["linked_url"] == "https://blog.example/arc"
    assert hits[0].extra["points"] == 500


async def test_openalex_prefers_arxiv_location(respx_mock):

    payload = {
        "results": [
            {
                "id": "https://openalex.org/W1",
                "doi": "https://doi.org/10.1/x",
                "title": "Attention Is All You Need",
                "publication_date": "2017-06-12",
                "cited_by_count": 100000,
                "ids": {"arxiv": "1706.03762"},
                "primary_location": {"landing_page_url": "https://doi.org/10.1/x", "pdf_url": None},
                "authorships": [{"author": {"display_name": "A. Vaswani"}}],
                "abstract_inverted_index": {"attention": [1], "is": [0], "all": [2]},
            }
        ]
    }
    respx_mock.get("https://api.openalex.org/works").respond(200, json=payload)
    hits = await OpenAlexProvider().search(ParsedQuery(original="Attention Is All You Need", search_query="Attention Is All You Need"), 5)
    assert hits[0].url == "https://arxiv.org/abs/1706.03762"
    assert hits[0].extra["pdf_url"] == "https://arxiv.org/pdf/1706.03762"
    assert hits[0].snippet.startswith("is attention all")
