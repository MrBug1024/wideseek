"""Evidence-based excerpts through search and contents, including unseen vocabulary."""
from __future__ import annotations

import httpx
import pytest

from wideseek.api.app import create_app
from wideseek.api.schemas import SearchRequestIn
from wideseek.extraction.extractor import Extracted
from wideseek.extraction.fetcher import FetchedPage
from wideseek.extraction.passages import make_highlights
from wideseek.indexing.store import VectorStore
from wideseek.models import SearchHit
from wideseek.retrieval.orchestrator import Orchestrator, SearchRequest
from wideseek.retrieval.rerank import with_highlights


@pytest.mark.parametrize("needle", ["扫码关注", "All Rights Reserved", "fluxsable", "锆岚", "锆"])
def test_query_can_target_any_literal(needle):
    evidence = f"在这里能找到{needle}的说明。"
    text = "设为首页。1999 年增加了 80%。" + evidence * 3
    assert make_highlights(text, needle) == [evidence]


def test_repetition_order_and_proximity():
    first = "Vora begins here."
    second = "Nyl and vora converge."
    text = f"{first}\nUnrelated.\n{second}\n{first}\n{first}"
    assert make_highlights(text, "nyl vora", max_items=1) == [second]
    assert make_highlights(text, "nyl vora", max_items=2) == [first, second]
    near = "Vora nyl cross here."
    far = "Vora has other words between it and nyl."
    assert make_highlights(f"{far}\n{near}", "vora nyl", max_items=1) == [near]


def test_long_sentence_tail_and_budgets():
    text = "沙" * 480 + "锆岚在长句的结尾"
    [window] = make_highlights(text, "锆岚", max_chars=18)
    assert len(window) <= 18 and "锆岚" in window and window in text
    assert make_highlights(text, "锆", max_chars=1) == ["锆"]
    assert make_highlights(text, "锆", 0) == make_highlights(text, "锆", max_items=0) == []
    assert make_highlights(" \n ", "topic") == []


def test_search_uses_the_same_scorer_for_snippets_and_text():
    text = "An unrelated first sentence.\nThe term threx appears here."
    hits = [SearchHit("https://a.test", snippet=text), SearchHit("https://b.test", text=text)]
    with_highlights("threx", hits, 40, 1)
    assert [h.highlights for h in hits] == [["The term threx appears here."]] * 2
    with_highlights("threx", hits, 0)
    assert all(not h.highlights for h in hits)


def test_search_options_are_part_of_the_result_cache_identity():
    body = SearchRequestIn.model_validate({"query": "source", "contents": {"highlights": {
        "query": "different", "maxCharacters": 12, "numSentences": 2,
    }}})
    req = body.to_internal()
    assert (req.highlight_query, req.highlight_max_chars, req.highlight_items) == ("different", 12, 2)
    key = req.cache_key()
    for field, other in [("highlight_query", "changed"), ("highlight_max_chars", 0), ("highlight_items", 1)]:
        assert SearchRequest(**{**vars(req), field: other}).cache_key() != key


@pytest.mark.parametrize("live", ["never", "preferred"])
async def test_contents_honors_highlight_and_text_limits_independently(monkeypatch, live):
    import wideseek.retrieval.orchestrator as orch

    url = "https://example.test/doc"
    text = "Beginning without a query match. " * 4 + "稀有锆岚在这里。"
    monkeypatch.setattr(VectorStore, "get", classmethod(lambda cls: cls.__new__(cls)))
    monkeypatch.setattr(VectorStore, "get_page", lambda self, u: {"url": u, "text": text, "title": "Page"})

    async def fetch_many(urls, **kwargs):
        return [FetchedPage(url=url, final_url=url, status=200, content_type="text/html", body=b"ok")]

    monkeypatch.setattr(orch, "fetch_many", fetch_many)
    monkeypatch.setattr(orch, "extract_page", lambda page: Extracted(url=url, title="Page", text=text))
    transport = httpx.ASGITransport(app=create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        for limit in [10, 0]:
            res = await client.post("/v1/contents", json={"urls": [url], "livecrawl": live,
                                    "highlights": {"query": "锆岚", "maxCharacters": limit, "numSentences": 1}})
            res.raise_for_status()
            [item] = res.json()["results"]
            assert item["text"] == text
            assert item["highlights"] == (["稀有锆岚在这里。"] if limit else [])


async def test_search_uses_highlight_query_from_request(monkeypatch):
    async def gather(self, providers, pq, limit, pageno=1):
        return {"test": [SearchHit("https://example.test/doc", title="Searchable document",
                                   snippet="Searchable document.\nHere lies threx.", source="test")]}

    monkeypatch.setattr(Orchestrator, "_gather", gather)
    req = SearchRequestIn.model_validate({"query": "searchable", "type": "fast", "livecrawl": "never",
                                         "contents": {"highlights": {"query": "threx", "numSentences": 1}}})
    response = await Orchestrator.get().search(req.to_internal())
    assert response.results[0]["highlights"] == ["Here lies threx."]


def test_a_merge_keeps_the_highlight_source_with_the_actual_body():
    from wideseek.indexing.store import to_hit

    url = "https://library.example/plates"
    article = "The plate catalogue documents the recovered stamp."
    indexed = to_hit({"url": url, "text": article}, 1.0, 0)
    provider = SearchHit(url, text="Search index summary of the catalogue.")
    provider.merge(indexed)
    with_highlights("stamp", [provider])
    result = Orchestrator.get()._to_dict(provider, SearchRequest("stamp"), None)
    assert result["highlights"] == [article] and result["highlight_source"] == "page"

    # A web page can verify a caption but have no body. Its origin cannot
    # turn the search provider's separate text into an original-page excerpt.
    empty_page = SearchHit(url, extra={"_read_url": url}, media={"images": [{"url": url + "/photo"}]})
    separate = SearchHit(url, text="The stamp appears in the index summary.")
    separate.merge(empty_page)
    with_highlights("stamp", [separate])
    row = Orchestrator.get()._to_dict(separate, SearchRequest("stamp"), None)
    assert row["highlights"] == [separate.text] and row["highlight_source"] == "provider"


@pytest.mark.parametrize("mode", ["auto", "deep"])
async def test_search_keeps_page_reads_off_when_the_caller_disables_livecrawl(monkeypatch, mode):
    import wideseek.retrieval.orchestrator as orch
    from wideseek.indexing.pipeline import IndexingPipeline

    calls = []
    url = "https://archive.example/catalogue"
    linked = {"url": url + "/appendix", "title": "Vora plate appendix"}

    async def gather(self, providers, pq, limit, pageno=1):
        return {"fixture": [SearchHit(url, title="Vora plate catalogue", snippet="Catalogue of Vora plates.",
                                     links={"citations": [linked], "subpages": [linked]})]}

    async def page_read(*args, **kwargs):
        calls.append("read")
        return []

    monkeypatch.setattr(Orchestrator, "_gather", gather)
    monkeypatch.setattr(Orchestrator, "_enrich", page_read)
    monkeypatch.setattr(Orchestrator, "_attach_subpages", page_read)
    monkeypatch.setattr(orch, "fetch_many", page_read)
    monkeypatch.setattr(IndexingPipeline, "enqueue_background", lambda *args, **kwargs: calls.append("enqueue"))
    resp = await Orchestrator.get().search(SearchRequest(
        query="Vora plates", mode=mode, strict_filter=False, use_llm=False,
        livecrawl="never", subpages=1, debug=True,
    ))
    assert resp.results and resp.results[0]["url"] == url
    assert resp.results[0]["highlight_source"] == "provider" and calls == []
