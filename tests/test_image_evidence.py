"""Image attribution, no-evidence behavior and the two public search consumers."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import httpx
import pytest

from wideseek.agent.chat import _EvidencePool
from wideseek.agent.image_evidence import ImageReview, image_candidates
from wideseek.api.app import create_app
from wideseek.auth import ApiKeyManager
from wideseek.config import reset_settings
from wideseek.db import ConsoleDB
from wideseek.extraction.extractor import extract_html
from wideseek.extraction.fetcher import FetchedPage
from wideseek.llm.client import LLMClient
from wideseek.media import image_labels, merge_media
from wideseek.models import ParsedQuery, SearchHit
from wideseek.providers.global_free import WikimediaImagesProvider
from wideseek.retrieval.intent_guard import build_intent
from wideseek.retrieval.orchestrator import Orchestrator
from wideseek.retrieval.quality import competing_titles
from wideseek.retrieval.rerank import rerank, with_highlights

PAGE = "https://gazette.example/features/visitor"
PHOTO = "https://media.example/photo?asset=3"
CAPTION = "Left: Mira Chen."
AFFILIATION = "Mira Chen spoke on behalf of Fern Works."
QUESTION = "Photos of Mira Chen at Fern Works"


def _extract(markup):
    return extract_html(FetchedPage(PAGE, status=200, content_type="text/html", body=markup.encode()))


def _item(**kwargs):
    return {
        "url": PAGE,
        "title": "An evening discussion",
        "source_id": 7,
        "highlight_source": "page",
        "highlights": [AFFILIATION],
        "media": {
            "images": [
                {"url": PHOTO, "source_url": PAGE, "evidence_origin": "page", "caption": CAPTION},
            ]
        },
        **kwargs,
    }


def test_captions_are_attached_to_the_correct_asset_before_limiting_the_list():
    filler = "".join(f'<img src="/media?asset={n}" alt="Decoration">' for n in range(22))
    ex = _extract(
        f'<meta property="og:image" content="{PHOTO}"><article>{filler}'
        f'<figure><img src="{PHOTO}"><figcaption>{CAPTION}<span itemprop="creditText">By A. Fox</span></figcaption></figure>'
        '<figure><img src="/a"><img src="/b"><figcaption>Shared line</figcaption></figure>'
        '<p><img src="/c"></p><p>Standing at the lectern: Mira Chen.</p></article>'
    )
    media = ex.compact_media(QUESTION)
    assert len(media["images"]) == 15
    by_url = {i["url"]: i for i in ex.media["images"]}
    assert media["images"][0]["url"] == PHOTO and by_url[PHOTO]["caption"] == CAPTION
    assert not image_labels(by_url["https://gazette.example/a"], PAGE)
    adjacent = by_url["https://gazette.example/c"]
    assert not image_labels(adjacent, PAGE) and "Mira Chen" in adjacent["adjacent_text"]
    assert image_labels(by_url[PHOTO], "https://mirror.example/features/visitor") == ()
    merged = merge_media({"images": [{"url": PHOTO, "alt": "Index headline"}]}, media)
    assert image_labels(merged["images"][0], PAGE) == (CAPTION,)
    late = _extract(
        f'<article>{filler}<figure><img src="{PHOTO}"><figcaption>{CAPTION}</figcaption></figure></article>'
    )
    assert late.compact_media(QUESTION)["images"][0]["url"] == PHOTO


@pytest.mark.parametrize(
    "item",
    [
        _item(highlights=["Mira Chen works for a different studio."]),
        _item(highlight_source="provider"),
        _item(highlights=["Mira Chen was there.", "Fern Works also attended."]),
        _item(
            media={
                "images": [
                    {"url": PHOTO, "source_url": PAGE, "evidence_origin": "page", "caption": "A group at the stage."}
                ]
            }
        ),
        _item(media={"images": [{"url": PHOTO, "alt": "Mira Chen at Fern Works"}]}),
        _item(
            media={
                "images": [
                    {
                        "url": "http://127.0.0.1/private",
                        "source_url": PAGE,
                        "evidence_origin": "page",
                        "caption": CAPTION,
                    }
                ]
            }
        ),
    ],
)
def test_neither_unverified_context_nor_another_pages_evidence_identifies_this_picture(item):
    neighbor = _item(url="https://other.example/document", media={})
    assert image_candidates([item, neighbor], build_intent(QUESTION)) == []


async def test_reviews_require_both_exact_quotes_and_support_richer_reads():
    intent = build_intent(QUESTION)
    page = _item(highlight_source="provider")
    client = AsyncMock(spec=LLMClient)
    review = ImageReview()
    await review.select([page], intent, client, None)
    client.chat_json.assert_not_awaited()
    page.update(page_read=True, text=AFFILIATION)
    [candidate] = image_candidates([page], intent)
    base = {"id": candidate.key, "label": CAPTION, "context": AFFILIATION}
    client.chat_json.return_value = {
        "matches": [
            {**base, "id": "invented"},
            {**base, "label": "invented"},
            {**base, "context": "invented"},
            {**base, "context": ""},
        ]
    }
    await review.select([page], intent, client, None)
    assert not review.selected
    page["text"] += " Fern Works also sent Mira Chen as its representative."
    client.chat_json.return_value = {"matches": [base, base]}
    await review.select([page], intent, client, None)
    await review.select([page], intent, client, None)
    assert client.chat_json.await_count == 2
    [image] = review.selected
    assert (image["url"], image["source_index"], image["evidence_text"], image["context_text"]) == (
        PHOTO,
        7,
        CAPTION,
        AFFILIATION,
    )
    assert "[7]" in review.answer(False, [page], intent)


async def test_file_publisher_metadata_points_to_original_and_excludes_photo_credit(monkeypatch):
    from wideseek.providers import global_free

    body = {
        "query": {
            "pages": {
                "31": {
                    "index": 1,
                    "title": "File:Group.jpg",
                    "imageinfo": [
                        {
                            "mime": "image/jpeg",
                            "descriptionurl": PAGE,
                            "url": PHOTO,
                            "thumburl": PHOTO + "&width=320",
                            "extmetadata": {
                                "ImageDescription": {"value": "<b>Two treasurers at the signing.</b>"},
                                "Artist": {"value": "Mira Chen at Fern Works"},
                            },
                        }
                    ],
                }
            }
        }
    }
    fetch = AsyncMock(return_value=body)
    monkeypatch.setattr(global_free, "fetch_json", fetch)
    [hit] = await WikimediaImagesProvider().search(ParsedQuery(QUESTION, QUESTION), 5)
    [img] = hit.media["images"]
    assert "extmetadata" in fetch.await_args.kwargs["params"]["iiprop"]
    assert img["url"] == PHOTO and img["thumb"] != PHOTO
    assert image_labels(img, PAGE) == ("Two treasurers at the signing.",)
    assert not image_candidates([_item(media=hit.media)], build_intent(QUESTION))


@pytest.mark.parametrize("verified", [True, False])
async def test_api_key_and_agent_use_same_evidence_with_an_unseen_name(monkeypatch, verified):
    monkeypatch.setenv("WIDESEEK_API_KEY", "offline")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://model.example")
    reset_settings()
    source = _item()["media"] if verified else {}

    async def gather(self, providers, pq, limit, pageno=1):
        return {
            "catalog": [
                SearchHit(
                    PAGE,
                    "Mira Chen at Fern Works",
                    snippet=AFFILIATION,
                    text=AFFILIATION,
                    extra={"_read_url": PAGE},
                    media=source,
                    source="catalog",
                    category="image",
                )
            ]
        }

    monkeypatch.setattr(Orchestrator, "_gather", gather)
    tool_call = {
        "id": "w",
        "name": "web_search",
        "arguments": {"query": "rewritten", "mode": "fast", "deliverable": "images_and_text"},
    }
    planner = AsyncMock(
        side_effect=[{"tool_calls": [tool_call]}, {"content": "Guess all pictures show Mira Chen [1]."}]
    )
    monkeypatch.setattr(LLMClient, "chat_with_tools", planner)

    async def review(self, messages, **kw):
        [candidate] = json.loads(messages[-1]["content"])["images"]
        return {"matches": [{"id": candidate["id"], "label": CAPTION, "context": AFFILIATION}]}

    monkeypatch.setattr(LLMClient, "chat_json", review)
    db = ConsoleDB.get()
    owner = db.upsert_user_by_sub("isolated-reader")
    other = db.upsert_user_by_sub("other-reader")
    key = ApiKeyManager.get().create_key("reader", user_id=owner["id"])["key"]
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=create_app()), base_url="http://test", headers={"x-api-key": key}
    ) as client:
        result = await client.post(
            "/v1/search",
            json={"query": QUESTION, "category": "image", "type": "fast", "livecrawl": "never", "use_llm": False},
        )
        result.raise_for_status()
        [row] = result.json()["results"]
        response = await client.post(
            "/agent/chat",
            json={
                "messages": [{"role": "user", "content": QUESTION}],
                "category": "image",
                "mode": "fast",
                "stream": False,
            },
        )
        response.raise_for_status()
        answer = response.json()
    assert row["highlight_source"] == "page" and AFFILIATION in row["highlights"]
    assert (row["url"], answer["results"][0]["url"]) == (PAGE, PAGE)
    assert "Guess" not in answer["answer"] and "[1]" in answer["answer"]
    if verified:
        assert row["media"]["images"][0]["url"] == answer["media"]["images"][0]["url"] == PHOTO
    else:
        assert not answer["media"].get("images") and "could not verify" in answer["answer"]
    assert db.query_requests(owner_id=owner["id"])["total"] == 2
    assert db.query_requests(owner_id=other["id"])["total"] == 0


async def test_requested_title_qualifier_and_reported_fused_order_agree():
    q = "Which payload length does the Indigo Atlas Jade Revision specify?"
    name = "Indigo Cartographic Atlas Handbook"
    old = SearchHit(
        "https://mirror.example/archive", f"{name} (Ochre Revision)", snippet=q, fused_score=1, extra={"_index_rrf": 1}
    )
    exact = SearchHit(
        "https://press.example/edition", f"{name} (Jade Revision)", fused_score=0.7, extra={"_index_rrf": 0.4}
    )
    assert competing_titles([old, exact], q) == {old.url}
    extra = SearchHit(
        "https://notes.example/indices", "Indigo Atlas and editions", fused_score=0.7, extra={"_index_rrf": 0.7}
    )
    rows = await rerank(q, [old, exact, extra], llm=False)
    assert rows.index(exact) < rows.index(old)
    assert [h.final_score for h in rows] == sorted((h.final_score for h in rows), reverse=True)


def test_provider_excerpt_survives_same_url_merge_but_does_not_move_to_another_source():
    hit = SearchHit(PAGE, snippet="About the survey. " * 20)
    hit.merge(SearchHit(PAGE, snippet="The Quoril seal is silver."))
    with_highlights("Quoril seal", [hit], max_items=1)
    assert hit.highlights == ["The Quoril seal is silver."]
    pool = _EvidencePool()
    assert pool.upsert({"url": PAGE, "title": "The seal"}) != pool.upsert({"url": PAGE + "/other", "title": "The seal"})


async def test_missing_image_identity_retries_both_literal_names_and_keeps_earlier_results(monkeypatch):
    from dataclasses import replace

    from wideseek.retrieval.orchestrator import SearchRequest

    question = "星舟数据余川的照片"
    kept = SearchHit("https://notes.example/interview", "星舟数据采访余川", snippet="星舟数据出版了余川的访谈。")
    wrong = SearchHit("https://elsewhere.example/film", "余川的照片", snippet="这张照片收录在旅行相册里。")
    image = {"url": PHOTO, "source_url": PAGE, "caption": "星舟数据的余川在会场发言。", "evidence_origin": "page"}
    queried = []

    async def gather(self, providers, parsed, limit, pageno=1):
        queried.append(parsed.search_query)
        if len(queried) == 1:
            return {"web": [wrong, kept]}
        return {"web": [replace(kept, url=PAGE, title="余川在星舟数据年会上发言", media={"images": [image]})]}

    monkeypatch.setattr(Orchestrator, "_gather", gather)
    answer = await Orchestrator().search(
        SearchRequest(question, category="image", use_llm=False, livecrawl="never", dedup_canonical=False)
    )
    assert queried == [question, "星舟数据 余川"]
    assert {r["url"] for r in answer.results} == {PAGE, kept.url}


def test_unfamiliar_subject_in_conversational_query_is_not_diluted_by_framing_words():
    from wideseek.retrieval.quality import extract_query_anchors, filter_irrelevant_hits

    q = "Show me a photo of a zeldric talvex."
    pq = ParsedQuery(q, q)
    terms = set(extract_query_anchors(pq).distinctive_terms)
    assert {"zeldric", "talvex"} <= terms and "of" not in terms
    relevant = SearchHit(PAGE, "Zeldric Talvex", snippet="Original specimen on display.")
    noise = SearchHit("https://photos.example/sets", "Show me a photo", snippet="An archive of prints.")
    hits, _ = filter_irrelevant_hits([noise, relevant], pq)
    assert hits == [relevant]
