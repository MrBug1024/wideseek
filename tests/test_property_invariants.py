"""P2 deterministic gates: Hypothesis invariants for URL/cache/dedup/chunk boundaries."""

from __future__ import annotations

import asyncio

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from wideseek.extraction.chunker import chunk_text
from wideseek.extraction.fetcher import fetch_many
from wideseek.models import SearchHit
from wideseek.retrieval.orchestrator import SearchRequest
from wideseek.retrieval.quality import deduplicate_canonical
from wideseek.utils import normalize_url

SETTINGS = settings(
    max_examples=40,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow],
)

URLS = st.from_regex(
    r"https?://[a-z0-9][a-z0-9.-]{0,20}(/[A-Za-z0-9._~%-]{0,40})?",
    fullmatch=True,
)
PATHS = st.from_regex(r"[A-Za-z0-9._~-]{1,40}", fullmatch=True)


@SETTINGS
@given(URLS)
def test_normalize_url_is_idempotent(url: str) -> None:
    once = normalize_url(url)
    assert normalize_url(once) == once
    assert normalize_url(once + "#section") == once


@SETTINGS
@given(URLS)
def test_normalize_url_strips_tracking(sorted_url: str) -> None:
    once = normalize_url(sorted_url)
    if "?" not in once:
        assert normalize_url(once + "?utm_source=spam&utm_medium=x") == once


@SETTINGS
@given(st.text(alphabet="abcXYZ 中文。，", max_size=120))
def test_cache_key_is_stable_and_field_sensitive(text: str) -> None:
    base = SearchRequest(query=text, num_results=5)
    assert base.cache_key() == SearchRequest(query=text, num_results=5).cache_key()
    if text:
        assert base.cache_key() != SearchRequest(query=text + "x", num_results=5).cache_key()


@SETTINGS
@given(st.integers(min_value=80, max_value=400), st.text(alphabet="ab cd\n。", max_size=600))
def test_chunks_respect_max_chars(max_chars: int, text: str) -> None:
    chunks = chunk_text(text, max_chars=max_chars, overlap=min(40, max_chars // 4))
    assert all(len(c) <= max_chars for c in chunks)
    assert all(c.strip() for c in chunks)


@SETTINGS
@given(st.lists(URLS, max_size=6))
def test_dedupe_never_inflates_and_keeps_canonical_unique(urls: list[str]) -> None:
    hits = [SearchHit(url=u, title=f"t{i}", snippet="x" * 80) for i, u in enumerate(urls)]
    out, collapsed = deduplicate_canonical(hits)
    assert len(out) <= len(hits)
    assert len(out) + collapsed == len(hits)
    assert len({normalize_url(h.url) for h in out}) == len(out)


def test_empty_inputs_are_safe() -> None:
    assert normalize_url("") == ""
    assert chunk_text("") == []
    assert deduplicate_canonical([]) == ([], 0)
    request = SearchRequest(query="q", num_results=3)
    assert len(request.cache_key()) > len("search:v7:")
    assert asyncio.run(fetch_many([], timeout=0.5)) == []
