"""Regressions for W-06: invalid search input must be rejected with 422, not silently coerced."""
from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from wideseek.api.app import app
from wideseek.api.schemas import SearchRequestIn


def test_unknown_mode_rejected():
    with pytest.raises(ValidationError):
        SearchRequestIn.model_validate({"query": "q", "mode": "definitely-not-a-mode"})


@pytest.mark.parametrize("bad", [0, -2, 101])
def test_num_results_out_of_range_rejected(bad):
    with pytest.raises(ValidationError):
        SearchRequestIn.model_validate({"query": "q", "numResults": bad})


def test_unknown_field_rejected():
    with pytest.raises(ValidationError):
        SearchRequestIn.model_validate({"query": "q", "searchType": "neural"})


def test_mode_is_case_insensitive():
    internal = SearchRequestIn.model_validate({"query": "q", "mode": "NEURAL"}).to_internal()
    assert internal.mode == "neural"


@pytest.mark.parametrize(
    "payload",
    [
        {"query": "python asyncio", "mode": "definitely-not-a-mode"},
        {"query": "python asyncio", "numResults": -2},
        {"query": "python asyncio", "searchType": "neural"},
    ],
)
async def test_search_endpoint_rejects_invalid_input_with_422(payload):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/v1/search", json=payload)
    assert r.status_code == 422
    assert r.json()["detail"]
