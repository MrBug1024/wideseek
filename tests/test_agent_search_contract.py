import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from wideseek.api.schemas import SearchRequestIn
from wideseek.indexing.store import VectorStore
from wideseek.mcp_server import MCPDispatcher
from wideseek.retrieval import orchestrator as core


@pytest.mark.asyncio
async def test_remote_search_without_url(monkeypatch):
    async def post(self, url, *, headers, json):
        assert url == 'https://search.example/v1/search'
        body = SearchRequestIn.model_validate(json)
        assert body.start_published_date == '2025-02-01'
        assert body.num_results == 8 and body.include_text is False
        return httpx.Response(200, json={'results': []}, request=httpx.Request('POST', url))

    monkeypatch.setattr(httpx.AsyncClient, 'post', post)
    args = {'query': 'q', 'time_range': 'week', 'start_published_date': '2025-02-01'}
    reply = await MCPDispatcher('https://search.example/v1').handle_message({
        'id': 1, 'method': 'tools/call', 'params': {'name': 'wideseek_search', 'arguments': args},
    })
    result = reply['result']
    assert result['isError'] is False
    assert result['structuredContent'] == json.loads(result['content'][0]['text']) == {'results': []}


@pytest.mark.asyncio
async def test_batch_preserves_distinct_reads(monkeypatch):
    urls = ['https://example.org/a', 'https://example.org/a/']
    pages = [SimpleNamespace(ok=True, final_url='https://example.org/b'),
             SimpleNamespace(ok=False, error='timeout')]
    monkeypatch.setattr(core, 'fetch_many', AsyncMock(return_value=pages))
    monkeypatch.setattr(VectorStore, 'get', lambda: SimpleNamespace(get_page=lambda u: None))
    monkeypatch.setattr(core, 'extract_page', lambda fp: SimpleNamespace(
        ok=True, title='A', author=None, published_date=None, lang='en', image=None,
        site_name=None, outline=[], text='The original document describes the experiment in detail.',
    ))
    first, second = await core.Orchestrator().contents(
        urls, with_links=False, with_media=False, with_highlights_flag=True, highlights_query='experiment',
    )
    assert first['requested_url'] == urls[0] and first['url'] == pages[0].final_url
    assert first['highlight_source'] == 'page'
    assert second == {'url': urls[1], 'error': 'timeout'}
