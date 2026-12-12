"""Best-effort publisher URLs for Google News RSS articles. The feed remains usable on failure."""
from __future__ import annotations

import asyncio
import base64
import binascii
import logging
import re
from urllib.parse import urljoin, urlsplit

from lxml import html

from ..cache import cache_get, cache_set
from ..config import get_settings
from ..extraction.fetcher import fetch_one
from ..net_guard import check_url_static

log = logging.getLogger(__name__)

_NEWS_HOST = "news.google.com"
_WRAPPER_PATH = re.compile(r"/(?:rss/)?(?:read|articles)/([A-Za-z0-9_-]+)/?")


def wrapper_token(url: str) -> str | None:
    try:
        parts = urlsplit(check_url_static(url))
        match = _WRAPPER_PATH.fullmatch(parts.path)
        if parts.hostname == _NEWS_HOST and match:
            return match[1]
    except ValueError as exc:
        log.debug("invalid news wrapper: %s", exc)
    return None


def _article_url(url: str, publisher: str) -> bool:
    try:
        parts = urlsplit(check_url_static(url))
    except ValueError:
        return False
    host = parts.hostname or ""
    if host == _NEWS_HOST or not (parts.path.strip("/") or parts.query):
        return False
    return not publisher or host == publisher or host.endswith("." + publisher)


def _varint(data: bytes, pos: int) -> tuple[int, int]:
    value = 0
    for shift in range(0, 64, 7):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7f) << shift
        if byte < 0x80:
            return value, pos
    raise ValueError("invalid protobuf integer")


def decode_token_offline(token: str, publisher: str = "") -> str | None:
    """Read legacy protobuf string fields by their wire length, including multi-byte lengths."""
    try:
        data = base64.urlsafe_b64decode(token + "=" * (-len(token) % 4))
        pos = 0
        while pos < len(data):
            key, pos = _varint(data, pos)
            wire = key & 7
            if wire == 2:  # length-delimited field
                size, pos = _varint(data, pos)
                if size > len(data) - pos:
                    break
                field = data[pos:pos + size]
                if field.startswith((b"https://", b"http://")):
                    url = field.decode("utf-8")
                    if _article_url(url, publisher):
                        return url
                pos += size
            elif wire == 0:
                _, pos = _varint(data, pos)
            elif wire in (1, 5):  # fixed64 / fixed32
                pos += 8 if wire == 1 else 4
            else:
                break
    except (IndexError, binascii.Error, ValueError):
        log.debug("feed token has no legacy article URL")
    return None


async def _from_page(wrapper: str, publisher: str, timeout: float) -> str | None:
    # fetch_one applies the same robots policy, redirect and peer checks as page enrichment.
    page = await fetch_one(wrapper, timeout=timeout)
    if not page.ok:
        return None
    if _article_url(page.final_url, publisher):
        return page.final_url
    if page.is_html:
        dom = html.fromstring(page.body)
        for candidate in dom.xpath('//link[@rel="canonical"]/@href | //meta[@property="og:url"]/@content'):
            url = urljoin(page.final_url, candidate)
            if _article_url(url, publisher):
                return url
    return None


async def resolve_items(items: list[dict], budget: float) -> None:
    """Resolve independent articles under one deadline. Always retain completed resolutions."""
    s = get_settings()
    if not s.news_resolve_redirects:
        return
    sem = asyncio.Semaphore(s.news_resolve_concurrency)
    timeout = min(budget, s.news_resolve_timeout)

    async def resolve(it: dict, wrapper: str, publisher: str, key: str) -> None:
        async with sem:
            url = await _from_page(wrapper, publisher, timeout)
        if url:
            it.pop("unresolved_publisher", None)
            it.update(url=url, redirect_from=wrapper)
            cache_set(key, url, s.cache_ttl_page)

    tasks = []
    for it in items:
        wrapper = it["url"]
        token = wrapper_token(wrapper)
        if not token:
            continue
        publisher = it.get("publisher_domain") or ""
        key = "news:publisher:" + token
        url = cache_get(key) or decode_token_offline(token, publisher)
        if isinstance(url, str) and _article_url(url, publisher):
            it.update(url=url, redirect_from=wrapper)
        elif publisher:
            it["unresolved_publisher"] = publisher
            if timeout > 0:
                tasks.append(asyncio.create_task(resolve(it, wrapper, publisher, key)))
    if tasks:
        try:
            await asyncio.wait(tasks, timeout=timeout)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
