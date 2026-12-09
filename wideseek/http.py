"""Shared async HTTP client with polite defaults, retries and a small JSON helper."""
from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from .config import get_settings

log = logging.getLogger("wideseek.http")
_client: httpx.AsyncClient | None = None
_stateless_client: httpx.AsyncClient | None = None
_lock = asyncio.Lock()


class _RejectAllCookies(httpx.Cookies):
    """Stateless cookie container: keeps connection pooling warm without accumulating tracking cookies."""

    def extract_cookies(self, response: httpx.Response) -> None:  # noqa: ARG002
        return None


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (408, 425, 429, 500, 502, 503, 504)
    return False


async def get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        async with _lock:
            if _client is None or _client.is_closed:
                s = get_settings()
                _client = httpx.AsyncClient(
                    timeout=httpx.Timeout(s.provider_timeout, connect=3.5),
                    limits=httpx.Limits(max_connections=128, max_keepalive_connections=64, keepalive_expiry=90),
                    headers={
                        "User-Agent": s.fetch_user_agent,
                        "Accept": "application/json, text/html;q=0.9, */*;q=0.8",
                        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                    },
                    follow_redirects=True,
                    http2=False,
                )
    return _client


async def get_stateless_client() -> httpx.AsyncClient:
    """Shared warm connection pool that never persists Set-Cookie headers (fast SSR scraping)."""
    global _stateless_client
    if _stateless_client is None or _stateless_client.is_closed:
        async with _lock:
            if _stateless_client is None or _stateless_client.is_closed:
                s = get_settings()
                _stateless_client = httpx.AsyncClient(
                    timeout=httpx.Timeout(s.provider_timeout, connect=3.5),
                    limits=httpx.Limits(max_connections=64, max_keepalive_connections=32, keepalive_expiry=90),
                    cookies=_RejectAllCookies(),
                    follow_redirects=True,
                    http2=False,
                )
    return _stateless_client


async def close_client() -> None:
    global _client, _stateless_client
    if _client is not None:
        await _client.aclose()
        _client = None
    if _stateless_client is not None:
        await _stateless_client.aclose()
        _stateless_client = None


async def fetch_json(
    url: str,
    *,
    params: dict | None = None,
    headers: dict | None = None,
    timeout: float | None = None,
    retries: int = 1,
    cache_key: str | None = None,
    cache_ttl: int = 1800,
) -> Any | None:
    """GET url and return parsed JSON (or None on failure after retries). Cached on disk if cache_key given."""
    if cache_key:
        from .cache import cache_get, cache_set

        hit = cache_get(cache_key)
        if hit is not None:
            return hit
    client = await get_client()
    try:
        async for attempt in AsyncRetrying(
            reraise=True,
            retry=retry_if_exception(_retryable),
            stop=stop_after_attempt(retries + 1),
            wait=wait_exponential(0.25, 0.25, 1.0),
        ):
            with attempt:
                r = await client.get(url, params=params, headers=headers, timeout=timeout)
                r.raise_for_status()
                data = r.json()
                if cache_key:
                    from .cache import cache_set

                    cache_set(cache_key, data, cache_ttl)
                return data
    except Exception as e:  # noqa: BLE001
        log.warning("fetch_json failed %s: %s", url, e)
        return None
    return None


async def fetch_text(
    url: str,
    *,
    headers: dict | None = None,
    timeout: float | None = None,
    max_bytes: int = 3_000_000,
) -> str | None:
    client = await get_client()
    try:
        async with client.stream("GET", url, headers=headers, timeout=timeout) as r:
            if r.status_code >= 400:
                return None
            ctype = r.headers.get("content-type", "")
            if not any(x in ctype for x in ("text/html", "text/plain", "application/xhtml", "xml", "json", "text/csv", "application/rss", "application/atom")):
                return None
            chunks, size = [], 0
            async for chunk in r.aiter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    break
                chunks.append(chunk)
            raw = b"".join(chunks)
            enc = r.encoding or "utf-8"
            try:
                return raw.decode(enc, errors="ignore")
            except LookupError:
                return raw.decode("utf-8", errors="ignore")
    except Exception as e:  # noqa: BLE001
        log.debug("fetch_text failed %s: %s", url, e)
        return None
