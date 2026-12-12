"""SearXNG's on-demand Sogou WeChat article index. Only publisher URLs are citable."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from urllib.parse import parse_qs, urlencode, urljoin, urlsplit

from lxml import etree, html

from ..config import get_settings
from ..extraction.fetcher import fetch_one
from ..http import fetch_json
from ..models import ParsedQuery, SearchHit
from ..net_guard import REDIRECT_STATUSES, check_url_static
from .base import SearchProvider

log = logging.getLogger(__name__)


class WechatArticlesProvider(SearchProvider):
    name = "sogou_wechat"
    engine = "sogou wechat"  # SearXNG engine ID, including the space
    publisher = "mp.weixin.qq.com"
    label = "微信公众号文章 (WeChat Official Accounts)"

    def __init__(self, base_url: str, timeout: float):
        self.endpoint = base_url.rstrip("/") + "/search"
        self.timeout = timeout
        self._retry_after = 0.0

    @classmethod
    def in_scope(cls, pq: ParsedQuery) -> bool:
        included = {d.lower() for d in pq.include_domains}
        return cls.publisher in included and not any(
            cls.publisher == d.lower() or cls.publisher.endswith("." + d.lower()) for d in pq.exclude_domains
        )

    def manual_search_link(self, pq: ParsedQuery) -> dict[str, str] | None:
        if not self.in_scope(pq):
            return None
        params = urlencode({"tab": "weixin_vertical", "query": pq.search_query})
        return {"label": self.label, "url": f"https://www.sogou.com/iweixin?{params}"}

    def describe(self) -> dict:
        return {**super().describe(), "engine": self.engine, "publisher": self.publisher, "label": self.label}

    @classmethod
    def is_article(cls, url: str) -> bool:
        try:
            parts = urlsplit(check_url_static(url))
            if parts.hostname != cls.publisher:
                return False
            if re.fullmatch(r"/s/[\w-]+/?", parts.path, re.ASCII):
                return True
            query = parse_qs(parts.query)
            return parts.path == "/s" and all(query.get(field) for field in ("__biz", "mid", "idx"))
        except ValueError:
            return False

    @staticmethod
    def _is_wrapper(url: str) -> bool:
        try:
            parts = urlsplit(check_url_static(url))
            return parts.hostname == "weixin.sogou.com" and parts.path == "/link" and bool(parse_qs(parts.query).get("url"))
        except ValueError:
            return False

    @classmethod
    async def _resolve(cls, wrapper: str, timeout: float) -> str | None:
        # Read the wrapper's own declaration. The destination is a link for the
        # user and need not allow crawling for us to return it as a search hit.
        page = await fetch_one(wrapper, timeout=timeout, follow_redirects=False, use_cache=False)
        targets: list[str] = []
        if page.status in REDIRECT_STATUSES and page.headers.get("location"):
            targets.append(page.headers["location"])
        elif page.ok and page.is_html:
            try:
                dom = html.fromstring(page.body)
                targets = dom.xpath('//link[@rel="canonical"]/@href | //meta[@property="og:url"]/@content')
            except (ValueError, etree.ParserError):
                return None
        for target in targets:
            try:
                url = urljoin(wrapper, target)
            except ValueError as exc:
                log.debug("Invalid publisher link declaration: %s", exc)
                continue
            if cls.is_article(url):
                return url
        return None

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        return await self.search_page(pq, limit, 1)

    async def search_page(self, pq: ParsedQuery, limit: int, pageno: int) -> list[SearchHit]:
        if not self.in_scope(pq) or not pq.search_query or limit <= 0 or time.monotonic() < self._retry_after:
            return []
        deadline = time.monotonic() + self.timeout
        data = await fetch_json(self.endpoint, params={
            "q": pq.search_query, "engines": self.engine, "format": "json", "pageno": max(1, pageno),
        }, retries=0, timeout=self.timeout)
        if not isinstance(data, dict) or (data.get("unresponsive_engines") and not data.get("results")):
            status = data.get("unresponsive_engines") if isinstance(data, dict) else "unreachable"
            log.info("SearXNG on-demand engine status: %s", status)
            self._retry_after = time.monotonic() + get_settings().searxng_cooldown_seconds
            return []
        rows = [
            row for row in (data.get("results") or [])
            if isinstance(row, dict) and row.get("engine") == self.engine
            and isinstance(row.get("url"), str) and isinstance(row.get("title"), str) and row["title"].strip()
        ]
        settings = get_settings()
        rows = rows[:max(limit, settings.searxng_page_size)]
        wrappers = dict.fromkeys(row["url"] for row in rows if self._is_wrapper(row["url"]))
        budget = min(settings.enrich_time_budget, deadline - time.monotonic())
        resolved: dict[str, str] = {}
        if wrappers and budget > 0:
            sem = asyncio.Semaphore(max(1, settings.fetch_concurrency))

            async def resolve(url: str) -> None:
                async with sem:
                    target = await self._resolve(url, budget)
                    if target:
                        resolved[url] = target

            tasks = [asyncio.create_task(resolve(url)) for url in list(wrappers)[:min(limit, settings.enrich_top_k)]]
            if tasks:
                try:
                    await asyncio.wait(tasks, timeout=budget)
                finally:
                    for task in tasks:
                        if not task.done():
                            task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
        hits: list[SearchHit] = []
        seen: set[str] = set()
        for row in rows:
            raw_url: str = row["url"]
            url = resolved.get(raw_url, raw_url)
            if url in seen or not self.is_article(url):
                continue
            seen.add(url)
            extra = {"redirect_from": raw_url} if url != raw_url else {}
            if row.get("thumbnail"):
                extra["thumbnail"] = row["thumbnail"]
            hits.append(self.mk_hit(
                url=url, title=row["title"], snippet=row.get("content") or "", rank=len(hits),
                provider=f"searxng:{self.engine}@publisher", published=row.get("publishedDate"),
                author=row.get("author"), extra=extra,
            ))
            if len(hits) >= limit:
                break
        return hits
