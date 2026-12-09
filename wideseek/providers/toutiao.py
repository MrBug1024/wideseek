"""Toutiao Web Search provider (so.toutiao.com SSR JSON extraction).

Strong Chinese web/news/interview/article coverage (人民网, 澎湃, 搜狐, 新浪, IT之家, 今日头条, etc.)
with zero API cost and rich thumbnails / publish dates.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import UTC, datetime
from typing import Any

from ..cache import cache_get, cache_set
from ..http import get_client, get_stateless_client
from ..keywords import web_query
from ..models import ParsedQuery, SearchHit, guess_category
from ..utils import strip_html
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.toutiao")

_JSON_SCRIPT_RE = re.compile(r'<script[^>]*type=["\']application/json["\'][^>]*>(.*?)</script>', re.S | re.I)
_CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)


def _extract_toutiao_items(html: str, limit: int) -> list[dict]:
    items: list[dict] = []
    seen_urls: set[str] = set()
    for m in _JSON_SCRIPT_RE.finditer(html):
        raw = m.group(1)
        if len(raw) < 200 or "HotSearchQueryType" in raw:
            continue
        try:
            obj = json.loads(raw)
        except Exception:
            log.debug("skipping a non-JSON toutiao payload", exc_info=True)
        if not isinstance(obj, dict):
            continue
        d = obj.get("data")
        if not isinstance(d, dict):
            continue
        display = d.get("display")
        disp: dict[str, Any] = display if isinstance(display, dict) else {}

        # Title
        title = ""
        if isinstance(disp.get("title"), dict):
            title = disp["title"].get("text") or ""
        if not title:
            title = d.get("title") or ""
        title = strip_html(str(title)).strip()

        # URL
        url = ""
        for cand in (
            d.get("url"),
            d.get("article_url"),
            d.get("share_url"),
            (disp.get("info") or {}).get("url") if isinstance(disp.get("info"), dict) else None,
            disp["title"].get("url") if isinstance(disp.get("title"), dict) else None,
        ):
            if isinstance(cand, str) and cand.startswith(("http://", "https://")):
                url = cand.strip()
                break
        if not url and isinstance(d.get("seo_url"), str) and d["seo_url"].startswith("/"):
            url = "https://www.toutiao.com" + d["seo_url"]
        if not title or not url or url in seen_urls:
            continue
        if "so.toutiao.com/search" in url or url.startswith("sslocal://"):
            continue
        seen_urls.add(url)

        # Summary / snippet
        summary = ""
        if isinstance(disp.get("summary"), dict):
            summary = disp["summary"].get("text") or ""
        if not summary:
            summary = d.get("abstract") or d.get("summary") or ""
        summary = strip_html(str(summary)).strip()

        # Thumbnail image
        thumb = None
        for ic in (d.get("image_url"), d.get("middle_image"), d.get("large_image_url")):
            if isinstance(ic, str) and ic.startswith(("http://", "https://")):
                thumb = ic
                break
            if isinstance(ic, dict) and isinstance(ic.get("url"), str) and ic["url"].startswith("http"):
                thumb = ic["url"]
                break
        if not thumb and isinstance(d.get("image_list"), list) and d["image_list"]:
            first_im = d["image_list"][0]
            if isinstance(first_im, dict) and isinstance(first_im.get("url"), str):
                thumb = first_im["url"]

        # Publish date
        pub = None
        for tk in ("publish_time", "behot_time", "create_time"):
            tv = d.get(tk)
            if isinstance(tv, (int, float)) and tv > 1_000_000_000:
                try:
                    pub = datetime.fromtimestamp(int(tv), tz=UTC).date().isoformat()
                    break
                except Exception:
                    log.debug("invalid toutiao timestamp", exc_info=True)
        if not pub and isinstance(disp.get("info"), dict):
            pub = disp["info"].get("time_text") or disp["info"].get("publish_time")

        items.append(
            {
                "title": title[:220],
                "url": url,
                "snippet": summary[:450],
                "published": pub,
                "thumbnail": thumb,
                "author": d.get("source") or d.get("media_name"),
            }
        )
        if len(items) >= limit:
            break
    return items


class ToutiaoProvider(SearchProvider):
    name = "toutiao"
    vertical = "web"
    min_interval = 0.15

    def __init__(self, timeout: float = 5.5):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        # Best suited for Chinese / mixed queries
        if pq.lang and pq.lang != "zh" and not re.search(r"[\u4e00-\u9fff]", pq.search_query):
            return []
        q = web_query(pq.search_query, max_words=8)
        if pq.include_domains and len(pq.include_domains) <= 2:
            q = f"{q} {' '.join(d.replace('www.', '') for d in pq.include_domains)}"
        ck = "tt:v2:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        cached = cache_get(ck)
        if isinstance(cached, list):
            items = cached
        else:
            await self.throttle_async()
            try:
                # Warm stateless client (rejects Set-Cookie) ensures Toutiao serves SSR JSON without TLS cold-start
                hc = await get_stateless_client()
                r = await hc.get(
                    "https://so.toutiao.com/search",
                    params={"dvpf": "pc", "source": "input", "keyword": q},
                    headers={
                        "User-Agent": _CHROME_UA,
                        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                        "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
                    },
                    timeout=self.timeout,
                )
                if r.status_code != 200 or not r.text:
                    return []
                items = _extract_toutiao_items(r.text, max(limit, 12))
            except Exception as e:  # noqa: BLE001
                log.debug("toutiao search failed for %r: %s", q, e)
                return []
            if items:
                cache_set(ck, items, 1800)

        hits: list[SearchHit] = []
        n = max(len(items), 1)
        for i, it in enumerate(items[:limit]):
            extra = {}
            media = None
            if it.get("thumbnail"):
                extra["thumbnail"] = it["thumbnail"]
                media = {"images": [{"url": it["thumbnail"], "alt": it["title"], "type": "cover"}]}
            hits.append(
                SearchHit(
                    url=it["url"],
                    title=it["title"],
                    snippet=it.get("snippet") or "",
                    source="toutiao",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    published_date=to_iso_date(it.get("published")),
                    category=guess_category(it["url"], it["title"], it.get("snippet") or ""),
                    lang="zh",
                    author=it.get("author"),
                    media=media,
                    extra=extra,
                )
            )
        if hits:
            log.info("toutiao: %d hits for %r", len(hits), q)
        return hits

    async def health(self) -> bool:
        try:
            r = await (await get_client()).get("https://so.toutiao.com/", timeout=3.0)
            return r.status_code < 500
        except Exception:
            return False
