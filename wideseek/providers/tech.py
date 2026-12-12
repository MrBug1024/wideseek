"""Free direct vertical providers: StackExchange API, CSDN Search API, and Google News RSS."""
from __future__ import annotations

import hashlib
import logging
import re
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote

from ..cache import cache_get, cache_set
from ..http import fetch_json, fetch_text
from ..keywords import content_terms, english_variant, web_query
from ..models import ParsedQuery, SearchHit
from ..utils import strip_html, url_domain
from .base import SearchProvider, to_iso_date
from .news_redirect import resolve_items

log = logging.getLogger("wideseek.providers.tech")

_CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)


class StackExchangeProvider(SearchProvider):
    """Official Stack Overflow search via StackExchange API v2.3 (free, structured JSON)."""

    name = "stackoverflow"
    vertical = "code"

    def __init__(self, timeout: float = 7.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            q = content_terms(cand, 5)
            if q and len(q) >= 3:
                break
        if not q:
            return []
        ck = "soapi:v1:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        data = await fetch_json(
            "https://api.stackexchange.com/2.3/search/advanced",
            params={
                "order": "desc",
                "sort": "relevance",
                "q": q,
                "site": "stackoverflow",
                "pagesize": min(limit, 10),
            },
            timeout=self.timeout,
            retries=0,
            cache_key=ck,
            cache_ttl=3600,
        )
        items = (data or {}).get("items") or []
        hits: list[SearchHit] = []
        n = max(len(items), 1)
        for i, it in enumerate(items[:limit]):
            url = it.get("link") or ""
            title = strip_html(it.get("title") or "")
            if not url or not title:
                continue
            tags = ", ".join(it.get("tags") or [])
            ans_cnt = it.get("answer_count") or 0
            sc = it.get("score") or 0
            answered = "Accepted" if it.get("is_answered") else f"{ans_cnt} answers"
            hits.append(
                SearchHit(
                    url=url,
                    title=title,
                    snippet=f"Stack Overflow ({sc} votes, {answered}) · Tags: {tags}",
                    source="stackoverflow",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    category="qa",
                    lang="en",
                    extra={"points": sc, "comments": ans_cnt, "topics": it.get("tags") or []},
                )
            )
        if hits:
            log.info("stackoverflow: %d hits for %r", len(hits), q)
        return hits


class CsdnProvider(SearchProvider):
    """Chinese technical blogs/tutorials via CSDN's public search JSON API."""

    name = "csdn"
    vertical = "code"

    def __init__(self, timeout: float = 7.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        if pq.lang and pq.lang != "zh" and not re.search(r"[\u4e00-\u9fff]", pq.search_query):
            return []
        q = web_query(pq.search_query, max_words=6)
        if not q:
            return []
        ck = "csdn:v1:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        data = await fetch_json(
            "https://so.csdn.net/api/v3/search",
            params={"q": q, "t": "blog", "p": 1, "platform": "pc"},
            headers={"User-Agent": _CHROME_UA, "Referer": "https://so.csdn.net/"},
            timeout=self.timeout,
            retries=0,
            cache_key=ck,
            cache_ttl=3600,
        )
        rows = (data or {}).get("result_vos") or []
        hits: list[SearchHit] = []
        n = max(len(rows), 1)
        for i, r in enumerate(rows):
            if not isinstance(r, dict):
                continue
            url = (r.get("url") or r.get("url_location") or "").strip()
            if "?" in url and "blog.csdn.net" in url:
                url = url.split("?", 1)[0]
            title = strip_html(r.get("title") or "")
            if not url.startswith("http") or not title:
                continue
            digest = strip_html(r.get("digest") or r.get("description") or "")
            hits.append(
                SearchHit(
                    url=url,
                    title=title[:220],
                    snippet=digest[:400],
                    source="csdn",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    published_date=to_iso_date(r.get("create_time_str") or r.get("create_time")),
                    category="blog",
                    lang="zh",
                    author=r.get("nickname") or r.get("author"),
                )
            )
            if len(hits) >= limit:
                break
        if hits:
            log.info("csdn: %d hits for %r", len(hits), q)
        return hits


class GoogleNewsProvider(SearchProvider):
    """Google News RSS search (zero-cost XML feed, great for fresh news & global coverage)."""

    name = "google_news"
    vertical = "news"

    def __init__(self, timeout: float = 7.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        started = time.monotonic()
        q = web_query(pq.search_query, max_words=6)
        if not q:
            return []
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", q))
        hl, gl, ceid = ("zh-CN", "CN", "CN:zh-Hans") if has_cjk else ("en-US", "US", "US:en")
        ck = f"gnews:v2:{hl}:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        cached = cache_get(ck)
        if isinstance(cached, list):
            items = cached
        else:
            url = f"https://news.google.com/rss/search?q={quote(q)}&hl={hl}&gl={gl}&ceid={ceid}"
            xml_txt = await fetch_text(url, headers={"User-Agent": _CHROME_UA}, timeout=self.timeout)
            if not xml_txt:
                return []
            items = []
            try:
                root = ET.fromstring(xml_txt)
                for it in root.findall(".//item")[: limit * 2]:
                    t = strip_html(it.findtext("title") or "").strip()
                    link = (it.findtext("link") or "").strip()
                    desc = strip_html(it.findtext("description") or "").strip()
                    pub = (it.findtext("pubDate") or "").strip()
                    src_el = it.find("source")
                    src_name = src_el.text.strip() if (src_el is not None and src_el.text) else None
                    if t and link.startswith("http"):
                        items.append({
                            "title": t, "url": link, "snippet": desc, "published": pub, "author": src_name,
                            "publisher_domain": url_domain(src_el.get("url") or "") if src_el is not None else "",
                        })
            except Exception as e:  # noqa: BLE001
                log.debug("google_news xml parse failed: %s", e)
                return []
            if items:
                cache_set(ck, items, 900)

        items = items[:limit]
        await resolve_items(items, self.timeout - (time.monotonic() - started))
        hits: list[SearchHit] = []
        n = max(len(items), 1)
        for i, it in enumerate(items[:limit]):
            hits.append(
                SearchHit(
                    url=it["url"],
                    title=it["title"][:220],
                    snippet=it.get("snippet") or it["title"],
                    source="google_news",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    published_date=to_iso_date(it.get("published")),
                    category="news",
                    lang="zh" if has_cjk else "en",
                    author=it.get("author"),
                    extra={k: it[k] for k in ("redirect_from", "unresolved_publisher") if it.get(k)},
                )
            )
        if hits:
            log.info("google_news: %d hits for %r", len(hits), q)
        return hits
