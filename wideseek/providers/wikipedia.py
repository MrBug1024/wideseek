"""Wikipedia official MediaWiki Search API provider (zh + en, zero cost, reliable JSON)."""
from __future__ import annotations

import hashlib
import logging
import re
from urllib.parse import quote

from ..http import fetch_json
from ..keywords import web_query
from ..models import ParsedQuery, SearchHit
from ..utils import strip_html
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.wikipedia")

_WIKI_UA = "WideSeekBot/0.4 (https://github.com/wideseek; contact@wideseek.local)"


class WikipediaProvider(SearchProvider):
    name = "wikipedia"
    vertical = "encyclopedia"

    def __init__(self, timeout: float = 6.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", pq.search_query))
        lang = "zh" if (pq.lang == "zh" or has_cjk) else "en"
        q = web_query(pq.search_query, max_words=6)
        if not q:
            return []
        ck = f"wiki:{lang}:" + hashlib.md5(f"{q}:{limit}".encode("utf-8")).hexdigest()
        data = await fetch_json(
            f"https://{lang}.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": q,
                "srlimit": min(limit, 8),
                "format": "json",
                "utf8": 1,
            },
            headers={"User-Agent": _WIKI_UA, "Accept": "application/json"},
            timeout=self.timeout,
            retries=1,
            cache_key=ck,
            cache_ttl=3600 * 6,
        )
        from ..retrieval.quality import extract_query_anchors

        rows = ((data or {}).get("query") or {}).get("search") or []
        spec = extract_query_anchors(pq)
        hits: list[SearchHit] = []
        n = max(len(rows), 1)
        for i, r in enumerate(rows):
            title = (r.get("title") or "").strip()
            if not title:
                continue
            snippet = strip_html(r.get("snippet") or "")
            # Reject loose OR-matched unrelated Wikipedia entries (e.g. matching only a city name like "贵阳")
            if spec.distinctive_terms:
                blob = f"{title} {snippet}".lower()
                if not any(d in blob for d in spec.distinctive_terms):
                    continue
            url = f"https://{lang}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
            hits.append(
                SearchHit(
                    url=url,
                    title=f"{title} - 维基百科" if lang == "zh" else f"{title} - Wikipedia",
                    snippet=snippet[:400],
                    source="wikipedia",
                    score=1.0 - i / (n + 1),
                    rank=len(hits),
                    published_date=to_iso_date(r.get("timestamp")),
                    category="encyclopedia",
                    lang=lang,
                )
            )
        if hits:
            log.info("wikipedia(%s): %d hits for %r", lang, len(hits), q)
        return hits
