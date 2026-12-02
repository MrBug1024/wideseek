"""Hacker News provider via the free Algolia search API."""
from __future__ import annotations

import logging
import math

from ..http import fetch_json
from ..models import ParsedQuery, SearchHit
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.hackernews")


class HackerNewsProvider(SearchProvider):
    name = "hackernews"
    vertical = "social"

    def __init__(self, timeout: float = 8.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        from ..keywords import content_terms, english_variant

        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            q = content_terms(cand, 4)
            if q:
                break
        if not q:
            return []  # HN search is English-only; Chinese queries use LLM English expansions when available
        params = {"query": q, "hitsPerPage": min(limit, 20), "tags": "story"}
        if pq.start_date:
            import datetime as dt

            params["numericFilters"] = f"created_at_i>{int(dt.datetime.combine(pq.start_date, dt.time()).timestamp())}"
        data = await fetch_json(
            "https://hn.algolia.com/api/v1/search",
            params=params,
            timeout=self.timeout,
            cache_key=f"hn:{q}:{limit}",
            cache_ttl=1800,
        )
        if not data or not data.get("hits"):
            return []
        hits: list[SearchHit] = []
        social_intent = "social" in (pq.verticals or [])
        for i, h in enumerate(data["hits"][:limit]):
            linked = h.get("url")
            hn_url = f"https://news.ycombinator.com/item?id={h.get('objectID')}"
            # for discussion-style queries the HN thread itself is the result; otherwise the linked article
            url = hn_url if (social_intent or not linked) else (linked or hn_url)
            points = h.get("points") or 0
            comments = h.get("num_comments") or 0
            pop = math.log10(1 + points) / 5.0
            score = max(0.0, 0.7 * (1 - i / max(limit, 1)) + 0.3 * min(pop, 1.0))
            hits.append(
                SearchHit(
                    url=url,
                    title=h.get("title") or "",
                    snippet=(h.get("story_text") or "")[:400] or f"HN discussion with {points} points and {comments} comments",
                    source="hackernews",
                    score=score,
                    rank=i,
                    published_date=to_iso_date(h.get("created_at")),
                    category="social",
                    author=h.get("author"),
                    extra={"points": points, "comments": comments, "hn_id": h.get("objectID"), "hn_url": hn_url, "linked_url": linked},
                )
            )
        log.info("hackernews: %d hits", len(hits))
        return hits
