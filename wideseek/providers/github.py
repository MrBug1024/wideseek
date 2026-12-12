"""GitHub repository search provider (free API; optional token raises the rate limit)."""
from __future__ import annotations

import logging
import math

from ..http import fetch_json
from ..keywords import to_keyword_query
from ..models import ParsedQuery, SearchHit
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.github")


class GithubProvider(SearchProvider):
    name = "github"
    vertical = "code"

    def __init__(self, token: str | None = None, timeout: float = 8.0):
        self.token = token
        self.timeout = timeout
        self._headers = {"Accept": "application/vnd.github+json"}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        from ..keywords import content_terms, english_variant

        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            q = content_terms(cand, 3) or to_keyword_query(cand, 3)
            if q:
                break
        if not q:
            return []
        params = {"q": q, "per_page": min(limit, 15)}
        if pq.want_repos or pq.category == "github":
            # A single literal project identifier is a name lookup, not a popularity contest.
            literal = content_terms(pq.original)
            if literal and len(literal.split()) == 1:
                params["q"] = f"{literal} in:name"
        else:
            params.update(sort="stars", order="desc")
        data = await fetch_json(
            "https://api.github.com/search/repositories",
            params=params,
            headers=self._headers,
            timeout=self.timeout,
            cache_key=f"gh:v2:{params['q']}:{params.get('sort', 'best')}:{limit}",
            cache_ttl=3600,
        )
        if not data or not data.get("items"):
            return []
        hits: list[SearchHit] = []
        items = data["items"]
        for i, it in enumerate(items):
            stars = it.get("stargazers_count") or 0
            # blend rank with popularity so a hugely popular repo is not buried by keyword order
            pop = math.log10(1 + stars) / 6.0
            score = max(0.0, 0.7 * (1 - i / max(len(items), 1)) + 0.3 * min(pop, 1.0))
            hits.append(
                SearchHit(
                    url=it.get("html_url") or it.get("url"),
                    title=it.get("full_name") or it.get("name") or "",
                    snippet=(it.get("description") or "")[:500],
                    source="github",
                    score=score,
                    rank=i,
                    published_date=to_iso_date(it.get("created_at")),
                    category="github",
                    author=(it.get("owner") or {}).get("login"),
                    extra={
                        "stars": stars,
                        "forks": it.get("forks_count"),
                        "language": it.get("language"),
                        "topics": it.get("topics") or [],
                        "pushed_at": it.get("pushed_at"),
                        "homepage": it.get("homepage"),
                        "license": (it.get("license") or {}).get("spdx_id"),
                    },
                )
            )
        log.info("github: %d hits for %r", len(hits), q)
        return hits
