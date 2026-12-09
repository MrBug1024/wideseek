"""Semantic Scholar and OpenAlex providers (free scholarly APIs, keys optional)."""
from __future__ import annotations

import logging
import math
from datetime import date

from ..http import fetch_json
from ..models import ParsedQuery, SearchHit
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.scholar")


def _as_date(value: object) -> date | None:
    if isinstance(value, date):
        return value
    if isinstance(value, str) and value:
        try:
            return date.fromisoformat(value[:10])
        except ValueError:
            return None
    return None


def _cite_boost(c: int) -> float:
    return min(1.0, math.log10(1 + c) / 5.0)


class SemanticScholarProvider(SearchProvider):
    name = "semantic_scholar"
    vertical = "academic"
    min_interval = 0.5

    def __init__(self, api_key: str | None = None, timeout: float = 10.0):
        self.api_key = api_key
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        from ..keywords import is_chinese

        await self.throttle_async()
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        q = pq.search_query[:300]
        if is_chinese(q):
            for cand in pq.neural_queries or []:
                if cand and not is_chinese(cand):
                    q = cand[:300]
                    break
        data = await fetch_json(
            "https://api.semanticscholar.org/graph/v1/paper/search",
            params={
                "query": q,
                "limit": min(limit, 20),
                "fields": "title,abstract,url,year,authors,citationCount,externalIds,openAccessPdf,publicationDate,venue",
            },
            headers=headers,
            timeout=self.timeout,
            retries=0,
            cache_key=f"s2:{q}:{limit}",
            cache_ttl=3600,
        )
        if not data or not data.get("data"):
            return []
        hits: list[SearchHit] = []
        for i, p in enumerate(data["data"][:limit]):
            cites = p.get("citationCount") or 0
            authors = [a.get("name") for a in (p.get("authors") or []) if a.get("name")]
            ext = p.get("externalIds") or {}
            pdf = (p.get("openAccessPdf") or {}).get("url")
            url = p.get("url") or f"https://www.semanticscholar.org/paper/{p.get('paperId')}"
            hits.append(
                SearchHit(
                    url=url,
                    title=p.get("title") or "",
                    snippet=(p.get("abstract") or "")[:600] or f"Cited by {cites}",
                    source="semantic_scholar",
                    score=max(0.0, 0.7 * (1 - i / max(len(data["data"]), 1)) + 0.3 * _cite_boost(cites)),
                    rank=i,
                    published_date=_as_date(
                        to_iso_date(p.get("publicationDate"))
                        or (None if not p.get("year") else f"{p['year']}-01-01")
                    ),
                    category="research paper",
                    author=", ".join(authors[:8]) or None,
                    extra={"citations": cites, "doi": ext.get("DOI"), "arxiv_id": ext.get("ArXiv"), "pdf_url": pdf, "venue": p.get("venue"), "paper_id": p.get("paperId")},
                )
            )
        log.info("semantic_scholar: %d hits", len(hits))
        return hits


class OpenAlexProvider(SearchProvider):
    name = "openalex"
    vertical = "academic"

    def __init__(self, mailto: str | None = None, timeout: float = 10.0):
        self.mailto = mailto
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        from ..keywords import english_part

        q = ""
        from ..keywords import is_chinese

        for cand in [pq.search_query] + list(pq.neural_queries or []):
            phrase, terms = english_part(cand)
            if len(phrase.split()) >= 3 and not is_chinese(cand):
                q = f'"{phrase}"'  # exact phrase (title-like)
            elif terms:
                q = terms
            if q:
                break
        if not q:
            return []  # OpenAlex full-text search is weak for Chinese; needs an English variant (LLM)
        params = {
            "search": q,
            "per-page": min(limit, 20),
            "sort": "relevance_score:desc",
            "select": "id,doi,title,publication_year,cited_by_count,primary_location,best_oa_location,locations,authorships,abstract_inverted_index,publication_date,type,ids",
        }
        if self.mailto:
            params["mailto"] = self.mailto
        data = await fetch_json(
            "https://api.openalex.org/works",
            params=params,
            timeout=self.timeout,
            cache_key=f"oa:{q}:{limit}",
            cache_ttl=3600,
        )
        if not data or not data.get("results"):
            return []
        hits: list[SearchHit] = []
        for i, w in enumerate(data["results"][:limit]):
            landing, pdf = best_location_urls(w)
            landing = landing or w.get("doi") or w.get("id")
            authors = [a.get("author", {}).get("display_name") for a in (w.get("authorships") or []) if a.get("author")]
            cites = w.get("cited_by_count") or 0
            inv = w.get("abstract_inverted_index")
            abstract = reconstruct_abstract(inv) if inv else ""
            hits.append(
                SearchHit(
                    url=landing or w.get("id"),
                    title=w.get("title") or "",
                    snippet=abstract[:600] or f"Cited by {cites}",
                    source="openalex",
                    score=max(0.0, 0.7 * (1 - i / max(len(data["results"]), 1)) + 0.3 * _cite_boost(cites)),
                    rank=i,
                    published_date=to_iso_date(w.get("publication_date")),
                    category="research paper",
                    author=", ".join(a for a in authors if a)[:200] or None,
                    extra={"citations": cites, "doi": w.get("doi"), "pdf_url": pdf, "venue": ((w.get("primary_location") or {}).get("source") or {}).get("display_name"), "type": w.get("type")},
                )
            )
        log.info("openalex: %d hits", len(hits))
        return hits


def best_location_urls(w: dict) -> tuple[str | None, str | None]:
    """Pick the most useful landing URL (arXiv > publisher page > DOI) and an open-access PDF if any."""
    locs = [l for l in ([w.get("best_oa_location"), w.get("primary_location")] + list(w.get("locations") or [])) if isinstance(l, dict)]
    arxiv = (w.get("ids") or {}).get("arxiv")
    if arxiv:
        if arxiv.startswith("http"):
            return arxiv, arxiv.replace("/abs/", "/pdf/")
        return f"https://arxiv.org/abs/{arxiv}", f"https://arxiv.org/pdf/{arxiv}"
    pdf = next((l.get("pdf_url") for l in locs if l.get("pdf_url")), None)
    for l in locs:
        u = l.get("landing_page_url")
        if u and "doi.org" not in u and "api.crossref.org" not in u and u.startswith("http"):
            return u, pdf
    return (w.get("doi") or w.get("id")), pdf


def reconstruct_abstract(inv: dict) -> str:
    pos = {}
    for word, idxs in inv.items():
        for i in idxs:
            pos[int(i)] = word
    return " ".join(pos[i] for i in sorted(pos))
