"""arXiv API provider (free, no key)."""
from __future__ import annotations

import logging
import re
import xml.etree.ElementTree as ET
from datetime import date

from ..http import fetch_text
from ..models import ParsedQuery, SearchHit
from .base import SearchProvider

log = logging.getLogger("wideseek.providers.arxiv")
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def build_query(query: str, max_terms: int = 5) -> str:
    """arXiv API query: exact phrase for title-like queries (>= 2 words), ANDed keywords otherwise."""
    from ..keywords import english_part, is_chinese

    phrase, terms = english_part(query)
    if not terms:
        return ""
    # exact-phrase search only for Latin-only (title-like) queries; mixed zh/en queries use ANDed keywords
    if len(phrase.split()) >= 2 and not is_chinese(query):
        return f"all:%22{phrase.replace(' ', '+')}%22"
    return "+AND+".join(f"all:{t}" for t in terms.split()[:max_terms])


class ArxivProvider(SearchProvider):
    name = "arxiv"
    vertical = "academic"
    min_interval = 1.0  # arXiv asks for >= 3s between bulk calls; sporadic use is fine with 1s

    def __init__(self, timeout: float = 10.0):
        self.timeout = timeout

    async def _entries(self, q: str, limit: int):
        params = f"search_query={q}&start=0&max_results={min(limit, 25)}&sortBy=relevance&sortOrder=descending"
        xml = await fetch_text("https://export.arxiv.org/api/query?" + params, headers={"Accept": "application/atom+xml"}, timeout=self.timeout)
        if not xml:
            return None
        try:
            root = ET.fromstring(xml)
        except ET.ParseError:
            log.warning("arxiv: bad xml")
            return None
        return root.findall("a:entry", NS)

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        from ..keywords import content_terms

        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []):
            q = build_query(cand)
            if q:
                break
        if not q:
            return []  # no English terms (Chinese-only query without an LLM translation)
        await self.throttle_async()
        entries = await self._entries(q, limit)
        if not entries and "%22" in q:
            # exact-phrase miss (e.g. "OpenAI GPT-4 Technical Report" vs the real title): retry with ANDed keywords
            kws = content_terms(pq.search_query, 4)
            if kws:
                q = "+AND+".join(f"all:{t}" for t in kws.split())
                entries = await self._entries(q, limit)
        if not entries:
            return []
        hits: list[SearchHit] = []
        for i, e in enumerate(entries):
            url = (e.findtext("a:id", default="", namespaces=NS) or "").strip()
            title = re.sub(r"\s+", " ", e.findtext("a:title", default="", namespaces=NS) or "").strip()
            summary = re.sub(r"\s+", " ", e.findtext("a:summary", default="", namespaces=NS) or "").strip()
            published = e.findtext("a:published", default="", namespaces=NS)
            authors = [a.findtext("a:name", default="", namespaces=NS) for a in e.findall("a:author", NS)]
            pdf = ""
            for l in e.findall("a:link", NS):
                if l.get("title") == "pdf":
                    pdf = l.get("href", "")
            cats = [c.get("term") for c in e.findall("a:category", NS) if c.get("term")]
            doi = e.findtext("arxiv:doi", default="", namespaces=NS)
            journal = e.findtext("arxiv:journal_ref", default="", namespaces=NS)
            hits.append(
                SearchHit(
                    url=url,
                    title=title,
                    snippet=summary[:600],
                    source="arxiv",
                    score=1.0 - 0.04 * i,
                    rank=i,
                    published_date=parse_iso_date(published),
                    category="research paper",
                    lang="en",
                    author=", ".join(a for a in authors if a)[:200] or None,
                    extra={"pdf_url": pdf, "arxiv_categories": cats, "doi": doi or None, "journal": journal or None, "authors": authors[:10]},
                )
            )
        log.info("arxiv: %d hits for %s", len(hits), q)
        return hits


def parse_iso_date(s: str):
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None
