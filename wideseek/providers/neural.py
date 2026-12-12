"""Neural provider: hybrid (dense + BM25) search over our own Qdrant index."""
from __future__ import annotations

import datetime as dt
import logging
from typing import Any

from ..models import ParsedQuery, SearchHit
from .base import SearchProvider

log = logging.getLogger("wideseek.providers.neural")


class NeuralProvider(SearchProvider):
    name = "neural"
    vertical = "neural"

    def __init__(self, store=None):
        self._store = store

    @property
    def store(self):
        if self._store is None:
            from ..indexing.store import VectorStore

            self._store = VectorStore.get()
        return self._store

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        from ..indexing.store import to_hit

        flt_kw: dict[str, Any] = {}
        # A guessed query label is a ranking hint across indexed document types.
        if pq.explicit_category and pq.category and pq.category != "general":
            flt_kw["category"] = pq.category
        if pq.include_domains:
            flt_kw["include_domains"] = pq.include_domains
        if pq.exclude_domains:
            flt_kw["exclude_domains"] = pq.exclude_domains
        if pq.start_date:
            flt_kw["start_ts"] = int(dt.datetime.combine(pq.start_date, dt.time(), tzinfo=dt.UTC).timestamp())
        if pq.end_date:
            flt_kw["end_ts"] = int(dt.datetime.combine(pq.end_date, dt.time(), tzinfo=dt.UTC).timestamp())
        queries = list(dict.fromkeys([pq.search_query] + list(pq.neural_queries or [])))[:3]
        aggregated: dict[str, SearchHit] = {}
        for q in queries:
            try:
                rows = await self.store.search_pages(q, limit * 2, **flt_kw)
            except Exception as e:  # noqa: BLE001
                log.warning("neural search failed: %s", e)
                continue
            for pl, score in rows:
                u = pl.get("norm_url")
                if u in aggregated:
                    aggregated[u].score = max(aggregated[u].score, score)
                    continue
                h = to_hit(pl, score, rank=len(aggregated))
                aggregated[u] = h
        hits = sorted(aggregated.values(), key=lambda h: -h.score)[:limit]
        is_hybrid = getattr(self.store, "vector_mode", "bm25_sparse") == "hybrid"
        mx = max((h.score for h in hits), default=1.0) or 1.0
        for i, h in enumerate(hits):
            h.rank = i
            if is_hybrid:
                h.score = min(1.0, h.score * 2.0)
            else:
                h.score = min(1.0, 0.6 * min(1.0, h.score) + 0.4 * (h.score / mx))
        log.info("neural: %d hits for %r", len(hits), pq.search_query)
        return hits

    async def health(self) -> bool:
        try:
            return self.store.stats().get("pages", 0) >= 0
        except Exception:
            return False
