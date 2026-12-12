"""Qdrant-backed vector/lexical store: BM25 sparse by default + optional remote dense hybrid RRF.

Zero local AI models: runs out-of-the-box with Qdrant embedded mode and bilingual
BM25 sparse vectors, and seamlessly upgrades to hybrid (remote dense + BM25 RRF)
when ``WIDESEEK_EMBEDDING_MODEL`` is configured on the remote AI server.
"""
from __future__ import annotations

import asyncio
import atexit
import datetime as dt
import logging
import threading
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient, models
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue, Range, SparseVector

from ..config import get_settings
from ..extraction.chunker import chunk_text
from ..models import SearchHit
from ..utils import normalize_url, now_ts, stable_uuid, url_domain
from .embedder import BM25SparseEncoder, RemoteEmbedder

log = logging.getLogger("wideseek.store")

PAGES = "pages"
CHUNKS = "chunks"


@dataclass
class PageDoc:
    url: str
    title: str
    text: str
    summary: str = ""
    lang: str | None = None
    category: str | None = None
    published_date: str | None = None
    author: str | None = None
    source: str = ""
    extra: dict = field(default_factory=dict)
    chunks: list[str] = field(default_factory=list)
    fetched_at: int = field(default_factory=now_ts)
    image: str | None = None


class VectorStore:
    _inst: VectorStore | None = None
    _lock = threading.Lock()

    def __init__(self, url: str | None = None, api_key: str | None = None):
        s = get_settings()
        eff_url = url or s.qdrant_url
        eff_key = api_key or s.qdrant_api_key
        if eff_url:
            self.client = QdrantClient(url=eff_url, api_key=eff_key, timeout=30)
            self.mode = "server"
        else:
            self.client = QdrantClient(path=str(s.qdrant_path))
            self.mode = "local"
        self.dense: RemoteEmbedder | None = RemoteEmbedder.get()
        self.bm25 = BM25SparseEncoder(s.data_dir / "bm25_stats.json")
        self._closed = False
        self._ensure_collections()
        atexit.register(self.close)

    def close(self) -> None:
        if getattr(self, "_closed", True):
            return
        self._closed = True
        try:
            self.client.close()
        except Exception:
            log.debug("closing the vector store client failed", exc_info=True)

    @classmethod
    def get(cls) -> VectorStore:
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = VectorStore()
        return cls._inst

    @property
    def vector_mode(self) -> str:
        return "hybrid" if self.dense is not None else "bm25_sparse"

    # ------------------------------------------------------------------ schema & migration
    def _collection_dense_dim(self, name: str) -> int | None:
        info = self.client.get_collection(name)
        vecs = info.config.params.vectors
        if isinstance(vecs, dict):
            dense = vecs.get("dense")
            if dense is not None:
                return int(dense.size)
            return None
        if vecs is not None:
            return int(vecs.size)
        return None

    def _schema_matches(self, name: str) -> bool:
        try:
            existing_dim = self._collection_dense_dim(name)
        except Exception:
            return False
        want_dim = self.dense.dim if self.dense is not None else None
        return existing_dim == want_dim

    def _scroll_all_pages(self) -> list[PageDoc]:
        """Read existing page payloads before a collection schema migration (e.g. legacy local-dense -> sparse)."""
        docs: list[PageDoc] = []
        if not self.client.collection_exists(PAGES):
            return docs
        s = get_settings()
        offset = None
        while True:
            pts, offset = self.client.scroll(
                PAGES,
                limit=100,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in pts:
                pl = p.payload or {}
                url = pl.get("url") or ""
                text = pl.get("text") or ""
                if not url or not text:
                    continue
                docs.append(
                    PageDoc(
                        url=url,
                        title=pl.get("title") or url,
                        text=text,
                        summary=pl.get("summary") or text[: s.page_embed_chars],
                        lang=pl.get("lang"),
                        category=pl.get("category") or "general",
                        published_date=pl.get("published"),
                        author=pl.get("author"),
                        source=pl.get("source") or "migrated",
                        extra=pl.get("extra") or {},
                        chunks=chunk_text(text, s.chunk_size, s.chunk_overlap),
                        fetched_at=int(pl.get("fetched_at") or now_ts()),
                        image=pl.get("image"),
                    )
                )
            if offset is None:
                break
        return docs

    def _create_collection(self, name: str) -> None:
        vectors_cfg = (
            {"dense": models.VectorParams(size=self.dense.dim, distance=models.Distance.COSINE)}
            if self.dense is not None
            else {}
        )
        log.info("creating collection %s (vector_mode=%s)", name, self.vector_mode)
        self.client.create_collection(
            collection_name=name,
            vectors_config=vectors_cfg,
            sparse_vectors_config={"bm25": models.SparseVectorParams(index=models.SparseIndexParams(on_disk=False))},
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=128, full_scan_threshold=20_000),
            optimizers_config=models.OptimizersConfigDiff(indexing_threshold=10_000),
        )
        if self.mode == "server":
            for field_name, field_schema in (
                ("url", models.PayloadSchemaType.KEYWORD),
                ("norm_url", models.PayloadSchemaType.KEYWORD),
                ("site", models.PayloadSchemaType.KEYWORD),
                ("category", models.PayloadSchemaType.KEYWORD),
                ("lang", models.PayloadSchemaType.KEYWORD),
                ("published_date", models.PayloadSchemaType.INTEGER),
                ("page_id", models.PayloadSchemaType.KEYWORD),
            ):
                self.client.create_payload_index(name, field_name=field_name, field_schema=field_schema)

    def _ensure_collections(self) -> None:
        pages_exists = self.client.collection_exists(PAGES)
        chunks_exists = self.client.collection_exists(CHUNKS)
        if pages_exists and chunks_exists and self._schema_matches(PAGES) and self._schema_matches(CHUNKS):
            return
        preserved: list[PageDoc] = []
        if pages_exists and (not self._schema_matches(PAGES) or not chunks_exists or not self._schema_matches(CHUNKS)):
            log.info("migrating Qdrant collections to vector_mode=%s (preserving indexed pages)...", self.vector_mode)
            try:
                preserved = self._scroll_all_pages()
            except Exception as e:  # noqa: BLE001
                log.warning("could not read legacy pages during migration: %s", e)
            for name in (PAGES, CHUNKS):
                if self.client.collection_exists(name):
                    self.client.delete_collection(name)
        for name in (PAGES, CHUNKS):
            if not self.client.collection_exists(name):
                self._create_collection(name)
        if preserved:
            for i in range(0, len(preserved), 32):
                self._upsert_pages_sync(preserved[i : i + 32], update_bm25_stats=False)
            log.info("migrated %d indexed pages to %s schema", len(preserved), self.vector_mode)

    # ------------------------------------------------------------------ writes
    async def upsert_pages(self, docs: list[PageDoc]) -> int:
        if not docs:
            return 0
        await asyncio.to_thread(self._upsert_pages_sync, docs)
        return len(docs)

    def _upsert_pages_sync(self, docs: list[PageDoc], *, update_bm25_stats: bool = True) -> None:
        s = get_settings()
        page_texts = [f"{d.title}\n{d.summary or d.text[: s.page_embed_chars]}" for d in docs]
        chunk_texts = [c for d in docs for c in (d.chunks or [d.text[: s.chunk_size]])]
        sparse_pages = self.bm25.encode(page_texts)
        sparse_chunks = self.bm25.encode(chunk_texts) if chunk_texts else []
        dense_pages = self.dense.embed_documents(page_texts) if self.dense is not None else None
        dense_chunks = (
            self.dense.embed_documents(chunk_texts) if (self.dense is not None and chunk_texts) else None
        )
        page_points, chunk_points = [], []
        ci = 0
        for idx, (d, sp) in enumerate(zip(docs, sparse_pages, strict=True)):
            pid = stable_uuid("page", d.url)
            ts = now_ts()
            published_ts = None
            if d.published_date:
                try:
                    published_ts = int(
                        dt.datetime.fromisoformat(str(d.published_date)[:10])
                        .replace(tzinfo=dt.UTC)
                        .timestamp()
                    )
                except Exception:
                    published_ts = None
            payload = {
                "page_id": pid,
                "url": d.url,
                "norm_url": normalize_url(d.url),
                "site": url_domain(d.url),
                "title": d.title,
                "text": d.text,
                "summary": d.summary or d.text[: s.page_embed_chars],
                "lang": d.lang,
                "category": d.category or "general",
                "published_date": published_ts,
                "published": d.published_date,
                "author": d.author,
                "source": d.source,
                "extra": d.extra,
                "n_chunks": len(d.chunks or []),
                "fetched_at": d.fetched_at,
                "indexed_at": ts,
                "image": d.image,
            }
            pvec: dict = {"bm25": sp}
            if dense_pages is not None:
                pvec["dense"] = dense_pages[idx].tolist()
            page_points.append(models.PointStruct(id=pid, vector=pvec, payload=payload))

            chunks = d.chunks or [d.text[: s.chunk_size]]
            for j, c in enumerate(chunks):
                cvec: dict = {"bm25": sparse_chunks[ci]}
                if dense_chunks is not None:
                    cvec["dense"] = dense_chunks[ci].tolist()
                chunk_points.append(
                    models.PointStruct(
                        id=stable_uuid("chunk", d.url, str(j)),
                        vector=cvec,
                        payload={
                            "page_id": pid,
                            "url": d.url,
                            "norm_url": payload["norm_url"],
                            "site": payload["site"],
                            "chunk_index": j,
                            "page_title": d.title,
                            "text": c,
                            "category": payload["category"],
                            "lang": d.lang,
                            "published_date": published_ts,
                        },
                    )
                )
                ci += 1
        self.client.upsert(PAGES, points=page_points, wait=True)
        if chunk_points:
            self.client.upsert(CHUNKS, points=chunk_points, wait=True)
        if update_bm25_stats:
            self.bm25.update(chunk_texts)
            self.bm25.save()
        log.info("indexed %d pages / %d chunks (%s)", len(docs), len(chunk_points), self.vector_mode)

    async def delete_pages(self, urls: list[str]) -> int:
        n = 0
        for u in urls:
            await asyncio.to_thread(
                self.client.delete,
                PAGES,
                points_selector=models.PointIdsList(points=[stable_uuid("page", u)]),
                wait=True,
            )
            await asyncio.to_thread(
                self.client.delete,
                CHUNKS,
                points_selector=models.FilterSelector(
                    filter=Filter(must=[FieldCondition(key="norm_url", match=MatchValue(value=normalize_url(u)))])
                ),
                wait=True,
            )
            n += 1
        return n

    def get_page(self, url: str) -> dict | None:
        pid = stable_uuid("page", url)
        try:
            pts = self.client.retrieve(PAGES, ids=[pid], with_payload=True)
        except Exception:
            return None
        return pts[0].payload if pts else None

    def get_pages(self, urls: list[str]) -> dict[str, dict]:
        ids = [stable_uuid("page", u) for u in urls]
        out: dict[str, dict] = {}
        for i in range(0, len(ids), 64):
            try:
                for p in self.client.retrieve(PAGES, ids=ids[i : i + 64], with_payload=True):
                    payload = p.payload
                    if not isinstance(payload, dict):
                        continue
                    out[payload_url(payload)] = payload
            except Exception as e:  # noqa: BLE001
                log.debug("get_pages failed: %s", e)
        return out

    # ------------------------------------------------------------------ reads
    @staticmethod
    def build_filter(
        *,
        include_domains: list[str] | None = None,
        exclude_domains: list[str] | None = None,
        category: str | None = None,
        lang: str | None = None,
        start_ts: int | None = None,
        end_ts: int | None = None,
    ) -> Filter | None:
        must: list[Any] = []
        must_not: list[Any] = []
        if include_domains:
            must.append(FieldCondition(key="site", match=MatchAny(any=[d.lower().replace("www.", "") for d in include_domains])))
        if exclude_domains:
            must_not.append(FieldCondition(key="site", match=MatchAny(any=[d.lower().replace("www.", "") for d in exclude_domains])))
        if category and category != "general":
            must.append(FieldCondition(key="category", match=MatchValue(value=category)))
        if lang:
            must.append(FieldCondition(key="lang", match=MatchAny(any=[lang])))
        if start_ts is not None or end_ts is not None:
            must.append(FieldCondition(key="published_date", range=Range(gte=start_ts, lte=end_ts)))
        if not must and not must_not:
            return None
        return Filter(must=must, must_not=must_not)

    def hybrid_query(self, collection: str, query: str, limit: int, flt: Filter | None, prefetch: int = 4):
        sv: SparseVector = self.bm25.encode([query])[0]
        if self.dense is None:
            if not sv.indices:
                return []
            return self.client.query_points(
                collection_name=collection,
                query=sv,
                using="bm25",
                limit=limit,
                query_filter=flt,
                with_payload=True,
            ).points
        dv = self.dense.embed_queries([query])[0].tolist()
        pf = limit * prefetch
        prefetches = [models.Prefetch(query=dv, using="dense", limit=pf, filter=flt)]
        if sv.indices:
            prefetches.append(models.Prefetch(query=sv, using="bm25", limit=pf, filter=flt))
        return self.client.query_points(
            collection_name=collection,
            prefetch=prefetches,
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            query_filter=flt,
            with_payload=True,
        ).points

    async def search_pages(self, query: str, limit: int, **filters) -> list[tuple[dict, float]]:
        """Search over chunks, aggregated to pages (max score). Falls back to page-level search."""
        flt = self.build_filter(**filters)
        try:
            pts = await asyncio.to_thread(self.hybrid_query, CHUNKS, query, limit * 3, flt)
        except Exception as e:  # noqa: BLE001
            log.warning("chunk search failed: %s", e)
            pts = []
        best: dict[str, float] = {}
        chunk_of: dict[str, str] = {}
        for p in pts:
            pl = p.payload or {}
            u = pl.get("norm_url")
            if u and (u not in best or p.score > best[u]):
                best[u] = float(p.score)
                chunk_of[u] = pl.get("text", "")
        if not best:
            try:
                pts = await asyncio.to_thread(self.hybrid_query, PAGES, query, limit, flt)
            except Exception as e:  # noqa: BLE001
                log.warning("page search failed: %s", e)
                pts = []
            for p in pts:
                pl = p.payload or {}
                u = pl.get("norm_url")
                if u and (u not in best or p.score > best[u]):
                    best[u] = float(p.score)
                    chunk_of[u] = ""
        if not best:
            return []
        urls = sorted(best.keys(), key=lambda k: -best[k])
        pages = await asyncio.to_thread(self.get_pages, urls)
        out = []
        for u in urls:
            pl = pages.get(u)
            if not pl:
                continue
            out.append(({**pl, "matched_chunk": chunk_of.get(u, "")}, best[u]))
        return out[:limit]

    def stats(self) -> dict:
        out: dict[str, Any] = {"mode": self.mode, "vector_mode": self.vector_mode}
        for c in (PAGES, CHUNKS):
            try:
                info = self.client.get_collection(c)
                out[c] = info.points_count
            except Exception:
                out[c] = 0
        out["bm25_docs"] = self.bm25.N
        return out


def payload_url(p: dict) -> str:
    return p.get("norm_url") or normalize_url(p.get("url", ""))


def to_hit(pl: dict, score: float, rank: int) -> SearchHit:
    s = get_settings()
    text = pl.get("text") or ""
    matched = pl.get("matched_chunk") or ""
    snippet = matched[: s.highlight_max_chars] if matched else (pl.get("summary") or text[: s.highlight_max_chars])
    return SearchHit(
        url=pl.get("url", ""),
        title=pl.get("title", ""),
        snippet=snippet,
        source="neural",
        score=float(score),
        rank=rank,
        published_date=pl.get("published"),
        category=pl.get("category"),
        lang=pl.get("lang"),
        author=pl.get("author"),
        extra={**(pl.get("extra") or {}), "image": pl.get("image"), "_read_url": pl.get("url")},
        text=text,
        indexed=True,
    )
