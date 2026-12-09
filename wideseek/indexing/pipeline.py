"""Indexing pipeline: URL -> fetch -> extract -> dedup -> classify -> chunk -> encode -> upsert."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass, field

from ..config import get_settings
from ..extraction.chunker import chunk_text, make_summary
from ..extraction.extractor import Extracted, extract_page
from ..extraction.fetcher import FetchedPage, fetch_many
from ..utils import normalize_url, now_ts
from .dedup import DedupIndex
from .store import PageDoc, VectorStore

log = logging.getLogger("wideseek.pipeline")


@dataclass
class IndexReport:
    requested: int = 0
    fetched: int = 0
    extracted: int = 0
    indexed: int = 0
    skipped_existing: int = 0
    skipped_duplicate: int = 0
    failed: int = 0
    urls_indexed: list[str] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)
    elapsed: float = 0.0

    def dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if k != "errors"} | {
            "errors": dict(list(self.errors.items())[:20])
        }


class IndexingPipeline:
    _inst: IndexingPipeline | None = None

    def __init__(self, store: VectorStore | None = None):
        self.store = store or VectorStore.get()
        self.dedup = DedupIndex(
            get_settings().data_dir / "dedup.pkl", threshold=get_settings().dedup_similarity
        )
        self._classifier = None
        self._queue: asyncio.Queue = asyncio.Queue()
        self._worker_started = False
        self._fg_active = 0

    @classmethod
    def get(cls) -> IndexingPipeline:
        if cls._inst is None:
            cls._inst = IndexingPipeline()
        return cls._inst

    @property
    def classifier(self):
        if self._classifier is None:
            from .classifier import CategoryClassifier

            self._classifier = CategoryClassifier.get()
        return self._classifier

    # ------------------------------------------------------------------ public API
    async def extract_urls(self, urls: Iterable[str], **fetch_kwargs) -> list[tuple[str, FetchedPage, Extracted]]:
        urls = [u for u in dict.fromkeys(urls) if u and u.startswith("http")]
        pages = await fetch_many(urls, **fetch_kwargs)
        out = []
        for u, fp in zip(urls, pages, strict=True):
            if not fp.ok:
                out.append((u, fp, Extracted(url=u, method="failed")))
                continue
            ex = await asyncio.to_thread(extract_page, fp)
            out.append((u, fp, ex))
        return out

    async def index_urls(
        self,
        urls: Iterable[str],
        *,
        source: str = "user",
        force: bool = False,
        max_pages: int | None = None,
        concurrency: int | None = None,
        respect_robots: bool | None = None,
    ) -> IndexReport:
        t0 = time.time()
        rep = IndexReport()
        uniq: list[str] = []
        seen_norm: set[str] = set()
        for u in urls:
            if not u or not u.startswith("http"):
                continue
            nu = normalize_url(u)
            if nu not in seen_norm:
                seen_norm.add(nu)
                uniq.append(u)
        if max_pages:
            uniq = uniq[:max_pages]
        rep.requested = len(uniq)
        if not uniq:
            return rep
        if not force:
            existing = await asyncio.to_thread(self.store.get_pages, uniq)
            fresh_cutoff = now_ts() - 7 * 24 * 3600
            keep = []
            for u in uniq:
                pl = existing.get(normalize_url(u))
                if pl and (pl.get("indexed_at") or 0) >= fresh_cutoff and (pl.get("text") or ""):
                    rep.skipped_existing += 1
                    rep.urls_indexed.append(pl.get("url") or u)
                else:
                    keep.append(u)
            uniq = keep
        if not uniq:
            rep.elapsed = time.time() - t0
            return rep
        fetched = await self.extract_urls(uniq, concurrency=concurrency, respect_robots=respect_robots)
        rep.fetched = sum(1 for _, fp, _ in fetched if fp.ok)
        docs: list[PageDoc] = []
        for u, fp, ex in fetched:
            if not ex.ok:
                rep.failed += 1
                rep.errors[u] = f"{fp.error or fp.status}: {ex.method}"
                continue
            rep.extracted += 1
            url = fp.final_url or u
            dup = await asyncio.to_thread(self.dedup.find_duplicate, url, ex.text)
            if dup and normalize_url(dup) != normalize_url(url):
                rep.skipped_duplicate += 1
                rep.errors[url] = f"duplicate of {dup}"
                continue
            docs.append(self._to_doc(url, ex, source, fp))
        if not docs:
            rep.elapsed = time.time() - t0
            return rep
        try:
            cats = self.classifier.classify_batch([(d.url, d.title, d.summary) for d in docs])
            for d, c in zip(docs, cats, strict=True):
                d.category = c
        except Exception as e:  # noqa: BLE001
            log.warning("classification failed: %s", e)
        bs = 16
        for i in range(0, len(docs), bs):
            batch = docs[i : i + bs]
            try:
                await self.store.upsert_pages(batch)
                for d in batch:
                    await asyncio.to_thread(self.dedup.add, d.url, d.text)
                    rep.indexed += 1
                    rep.urls_indexed.append(d.url)
            except Exception as e:
                log.exception("upsert failed: %s", e)
                for d in batch:
                    rep.errors[d.url] = f"upsert: {e}"[:200]
        await asyncio.to_thread(self.dedup.save)
        rep.elapsed = time.time() - t0
        log.info(
            "index report: %s",
            {k: v for k, v in rep.dict().items() if k not in ("errors", "urls_indexed")},
        )
        return rep

    def _to_doc(self, url: str, ex: Extracted, source: str, fp: FetchedPage) -> PageDoc:
        s = get_settings()
        text = ex.text
        summary = make_summary(text, 400)
        chunks = chunk_text(text, s.chunk_size, s.chunk_overlap)
        extra_meta = {k: v for k, v in ex.extra.items() if v} | {
            "description": ex.description,
            "site_name": ex.site_name,
            "method": ex.method,
        }
        c_media = ex.compact_media()
        c_links = ex.compact_links(max_citations=12, max_subpages=12)
        if c_media:
            extra_meta["media"] = c_media
        if c_links:
            extra_meta["links"] = c_links
        if ex.outline:
            extra_meta["outline"] = ex.outline[:20]
        return PageDoc(
            url=url,
            title=ex.title or url,
            text=text[:200_000],
            summary=summary,
            lang=ex.lang,
            category=None,
            published_date=ex.published_date,
            author=ex.author,
            source=source,
            extra=extra_meta,
            chunks=chunks,
            fetched_at=now_ts(),
            image=ex.image,
        )

    # ------------------------------------------------------------------ background queue (index-on-search)
    def enqueue_background(self, hits: list, source: str = "search") -> None:
        if not get_settings().index_on_search:
            return
        urls = [h.url for h in hits if h.url and not h.indexed and not h.from_cache]
        if not urls:
            return
        self.start_worker()
        for u in urls[: get_settings().index_on_search_top_k]:
            self._queue.put_nowait((u, source))

    def start_worker(self) -> None:
        if self._worker_started:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._worker_started = True
        loop.create_task(self._worker())

    class _Hold:
        def __init__(self, pipe: IndexingPipeline):
            self.pipe = pipe

        async def __aenter__(self):
            self.pipe._fg_active += 1
            return self

        async def __aexit__(self, *exc):
            self.pipe._fg_active -= 1
            return False

    def foreground_hold(self) -> _Hold:
        """Context manager: while held, background indexing pauses politely for foreground search."""
        return IndexingPipeline._Hold(self)

    async def _worker(self) -> None:
        while True:
            u, src = await self._queue.get()
            try:
                while self._fg_active > 0:
                    await asyncio.sleep(0.2)
                pl = await asyncio.to_thread(self.store.get_page, u)
                if pl and pl.get("text"):
                    continue
                await self.index_urls([u], source=src, respect_robots=None)
            except Exception as e:  # noqa: BLE001
                log.debug("background index failed %s: %s", u, e)
            finally:
                self._queue.task_done()

    async def warm(self) -> dict:
        """Warm up Qdrant store, jieba dictionaries, language detector & remote AI catalog."""
        from ..keywords import extract_keywords, tokenize_for_match
        from ..utils import detect_lang

        await asyncio.to_thread(VectorStore.get)
        await asyncio.to_thread(extract_keywords, "预加载 jieba 词典 warm up")
        await asyncio.to_thread(tokenize_for_match, "预加载 jieba 词典 warm up")
        await asyncio.to_thread(detect_lang, "warm up language detection 预加载")
        if get_settings().llm_configured:
            from ..llm.client import LLMClient

            await LLMClient.get().discover_models()
        return self.store.stats()
