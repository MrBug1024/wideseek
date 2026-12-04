"""Search orchestration: query understanding -> parallel multi-source retrieval -> fusion ->
live crawl/enrichment (text + media + citation links) -> lexical + remote AI re-ranking ->
highlights -> optional subpage drill-down -> (background) indexing."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from ..cache import cache_get, cache_set
from ..config import get_settings
from ..extraction.extractor import Extracted, extract_page
from ..extraction.fetcher import _CHALLENGE_GUARD_RE, fetch_many, fetch_one, fetch_rendered_dom, looks_like_spa_shell
from ..keywords import tokenize_for_match
from ..models import ParsedQuery, SearchHit, guess_category
from ..providers.registry import Registry
from ..utils import normalize_url, parse_date, to_iso, truncate_chars, url_domain
from .fusion import fuse
from .query_understanding import QueryUnderstanding
from .rerank import make_highlights, rerank, with_highlights

log = logging.getLogger("wideseek.orchestrator")


@dataclass
class SearchRequest:
    query: str
    num_results: int = 10
    category: str | None = None
    include_domains: list[str] | None = None
    exclude_domains: list[str] | None = None
    start_published_date: str | None = None
    end_published_date: str | None = None
    include_text: bool = False
    text_max_chars: int | None = None
    highlights: bool = True
    highlight_max_chars: int | None = None
    include_media: bool = True
    include_links: bool = True
    subpages: int = 0
    subpage_target: str | None = None
    livecrawl: str | None = None  # never | fallback | preferred
    mode: str = "auto"  # auto | neural | keyword | fast
    rerank: bool = True
    use_llm: bool | None = None
    skip_qu_llm: bool = False  # True when caller (e.g. SearchAgent) already planned crisp subqueries
    language: str | None = None
    pageno: int = 1
    debug: bool = False

    def cache_key(self) -> str:
        raw = "|".join(
            str(x)
            for x in (
                self.query,
                self.num_results,
                self.category,
                self.include_domains,
                self.exclude_domains,
                self.start_published_date,
                self.end_published_date,
                self.include_text,
                self.text_max_chars,
                self.highlights,
                self.include_media,
                self.include_links,
                self.subpages,
                self.subpage_target,
                self.mode,
                self.rerank,
                self.language,
                self.pageno,
            )
        )
        return "search:v3:" + hashlib.md5(raw.encode("utf-8")).hexdigest()


@dataclass
class SearchResponse:
    query: str
    results: list[dict]
    request_id: str = ""
    resolved_query: dict | None = None
    search_type: str = "neural"
    latency_ms: int = 0
    timings: dict = field(default_factory=dict)
    providers_used: list[str] = field(default_factory=list)
    total_candidates: int = 0
    cached: bool = False


class Orchestrator:
    _inst: Orchestrator | None = None

    def __init__(self):
        self.qu = QueryUnderstanding()
        self.registry = Registry.get()

    @classmethod
    def get(cls) -> Orchestrator:
        if cls._inst is None:
            cls._inst = Orchestrator()
        return cls._inst

    # ------------------------------------------------------------------ search
    async def search(self, req: SearchRequest) -> SearchResponse:
        from ..indexing.pipeline import IndexingPipeline

        async with IndexingPipeline.get().foreground_hold():
            return await self._search(req)

    async def _search(self, req: SearchRequest) -> SearchResponse:
        s = get_settings()
        t0 = time.time()
        req.num_results = max(1, min(req.num_results, s.max_results))
        key = req.cache_key()
        cached = None if req.debug else cache_get(key)
        if cached and req.mode != "fast":
            resp = SearchResponse(**cached)
            resp.cached = True
            return resp
        timings: dict[str, int] = {}

        # 1. query understanding --------------------------------------------------------
        t = time.time()
        qu_llm = False if req.skip_qu_llm else req.use_llm
        pq = await self.qu.understand(req.query, category=req.category, use_llm=qu_llm, language=req.language)
        if req.include_domains:
            pq.include_domains = list(dict.fromkeys(pq.include_domains + [d.lower() for d in req.include_domains]))
        if req.exclude_domains:
            pq.exclude_domains = list(dict.fromkeys(pq.exclude_domains + [d.lower() for d in req.exclude_domains]))
        if req.start_published_date:
            pq.start_date = parse_date(req.start_published_date) or pq.start_date
        if req.end_published_date:
            pq.end_date = parse_date(req.end_published_date) or pq.end_date
        timings["understand"] = int((time.time() - t) * 1000)

        # 2. retrieval (parallel) --------------------------------------------------------
        t = time.time()
        mode = req.mode
        if mode == "neural":
            providers = [p for p in self.registry.for_query(pq) if p.name == "neural"]
        elif mode == "keyword":
            providers = [p for p in self.registry.for_query(pq) if p.name != "neural"]
        else:
            providers = self.registry.for_query(pq)
        per_provider = max(req.num_results + 5, s.vertical_results_per_provider)
        if mode in ("neural", "keyword") or req.pageno > 1:
            per_provider = max(per_provider, 15 * req.pageno)
        lists = await self._gather(providers, pq, per_provider, req.pageno)
        # If an over-constrained multi-keyword query returned 0 hits, relax once to core entity / shorter terms
        if not any(lists.values()) and mode != "fast" and not (req.include_domains or req.exclude_domains):
            relaxed_q = None
            if pq.core_entities:
                cand = " ".join(pq.core_entities[:2]).strip()
                if cand and cand.lower() != pq.search_query.lower():
                    relaxed_q = cand
                elif pq.core_entities[0].lower() != pq.search_query.lower():
                    relaxed_q = pq.core_entities[0]
            if not relaxed_q:
                parts = pq.search_query.split()
                if len(parts) >= 3:
                    relaxed_q = " ".join(parts[:2])
            if relaxed_q:
                log.info("0 hits for %r; relaxing retrieval query to %r", pq.search_query, relaxed_q)
                relaxed_pq = ParsedQuery(
                    original=pq.original,
                    search_query=relaxed_q,
                    neural_queries=[relaxed_q] + list(pq.neural_queries or []),
                    category=pq.category,
                    explicit_category=pq.explicit_category,
                    lang=pq.lang,
                    verticals=pq.verticals,
                    intent=pq.intent,
                    core_entities=pq.core_entities,
                )
                lists = await self._gather(providers, relaxed_pq, per_provider, req.pageno)
        timings["retrieve"] = int((time.time() - t) * 1000)
        providers_used = [n for n, rows in lists.items() if rows]

        # 3. fusion + filters --------------------------------------------------------------
        t = time.time()
        candidates = fuse(lists, pq, limit=max(s.rerank_candidates, req.num_results * 2))
        explicit_domains = bool(req.include_domains or req.exclude_domains)
        if not candidates and not explicit_domains:
            candidates = fuse(
                lists,
                ParsedQuery(original=pq.original, search_query=pq.search_query, neural_queries=pq.neural_queries),
                limit=req.num_results * 2,
            )
        timings["fuse"] = int((time.time() - t) * 1000)
        total_candidates = len(candidates)
        head = candidates[: req.num_results * 2]

        await self._mark_indexed(head)

        # 4. live crawl / enrichment (text + media + citation/subpage links) --------------
        t = time.time()
        livecrawl = req.livecrawl or s.livecrawl_default
        want_enrich = req.include_text or req.subpages > 0 or mode not in ("fast",)
        need_fetch = []
        if livecrawl != "never" and want_enrich:
            top_n = max(s.enrich_top_k, req.num_results if req.include_text else 0)
            for h in head[:top_n]:
                if h.text is None and (
                    livecrawl == "preferred"
                    or len(h.snippet) < 120
                    or req.include_text
                    or req.rerank
                    or req.subpages > 0
                ):
                    need_fetch.append(h)
        if need_fetch:
            await self._enrich(need_fetch)
        for h in head:
            if h.text:
                h.snippet = h.snippet or h.text[: s.highlight_max_chars]
        timings["enrich"] = int((time.time() - t) * 1000)

        # 5. re-rank ------------------------------------------------------------------------
        t = time.time()
        if req.rerank and mode != "fast" and head:
            head = await rerank(
                pq.search_query,
                head,
                llm=req.use_llm if req.use_llm is not None else True,
                pq=pq,
            )
            # Drop grade-0 irrelevant noise whenever we have enough genuine relevant hits
            good_hits = [h for h in head if h.extra.get("llm_grade", 1) > 0]
            if len(good_hits) >= min(3, req.num_results):
                head = good_hits
            elif good_hits:
                zero_hits = [h for h in head if h.extra.get("llm_grade", 1) == 0]
                head = good_hits + zero_hits[: max(0, 3 - len(good_hits))]
        timings["rerank"] = int((time.time() - t) * 1000)

        # 6. optional subpage drill-down on top hits ---------------------------------------
        final_hits = head[: req.num_results]
        if req.subpages > 0 and final_hits:
            t_sub = time.time()
            target_q = req.subpage_target or pq.search_query
            await asyncio.gather(
                *(
                    self._attach_subpages(h, query=target_q, max_subpages=min(req.subpages, 5), max_chars=req.text_max_chars or 1500)
                    for h in final_hits[: min(len(final_hits), 5)]
                )
            )
            timings["subpages"] = int((time.time() - t_sub) * 1000)

        # 7. highlights + response ----------------------------------------------------------
        if req.highlights:
            with_highlights(pq.search_query, final_hits, req.highlight_max_chars)
        results = [self._to_dict(h, req, pq) for h in final_hits]
        if not results:
            results = [self._to_dict(h, req, pq) for h in candidates[: req.num_results]]
        search_type = "neural" if mode == "neural" else ("keyword" if mode == "keyword" else "blend")
        resp = SearchResponse(
            query=req.query,
            results=results,
            request_id=key[-16:],
            resolved_query=self._resolved(pq) if (req.debug or pq.used_llm) else None,
            search_type=search_type,
            latency_ms=int((time.time() - t0) * 1000),
            timings=timings if req.debug else {},
            providers_used=providers_used,
            total_candidates=total_candidates,
        )
        if req.debug:
            resp.resolved_query = {
                **(resp.resolved_query or {}),
                "lists": {k: [h.url for h in v[:3]] for k, v in lists.items() if v},
            }
        if not req.debug and results:
            cache_set(key, {k: v for k, v in resp.__dict__.items() if k != "cached"}, s.cache_ttl_search)

        # 8. background indexing (data flywheel) -------------------------------------------
        if mode != "neural":
            try:
                from ..indexing.pipeline import IndexingPipeline

                IndexingPipeline.get().enqueue_background(head[: s.enrich_top_k], source="search")
            except Exception as e:  # noqa: BLE001
                log.debug("background index skipped: %s", e)
        log.info(
            "search %r mode=%s providers=%s candidates=%d %sms %s",
            req.query,
            mode,
            providers_used,
            total_candidates,
            resp.latency_ms,
            timings,
        )
        return resp

    # ------------------------------------------------------------------ helpers
    async def _gather(self, providers, pq: ParsedQuery, limit: int, pageno: int = 1) -> dict[str, list[SearchHit]]:
        s = get_settings()

        async def run(p):
            try:
                coro = p.search(pq, limit, pageno=pageno) if p.name == "searxng" else p.search(pq, limit)
                return p.name, await asyncio.wait_for(
                    coro, timeout=s.searxng_timeout + 2 if p.name == "searxng" else s.provider_timeout + 2
                )
            except asyncio.TimeoutError:
                log.warning("provider %s timed out", p.name)
                return p.name, []
            except Exception as e:  # noqa: BLE001
                log.warning("provider %s failed: %s", p.name, e)
                return p.name, []

        pairs = await asyncio.gather(*(run(p) for p in providers))
        out: dict[str, list[SearchHit]] = {}
        for _, hits in pairs:
            groups: dict[str, list[SearchHit]] = {}
            for h in hits:
                groups.setdefault(h.source, []).append(h)
            for src, gh in groups.items():
                for i, h in enumerate(gh):
                    h.rank = i
                out[src] = gh
        return out

    async def _mark_indexed(self, hits: list[SearchHit]) -> None:
        if not hits:
            return
        try:
            from ..indexing.store import VectorStore

            store = await asyncio.to_thread(VectorStore.get)
            urls = list({h.norm_url for h in hits})
            pages = await asyncio.to_thread(store.get_pages, urls)
            for h in hits:
                h.indexed = h.norm_url in pages
                pl = pages.get(h.norm_url)
                if pl:
                    if not h.text and pl.get("text"):
                        h.text = pl["text"]
                    if not h.published_date and pl.get("published"):
                        h.published_date = pl["published"]
                    if (not h.category or h.category == "general") and pl.get("category"):
                        h.category = pl["category"]
                    pl_extra = pl.get("extra") or {}
                    if not h.media and pl_extra.get("media"):
                        h.media = pl_extra["media"]
                    if not h.links and pl_extra.get("links"):
                        h.links = pl_extra["links"]
                    if not h.outline and pl_extra.get("outline"):
                        h.outline = pl_extra["outline"]
        except Exception as e:  # noqa: BLE001
            log.debug("mark_indexed skipped: %s", e)

    async def _enrich(self, hits: list[SearchHit], timeout: float | None = None) -> None:
        from ..indexing.classifier import CategoryClassifier

        s = get_settings()
        urls = [h.url for h in hits]
        budget = min(timeout or s.fetch_timeout, s.enrich_time_budget)
        try:
            pages = await asyncio.wait_for(fetch_many(urls, timeout=budget, respect_robots=False), timeout=budget + 0.6)
        except asyncio.TimeoutError:
            pages = []
            log.info("enrichment timed out")
        by_url = {normalize_url(p.final_url or p.url): p for p in pages}
        clf = CategoryClassifier.get()
        for h in hits:
            fp = by_url.get(h.norm_url) or by_url.get(normalize_url(h.url))
            if fp and fp.ok:
                ex: Extracted = await asyncio.to_thread(extract_page, fp)
                if ex.ok:
                    h.text = ex.text
                    if not h.title or len(h.title) < 4:
                        h.title = ex.title
                    h.author = h.author or ex.author
                    h.published_date = h.published_date or ex.published_date
                    h.lang = h.lang or ex.lang
                    ex_media = ex.compact_media()
                    if ex_media:
                        if h.media:
                            merged_media = {k: list(v) for k, v in h.media.items() if v}
                            for mk, mlist in ex_media.items():
                                dst = merged_media.setdefault(mk, [])
                                seen_m = {normalize_url(x.get("url") or "") for x in dst}
                                for item in mlist:
                                    nu_m = normalize_url(item.get("url") or "")
                                    if nu_m and nu_m not in seen_m and len(dst) < 12:
                                        seen_m.add(nu_m)
                                        dst.append(item)
                            h.media = merged_media
                        else:
                            h.media = ex_media
                    h.links = ex.compact_links(max_citations=10, max_subpages=10) or h.links
                    h.outline = ex.outline[:16] if ex.outline else h.outline
                    if not h.category or h.category == "general":
                        h.category = clf.classify_one(fp.final_url or h.url, h.title, ex.text[:500])
                    h.extra.setdefault("description", ex.description)
                    h.extra.setdefault("image", ex.image)
                    if ex.image and "thumbnail" not in h.extra:
                        h.extra["thumbnail"] = ex.image
            # Synthesize PDF / thumbnail media links from provider metadata even when livecrawl skipped
            self._synthesize_provider_media(h)
            if h.text is None:
                h.text = ""

    @staticmethod
    def _synthesize_provider_media(h: SearchHit) -> None:
        ex = h.extra or {}
        pdf_url = ex.get("pdf_url")
        thumb = ex.get("thumbnail") or ex.get("image")
        if not pdf_url and not thumb:
            return
        media = dict(h.media or {})
        if pdf_url:
            files = list(media.get("files") or [])
            if not any(f.get("url") == pdf_url for f in files):
                files.insert(0, {"url": pdf_url, "title": h.title or "PDF", "type": "pdf"})
            media["files"] = files
        if thumb:
            imgs = list(media.get("images") or [])
            if not any(im.get("url") == thumb for im in imgs):
                imgs.insert(0, {"url": thumb, "type": "cover"})
            media["images"] = imgs
        if media:
            h.media = media

    def _to_dict(self, h: SearchHit, req: SearchRequest, pq: ParsedQuery | None) -> dict:
        s = get_settings()
        max_chars = req.text_max_chars or s.text_max_chars_default
        score_val = h.final_score if h.rerank_score is not None else min(1.0, h.fused_score)
        self._synthesize_provider_media(h)
        d: dict[str, Any] = {
            "title": h.title,
            "url": h.url,
            "snippet": truncate_chars(h.snippet or "", s.highlight_max_chars * 2),
            "score": round(score_val, 4),
            "fused_score": round(h.fused_score, 4),
            "rerank_score": round(h.rerank_score, 4) if h.rerank_score is not None else None,
            "sources": h.sources or [h.source],
            "category": h.category or guess_category(h.url, h.title, h.snippet),
            "published_date": to_iso(h.published_date),
            "lang": h.lang,
            "author": h.author,
            "indexed": h.indexed,
        }
        if h.highlights:
            d["highlights"] = h.highlights
        elif req.highlights:
            d["highlights"] = (
                [truncate_chars(h.snippet, req.highlight_max_chars or s.highlight_max_chars)] if h.snippet else []
            )
        if req.include_text:
            d["text"] = truncate_chars(h.text or "", max_chars) if h.text else None
        if req.include_media and h.media:
            d["media"] = h.media
        if req.include_links and h.links:
            d["links"] = h.links
        if h.outline and (req.include_text or req.subpages > 0):
            d["outline"] = h.outline
        if h.subpages:
            d["subpages"] = h.subpages
        if h.extra:
            keep = {
                k: v
                for k, v in h.extra.items()
                if k
                in (
                    "citations",
                    "stars",
                    "forks",
                    "points",
                    "comments",
                    "doi",
                    "arxiv_id",
                    "pdf_url",
                    "venue",
                    "language",
                    "topics",
                    "license",
                    "thumbnail",
                    "image",
                    "description",
                    "arxiv_categories",
                    "journal",
                    "keywords",
                    "duration",
                    "pushed_at",
                    "homepage",
                    "pdf_pages",
                    "llm_grade",
                )
                and v is not None
            }
            if keep:
                d["extra"] = keep
        return d

    @staticmethod
    def _resolved(pq: ParsedQuery) -> dict:
        return {
            "search_query": pq.search_query,
            "neural_queries": pq.neural_queries,
            "category": pq.category,
            "explicit_category": pq.explicit_category,
            "lang": pq.lang,
            "intent": pq.intent,
            "core_entities": pq.core_entities,
            "verticals": pq.verticals,
            "include_domains": pq.include_domains,
            "start_date": to_iso(pq.start_date),
            "end_date": to_iso(pq.end_date),
            "used_llm": pq.used_llm,
        }

    # ------------------------------------------------------------------ deep drill-down & subpages
    @staticmethod
    def _rank_child_links(
        root_url: str,
        candidates: list[dict[str, Any]],
        query: str | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        root_path = urlsplit(root_url).path.rstrip("/")
        terms = tokenize_for_match(query or "") if query else ()
        scored: list[tuple[float, int, dict[str, Any]]] = []
        for idx, item in enumerate(candidates):
            u = item.get("url") or ""
            title = (item.get("title") or "").lower()
            path = (item.get("path") or urlsplit(u).path or "").lower()
            sc = 0.2 if item.get("in_body") else 0.0
            if root_path and len(root_path) > 1 and path.startswith(root_path.lower() + "/"):
                sc += 0.35
            if terms:
                blob = f"{title} {path}"
                sc += 0.65 * (sum(1 for t in terms if t in blob) / len(terms))
            if 4 <= len(title) <= 80:
                sc += 0.1
            scored.append((sc, -idx, item))
        scored.sort(reverse=True)
        return [it for _, _, it in scored[:limit]]

    async def _attach_subpages(
        self,
        h: SearchHit,
        *,
        query: str | None = None,
        max_subpages: int = 3,
        max_chars: int = 1500,
    ) -> None:
        cand_links = (h.links or {}).get("subpages") or []
        if not cand_links:
            return
        picked = self._rank_child_links(h.url, cand_links, query=query, limit=max_subpages)
        urls = [x["url"] for x in picked if x.get("url")]
        if not urls:
            return
        pages = await fetch_many(urls, timeout=4.5, respect_robots=False)
        sub_out: list[dict[str, Any]] = []
        for u, fp in zip(urls, pages):
            if not fp.ok:
                continue
            ex = await asyncio.to_thread(extract_page, fp)
            if not ex.ok:
                continue
            sub_out.append(
                {
                    "url": fp.final_url or u,
                    "title": ex.title,
                    "published_date": ex.published_date,
                    "text": truncate_chars(ex.text, max_chars),
                    "highlights": make_highlights(ex.text, query or "", 240, max_items=2) if query else [],
                    "media": ex.compact_media(),
                }
            )
        if sub_out:
            h.subpages = sub_out

    async def drilldown(
        self,
        url: str,
        *,
        query: str | None = None,
        max_subpages: int = 5,
        include_citations: bool = False,
        max_chars: int = 5000,
        summarize: bool = False,
        model: str | None = None,
    ) -> dict[str, Any]:
        """Deep drill-down into an original webpage: full text, outline, media, citation links, and child subpages."""
        from ..indexing.classifier import CategoryClassifier

        t0 = time.time()
        fp = await fetch_one(url, timeout=10.0, respect_robots=False)
        ex: Extracted | None = None
        if fp.ok:
            ex = await asyncio.to_thread(extract_page, fp)
            # Clean fallback for public client-rendered JS SPA pages (e.g. React/Vue/Next.js docs)
            if (not ex.ok or len(ex.text) < 180) and fp.is_html and looks_like_spa_shell(fp.text()):
                rendered = await fetch_rendered_dom(fp.final_url or url, timeout=12.0)
                if rendered and rendered.ok:
                    rex = await asyncio.to_thread(extract_page, rendered)
                    if rex.ok and len(rex.text) > len(ex.text if ex else ""):
                        fp, ex = rendered, rex
        if not ex or not ex.ok:
            # Fallback to indexed store payload if origin blocks or times out
            from ..indexing.store import VectorStore

            store = await asyncio.to_thread(VectorStore.get)
            pl = await asyncio.to_thread(store.get_page, url)
            if not pl:
                reason = fp.error or f"HTTP {fp.status}"
                if fp.status in (401, 403, 451):
                    reason += ", access denied (login wall or automated-access block)"
                elif fp.ok and fp.is_html and _CHALLENGE_GUARD_RE.search(fp.text()[:20000]):
                    reason += ", anti-bot/JS verification page (not bypassed)"
                elif fp.ok:
                    reason += ", no readable main content (login-gated or script-only page)"
                raise ValueError(f"Unable to fetch or extract {url} ({reason})")
            pl_extra = pl.get("extra") or {}
            root_data: dict[str, Any] = {
                "url": pl.get("url") or url,
                "title": pl.get("title") or url,
                "author": pl.get("author"),
                "published_date": pl.get("published"),
                "lang": pl.get("lang"),
                "category": pl.get("category") or guess_category(url),
                "site_name": pl_extra.get("site_name") or url_domain(url),
                "description": pl_extra.get("description"),
                "text": truncate_chars(pl.get("text") or "", max_chars),
                "highlights": make_highlights(pl.get("text") or "", query, 300) if query else [],
                "outline": pl_extra.get("outline") or [],
                "media": pl_extra.get("media") or {},
                "links": pl_extra.get("links") or {"citations": [], "subpages": []},
                "from_index": True,
            }
        else:
            final_u = fp.final_url or url
            cat = CategoryClassifier.get().classify_one(final_u, ex.title, ex.text[:600])
            root_data = {
                "url": final_u,
                "title": ex.title,
                "author": ex.author,
                "published_date": ex.published_date,
                "lang": ex.lang,
                "category": cat,
                "site_name": ex.site_name or url_domain(final_u),
                "description": ex.description,
                "text": truncate_chars(ex.text, max_chars),
                "highlights": make_highlights(ex.text, query, 300) if query else [],
                "outline": ex.outline,
                "media": ex.compact_media(),
                "links": ex.links,
                "from_index": False,
            }

        # Crawl ranked child subpages (and optionally cited external pages)
        crawled_subpages: list[dict[str, Any]] = []
        max_subpages = max(0, min(max_subpages, 12))
        if max_subpages > 0:
            pool = list((root_data["links"] or {}).get("subpages") or [])
            if include_citations:
                pool += list((root_data["links"] or {}).get("citations") or [])
            picked = self._rank_child_links(root_data["url"], pool, query=query, limit=max_subpages)
            child_urls = [p["url"] for p in picked if p.get("url")]
            if child_urls:
                child_fps = await fetch_many(child_urls, timeout=6.0, respect_robots=False)
                for u_child, cfp in zip(child_urls, child_fps):
                    if not cfp.ok:
                        continue
                    cex = await asyncio.to_thread(extract_page, cfp)
                    if not cex.ok:
                        continue
                    fu = cfp.final_url or u_child
                    crawled_subpages.append(
                        {
                            "url": fu,
                            "title": cex.title or fu,
                            "category": CategoryClassifier.get().classify_one(fu, cex.title, cex.text[:400]),
                            "published_date": cex.published_date,
                            "snippet": truncate_chars(cex.description or cex.text, 280),
                            "text": truncate_chars(cex.text, min(max_chars, 2500)),
                            "highlights": make_highlights(cex.text, query, 240, max_items=2) if query else [],
                            "outline": cex.outline[:10],
                            "media": cex.compact_media(),
                            "citations_count": len(cex.links.get("citations") or []),
                        }
                    )

        summary_txt: str | None = None
        s = get_settings()
        if summarize and s.llm_configured:
            from ..llm.client import LLMClient

            sub_ctx = "\n\n".join(
                f"[Subpage {i + 1}] {sp['title']} ({sp['url']})\n{sp['text'][:1200]}"
                for i, sp in enumerate(crawled_subpages[:5])
            )
            focus_prompt = f"Focus specifically on: {query}\n" if query else ""
            prompt = (
                f"Provide a structured, concise deep-dive analysis of this webpage and its subpages.\n"
                f"{focus_prompt}Reply in the language of the query (or Chinese if unspecified).\n\n"
                f"[Main Page] {root_data['title']} ({root_data['url']})\n{root_data['text'][:3500]}\n\n"
                f"{sub_ctx}"
            )
            try:
                summary_txt = await LLMClient.get().chat(
                    [{"role": "user", "content": prompt}],
                    model=model,
                    temperature=0.2,
                    max_tokens=900,
                    enable_thinking=False,
                )
            except Exception as e:  # noqa: BLE001
                log.warning("drilldown summary failed: %s", e)

        return {
            "page": root_data,
            "subpages": crawled_subpages,
            "summary": summary_txt,
            "latency_ms": int((time.time() - t0) * 1000),
        }

    # ------------------------------------------------------------------ find similar / contents
    async def find_similar(
        self,
        *,
        url: str | None = None,
        text: str | None = None,
        num_results: int = 10,
        exclude_domains: list[str] | None = None,
        include_text: bool = False,
        web_fallback: bool = True,
    ) -> dict:
        from ..indexing.store import VectorStore, to_hit

        store = await asyncio.to_thread(VectorStore.get)
        t0 = time.time()
        source_title = ""
        if url and not text:
            fp = await fetch_one(url, respect_robots=False)
            if fp.ok:
                ex = await asyncio.to_thread(extract_page, fp)
                text, source_title = ex.text, ex.title
                fp.url = fp.final_url or url
            if not text:
                pl = await asyncio.to_thread(store.get_page, url)
                if pl:
                    text, source_title = pl.get("text") or "", pl.get("title") or ""
        if not text:
            raise ValueError("provide a reachable url or text")
        anchor = normalize_url(url) if url else None
        text = text[:6000]
        rows = await store.search_pages(text[:1500], num_results * 2, exclude_domains=exclude_domains)
        hits: list[SearchHit] = []
        for pl, score in rows:
            if anchor and pl.get("norm_url") == anchor:
                continue
            h = to_hit(pl, score, rank=len(hits))
            h.score = float(score)
            hits.append(h)
        results = []
        for h in hits[:num_results]:
            d = self._to_dict(h, SearchRequest(query="", include_text=include_text, highlights=False), None)
            d["score"] = round(h.score, 4)
            d.pop("fused_score", None)
            d["rerank_score"] = None
            results.append(d)
        used = ["neural"] if results else []
        if not results and web_fallback and source_title:
            resp = await self.search(
                SearchRequest(
                    query=source_title,
                    num_results=num_results,
                    include_text=include_text,
                    rerank=False,
                    livecrawl="never",
                )
            )
            results, used = resp.results, resp.providers_used
        return {"results": results, "providers_used": used, "latency_ms": int((time.time() - t0) * 1000)}

    async def contents(
        self,
        urls: list[str],
        *,
        text_max_chars: int | None = None,
        highlights_query: str | None = None,
        livecrawl: str | None = None,
        with_text: bool = True,
        with_highlights_flag: bool = False,
        with_media: bool = True,
        with_links: bool = True,
        subpages: int = 0,
        subpage_target: str | None = None,
    ) -> list[dict]:
        s = get_settings()
        from ..indexing.store import VectorStore

        store = await asyncio.to_thread(VectorStore.get)
        out: dict[str, dict] = {}
        missing: list[str] = []
        live = livecrawl or "preferred"
        for u in urls:
            if live == "never":
                pl = await asyncio.to_thread(store.get_page, u)
                out[normalize_url(u)] = (
                    self._content_from_payload(pl, u, text_max_chars, highlights_query, with_text, with_highlights_flag, with_media, with_links)
                    if pl
                    else {"url": u, "error": "not in index (livecrawl=never)"}
                )
            else:
                missing.append(u)
        if missing:
            pages = await fetch_many(missing, respect_robots=False)
            for u, fp in zip(missing, pages):
                if not fp.ok:
                    pl = await asyncio.to_thread(store.get_page, u)
                    if pl:
                        out[normalize_url(u)] = self._content_from_payload(
                            pl, u, text_max_chars, highlights_query, with_text, with_highlights_flag, with_media, with_links
                        )
                        continue
                    out[normalize_url(u)] = {"url": u, "error": fp.error or f"http {fp.status}"}
                    continue
                ex = await asyncio.to_thread(extract_page, fp)
                if not ex.ok:
                    out[normalize_url(u)] = {"url": u, "error": "extraction failed", "title": ex.title}
                    continue
                d: dict[str, Any] = {
                    "url": fp.final_url or u,
                    "title": ex.title,
                    "author": ex.author,
                    "published_date": ex.published_date,
                    "lang": ex.lang,
                    "image": ex.image,
                    "site_name": ex.site_name,
                    "outline": ex.outline,
                }
                if with_text:
                    d["text"] = truncate_chars(ex.text, text_max_chars or s.text_max_chars_default)
                if with_highlights_flag:
                    d["highlights"] = make_highlights(
                        ex.text, highlights_query or "", s.highlight_max_chars if highlights_query else 300
                    )
                if with_media:
                    d["media"] = ex.compact_media()
                if with_links:
                    d["links"] = ex.compact_links()
                if subpages > 0 and ex.links.get("subpages"):
                    tmp_hit = SearchHit(url=fp.final_url or u, title=ex.title, links=ex.links)
                    await self._attach_subpages(tmp_hit, query=subpage_target or highlights_query, max_subpages=min(subpages, 8))
                    if tmp_hit.subpages:
                        d["subpages"] = tmp_hit.subpages
                out[normalize_url(u)] = d
        return [out.get(normalize_url(u), {"url": u, "error": "not fetched"}) for u in urls]

    def _content_from_payload(self, pl: dict, u: str, max_chars, hq, with_text, with_hl, with_media=True, with_links=True) -> dict:
        s = get_settings()
        pl_extra = pl.get("extra") or {}
        d: dict[str, Any] = {
            "url": pl.get("url") or u,
            "title": pl.get("title"),
            "author": pl.get("author"),
            "published_date": pl.get("published"),
            "lang": pl.get("lang"),
            "image": pl.get("image"),
            "site_name": pl_extra.get("site_name"),
            "outline": pl_extra.get("outline") or [],
            "indexed": True,
            "indexed_at": pl.get("indexed_at"),
        }
        if with_text:
            d["text"] = truncate_chars(pl.get("text") or "", max_chars or s.text_max_chars_default)
        if with_hl:
            d["highlights"] = make_highlights(pl.get("text") or "", hq or "", s.highlight_max_chars)
        if with_media and pl_extra.get("media"):
            d["media"] = pl_extra["media"]
        if with_links and pl_extra.get("links"):
            d["links"] = pl_extra["links"]
        return d

    # ------------------------------------------------------------------ answer (RAG)
    async def answer(
        self,
        query: str,
        *,
        num_results: int | None = None,
        stream: bool = True,
        include_domains=None,
        category=None,
        results: list[dict] | None = None,
    ):
        s = get_settings()
        from ..llm.client import LLMClient

        if not s.llm_configured:
            raise RuntimeError(
                "Remote AI is not configured: set WIDESEEK_API_KEY and WIDESEEK_BASE_URL (or WIDESEEK_LLM_BASE_URL)"
            )
        n = num_results or s.answer_max_context_docs
        search_ms = 0
        timings: dict = {}
        if results:
            src_results = list(results[:n])
            missing_urls = [r["url"] for r in src_results if r.get("url") and not r.get("text")]
            if missing_urls:
                t_en = time.time()
                fetched = await self.contents(missing_urls[: s.enrich_top_k], text_max_chars=2500, livecrawl="preferred")
                by_norm = {normalize_url(item["url"]): item for item in fetched if item.get("url")}
                for r in src_results:
                    item = by_norm.get(normalize_url(r.get("url", "")))
                    if item and item.get("text"):
                        r["text"] = item["text"]
                search_ms = int((time.time() - t_en) * 1000)
        else:
            resp = await self.search(
                SearchRequest(
                    query=query,
                    num_results=n,
                    include_text=True,
                    text_max_chars=2500,
                    rerank=True,
                    include_domains=include_domains,
                    category=category,
                    livecrawl="preferred",
                )
            )
            src_results = resp.results
            timings = resp.timings
            search_ms = resp.latency_ms

        ctx = []
        for r in src_results:
            body = r.get("text") or "\n".join(r.get("highlights") or []) or r.get("snippet") or ""
            if body.strip():
                ctx.append((r, body[:2500]))
        if not ctx:
            raise RuntimeError("no results to answer from")
        docs = "\n\n".join(f"[{i + 1}] {r.get('title', '')} ({r.get('url', '')})\n{body}" for i, (r, body) in enumerate(ctx))
        system = (
            "You are a research assistant. Answer the user's question using ONLY the provided search results. "
            "Reply in the same language as the user's question. "
            "Cite sources inline with bracketed numbers like [1][2] that refer to the result numbers. "
            "Be precise, structured and concise; if the results do not contain the answer, say so."
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Search results:\n{docs}\n\nQuestion: {query}"},
        ]
        client = LLMClient.get()
        return {
            "messages": messages,
            "client": client,
            "results": [r for r, _ in ctx],
            "timings": timings,
            "search_ms": search_ms,
        }
