"""Search orchestration: query understanding -> parallel multi-source retrieval -> fusion ->
live crawl/enrichment (text + media + citation links) -> lexical + remote AI re-ranking ->
highlights -> optional subpage drill-down -> (background) indexing."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any
from urllib.parse import urlsplit

from ..cache import cache_get, cache_set
from ..config import get_settings
from ..extraction.extractor import Extracted, extract_page
from ..extraction.fetcher import _CHALLENGE_GUARD_RE, fetch_many, fetch_one, fetch_rendered_dom, looks_like_spa_shell
from ..keywords import extract_keywords, tokenize_for_match
from ..media import image_labels, merge_media, ranked_images
from ..models import ParsedQuery, SearchHit, guess_category, source_engine
from ..providers.registry import Registry
from ..utils import normalize_url, parse_date, to_iso, truncate_chars, url_domain
from .deep_dig import discover_verified_clues
from .fusion import apply_filters, fuse_with_stats
from .intent_guard import build_intent, requested_image_names
from .quality import apply_rerank_floor, deduplicate_canonical, filter_irrelevant_hits
from .query_understanding import QueryUnderstanding
from .rerank import make_highlights, rerank, with_highlights
from .subject import LookupSubject, lookup_subject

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
    highlight_query: str | None = None
    highlight_items: int = 3
    include_media: bool = True
    include_links: bool = True
    subpages: int = 0
    subpage_target: str | None = None
    livecrawl: str | None = None  # never | fallback | preferred
    mode: str = "auto"  # auto | deep | neural | keyword | fast
    rerank: bool = True
    dedup_canonical: bool = True
    strict_filter: bool = True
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
                self.highlight_max_chars,
                self.highlight_query,
                self.highlight_items,
                self.include_media,
                self.include_links,
                self.subpages,
                self.subpage_target,
                self.mode,
                self.rerank,
                self.dedup_canonical,
                self.strict_filter,
                self.language,
                self.pageno,
                self.use_llm,
                self.skip_qu_llm,
                self.livecrawl,
            )
        )
        return "search:v17:" + hashlib.md5(raw.encode("utf-8")).hexdigest()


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
    deduped_count: int = 0
    filtered_noise_count: int = 0
    deep_trace: list[dict] = field(default_factory=list)
    manual_search_links: list[dict[str, str]] = field(default_factory=list)
    cached: bool = False
    cached_latency_ms: int | None = None  # original run latency, kept when this response is a cache hit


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
        if cached:
            resp = SearchResponse(**cached)
            resp.cached = True
            # A cache hit takes milliseconds; reporting the first run's latency made clients think
            # every cached call was slow. Keep the original timing separately.
            resp.cached_latency_ms = resp.latency_ms
            resp.latency_ms = int((time.time() - t0) * 1000)
            resp.timings = {**(resp.timings or {}), "cache_hit": 1}
            return resp
        if req.mode == "deep":
            return await self._deep_search(req, key, t0)
        timings: dict[str, int] = {}

        # 1. query understanding --------------------------------------------------------
        t = time.time()
        qu_llm = False if req.skip_qu_llm else req.use_llm
        pq = await self.qu.understand(req.query, category=req.category, use_llm=qu_llm, language=req.language)
        if req.include_domains:
            pq.include_domains = list(dict.fromkeys(d.strip().lower() for d in req.include_domains))
        if req.exclude_domains:
            pq.exclude_domains = list(dict.fromkeys(pq.exclude_domains + [d.lower() for d in req.exclude_domains]))
        if req.start_published_date:
            pq.start_date = parse_date(req.start_published_date) or pq.start_date
        if req.end_published_date:
            pq.end_date = parse_date(req.end_published_date) or pq.end_date
        timings["understand"] = int((time.time() - t) * 1000)
        pq = self._enforce_faithful_queries(pq)

        # 2. retrieval (parallel, intent-routed) ----------------------------------------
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
        timings["retrieve"] = int((time.time() - t) * 1000)
        providers_used = [n for n, rows in lists.items() if rows]
        raw_total = sum(len(rows) for rows in lists.values())

        # 3. Fusion, scoped filtering and at most one recall retry. A provider can
        # return many off-domain or wrong-category hits and still provide zero usable hits.
        def fuse_pool(pool: dict[str, list[SearchHit]]) -> tuple[list[SearchHit], dict[str, int]]:
            return fuse_with_stats(
                pool, pq, limit=max(s.rerank_candidates, req.num_results * 2),
                dedup_canonical=req.dedup_canonical, strict_filter=req.strict_filter,
            )

        t = time.time()
        lookup_pools = [lists]
        candidates, fuse_stats = fuse_pool(lists)
        deduped_count = fuse_stats["deduped_count"]
        filtered_noise_count = fuse_stats["filtered_noise_count"]
        subject = lookup_subject(pq.original)
        missing_context = bool(subject and subject.clues and candidates and not any(h.extra.get("matched_clues") for h in candidates))
        image_names = requested_image_names(build_intent(pq.original)) if pq.category == "image" or "images" in pq.verticals else set()
        image_lookup = len(image_names) >= 2
        missing_images = image_lookup and not any(image_labels(im, h.url) for h in candidates for im in (h.media or {}).get("images", []))
        if (not candidates or missing_context or missing_images) and mode != "fast":
            relaxed_q: str | None
            if image_lookup:
                relaxed_q = " ".join(sorted(image_names, key=lambda name: (pq.original.casefold().find(name.casefold()), name)))
            else:
                relaxed_q = f"{subject.value} {subject.clues[0]}" if missing_context and subject else self._shorter_query(pq)
            if relaxed_q and relaxed_q.casefold() == pq.search_query.casefold():
                relaxed_q = None
            complement = self.registry.scoped_or_technical_fallback(pq) if mode != "neural" else None
            extra = [complement] if complement and complement not in providers else []
            if relaxed_q or extra:
                q = relaxed_q or pq.search_query
                relaxed_pq = replace(pq, search_query=q, literal_web_query=None, neural_queries=[q, *pq.neural_queries])
                retry_providers = (providers if relaxed_q else []) + extra
                retry_start = time.time()
                lists = await self._gather(retry_providers, relaxed_pq, per_provider, req.pageno)
                lookup_pools.append(lists)
                retry_time = time.time() - retry_start
                timings["retrieve"] += int(retry_time * 1000)
                t += retry_time
                if missing_context or missing_images:
                    # Re-score the combined pool. Keep viable bylines even when the
                    # additional relation query fails to corroborate a namesake.
                    lists = {**lookup_pools[0], **{f"{src}@context": rows for src, rows in lists.items()}}
                    candidates, retry_stats = fuse_pool(lists)
                    deduped_count = retry_stats["deduped_count"]
                    filtered_noise_count = retry_stats["filtered_noise_count"]
                else:
                    candidates, retry_stats = fuse_pool(lists)
                    deduped_count += retry_stats["deduped_count"]
                    filtered_noise_count += retry_stats["filtered_noise_count"]
                providers_used = list(dict.fromkeys(providers_used + [n for n, rows in lookup_pools[-1].items() if rows]))
                raw_total += sum(len(rows) for rows in lookup_pools[-1].values())
        timings["fuse"] = int((time.time() - t) * 1000)
        livecrawl = req.livecrawl or s.livecrawl_default
        if (not candidates and (subject or image_lookup) and req.strict_filter and mode in ("auto", "keyword")
                and req.pageno == 1 and livecrawl != "never"):
            t_probe = time.monotonic()
            verified = await self._verify_lookup_leads(lookup_pools, pq, subject)
            if verified:
                candidates, _ = fuse_pool({"verified_page": verified})
                filtered_noise_count = max(0, filtered_noise_count - len(candidates))
            timings["verify_subject"] = int((time.monotonic() - t_probe) * 1000)
        total_candidates = max(raw_total, len(candidates))
        head = candidates[: req.num_results * 2]

        await self._mark_indexed(head)

        # 4. live crawl / enrichment (text + media + citation/subpage links) --------------
        t = time.time()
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
        allowed = apply_filters(head, pq)
        filtered_noise_count += len(head) - len(allowed)
        head = allowed
        for h in head:
            if h.text:
                h.snippet = h.snippet or h.text[: s.highlight_max_chars]
        # Post-enrichment full-body relevance re-verification & canonical dedup
        if req.strict_filter and need_fetch and head:
            head, post_body_noise = filter_irrelevant_hits(head, pq, strict=True, rescue_limit=req.num_results)
            filtered_noise_count += post_body_noise
        if req.dedup_canonical and need_fetch and len(head) >= 2:
            head, body_dups = deduplicate_canonical(head, pq)
            deduped_count += body_dups
        timings["enrich"] = int((time.time() - t) * 1000)

        # 4b. Adaptive clue-driven micro-excavation in 'auto' mode ----------------------
        # When Hop-1 discovers a verified canonical alias (e.g. full registered company name
        # from a short brand, or official PEP/RFC/arXiv ID) or surface hits are sparse (<3),
        # automatically run a fast zero-LLM parallel micro-dig for buried primary pages!
        auto_deep_trace: list[dict[str, Any]] = []
        if (
            mode == "auto"
            and req.pageno == 1
            and livecrawl != "never"
            and not (pq.include_domains or pq.exclude_domains)
        ):
            orig_intent = build_intent(pq.original)
            clues = discover_verified_clues(pq, head, orig_intent, max_queries=1, max_links=2)
            want_micro_dig = (
                (bool(clues.verified_aliases) and len(head) < max(5, req.num_results))
                or (len(head) < min(3, req.num_results) and bool(clues.followup_queries or clues.buried_links))
            )
            if want_micro_dig and (clues.followup_queries or clues.buried_links):
                t_dig = time.time()
                dig_tasks: list[Any] = []
                fq_list = clues.followup_queries[:1]
                drill_list = [lk["url"] for lk in clues.buried_links[:2] if lk.get("url")]
                for fq in fq_list:
                    sub_pq = replace(pq, search_query=fq, literal_web_query=None, neural_queries=[fq])
                    # Use the same eligible indexes as a direct lookup. The query count,
                    # page size and gather deadline bound this additional round.
                    dig_tasks.append(self._gather(self.registry.for_query(sub_pq), sub_pq, min(per_provider, 8), 1))
                if drill_list:
                    dig_tasks.append(self._read_citations(drill_list, pq.original, timeout=2.0, score=0.88))
                dig_res = await asyncio.gather(*dig_tasks, return_exceptions=True)

                extra_lists: dict[str, list[SearchHit]] = {}
                for idx_fq, _fq in enumerate(fq_list):
                    rd = dig_res[idx_fq]
                    if isinstance(rd, dict):
                        for src, rows in rd.items():
                            extra_lists[f"{src}@dig_{idx_fq}"] = rows
                drilled_hits: list[SearchHit] = []
                if drill_list and isinstance(dig_res[-1], list):
                    drilled_hits = dig_res[-1]
                if drilled_hits:
                    extra_lists["deep_citation"] = drilled_hits

                if any(extra_lists.values()):
                    enriched_map = {h.norm_url: h for h in head + drilled_hits if h.text}
                    merged_lists = {**lists, **extra_lists}
                    providers_used = list(dict.fromkeys(src.split("@")[0] for src, rows in merged_lists.items() if rows))
                    total_candidates = sum(len(v) for v in merged_lists.values())
                    pq_dig = replace(pq, neural_queries=list(dict.fromkeys([*pq.neural_queries, *fq_list])))
                    new_cands, dig_stats = fuse_with_stats(
                        merged_lists,
                        pq_dig,
                        limit=max(s.rerank_candidates, req.num_results * 2),
                        dedup_canonical=req.dedup_canonical,
                        strict_filter=req.strict_filter,
                    )
                    for h in new_cands:
                        prev = enriched_map.get(h.norm_url)
                        if prev:
                            h.merge(prev)
                    deduped_count = max(deduped_count, dig_stats["deduped_count"])
                    filtered_noise_count = max(filtered_noise_count, dig_stats["filtered_noise_count"])
                    need_dig_en = [
                        h for h in new_cands[: min(3, req.num_results)] if not h.text and len(h.snippet or "") < 120
                    ][:2]
                    if need_dig_en:
                        await self._enrich(need_dig_en, timeout=1.1)
                    allowed = apply_filters(new_cands, pq)
                    filtered_noise_count += len(new_cands) - len(allowed)
                    new_cands = allowed
                    if req.strict_filter and new_cands:
                        new_cands, dig_post_noise = filter_irrelevant_hits(new_cands, pq, strict=True)
                        filtered_noise_count += dig_post_noise
                    if req.dedup_canonical and len(new_cands) >= 2:
                        new_cands, dig_dups = deduplicate_canonical(new_cands, pq)
                        deduped_count += dig_dups
                    if new_cands:
                        head = new_cands[: req.num_results * 2]
                    auto_deep_trace.append(
                        {
                            "stage": "auto_excavate",
                            "verified_aliases": clues.verified_aliases,
                            "followup_queries": fq_list,
                            "drilled_urls": [h.url for h in drilled_hits],
                        }
                    )
                timings["auto_excavate"] = int((time.time() - t_dig) * 1000)

        # 5. re-rank & strict grade-0 noise elimination ---------------------------------
        t = time.time()
        llm_filtered = False
        if req.rerank and mode != "fast" and head:
            head = await rerank(
                pq.original,
                head,
                llm=req.use_llm if req.use_llm is not None else True,
                pq=pq,
            )
            if any("llm_grade" in h.extra for h in head):
                llm_filtered = True
                pre_n = len(head)
                # Strict Agent-Search precision rule: NEVER return grade-0 irrelevant noise!
                good_hits = [h for h in head if h.extra.get("llm_grade", 1) > 0]
                high_hits = [h for h in good_hits if h.extra.get("llm_grade", 1) >= 2]
                if req.strict_filter and len(high_hits) >= min(4, req.num_results):
                    head = high_hits
                else:
                    head = good_hits
                filtered_noise_count += pre_n - len(head)
            elif req.strict_filter:
                # Timeout-proof lexical precision floor if LLM rerank was unavailable/timed out
                pre_n = len(head)
                head = apply_rerank_floor(head)
                filtered_noise_count += pre_n - len(head)
        timings["rerank"] = int((time.time() - t) * 1000)

        # 6. optional subpage drill-down on top hits ---------------------------------------
        if any(h.extra.get("matched_clues") for h in head):
            head.sort(key=lambda h: -len(h.extra.get("matched_clues") or ()))
        final_hits = head[: req.num_results]
        if livecrawl != "never" and req.subpages > 0 and final_hits:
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
            with_highlights(req.highlight_query or req.query, final_hits, req.highlight_max_chars, req.highlight_items)
        results = [self._to_dict(h, req, pq) for h in final_hits]
        if not results and not llm_filtered and not req.strict_filter:
            results = [self._to_dict(h, req, pq) for h in apply_filters(candidates, pq)[: req.num_results]]
        search_type = "neural" if mode == "neural" else ("keyword" if mode == "keyword" else "blend")
        resp = SearchResponse(
            query=req.query,
            results=results,
            manual_search_links=[] if results else [link for p in providers if (link := p.manual_search_link(pq))],
            request_id=key[-16:],
            resolved_query=self._resolved(pq) if (req.debug or pq.used_llm) else None,
            search_type=search_type,
            latency_ms=int((time.time() - t0) * 1000),
            timings=timings if req.debug else {},
            providers_used=providers_used,
            total_candidates=total_candidates,
            deduped_count=deduped_count,
            filtered_noise_count=filtered_noise_count,
            deep_trace=auto_deep_trace,
        )
        if req.debug:
            resp.resolved_query = {
                **(resp.resolved_query or {}),
                "lists": {k: [h.url for h in v[:3]] for k, v in lists.items() if v},
            }
        if not req.debug and results:
            cache_set(key, {k: v for k, v in resp.__dict__.items() if k != "cached"}, s.cache_ttl_search)

        # 8. background indexing (data flywheel — only index verified high-signal hits!)
        if livecrawl != "never" and s.index_on_search and mode != "neural" and final_hits:
            try:
                from ..indexing.pipeline import IndexingPipeline

                indexable = [
                    h
                    for h in final_hits[: s.enrich_top_k]
                    if not h.extra.get("low_confidence") and h.extra.get("llm_grade", 2) >= 2 and h.final_score >= 0.35
                ]
                if indexable:
                    IndexingPipeline.get().enqueue_background(indexable, source="search")
            except Exception as e:  # noqa: BLE001
                log.debug("background index skipped: %s", e)
        log.info(
            "search %r mode=%s providers=%s results=%d/%d dedup=%d noise=%d %sms %s",
            req.query,
            mode,
            providers_used,
            len(results),
            total_candidates,
            deduped_count,
            filtered_noise_count,
            resp.latency_ms,
            timings,
        )
        return resp

    @staticmethod
    def _shorter_query(pq: ParsedQuery) -> str | None:
        subject = lookup_subject(pq.original)
        if subject:
            return subject.value if subject.value.casefold() != pq.search_query.casefold() else None
        alternatives = [" ".join(pq.core_entities[:2]), *pq.core_entities[:1]]
        words = pq.search_query.split()
        if len(words) > 2:
            alternatives.append(" ".join(words[:2]))
        elif len(words) == 1:
            alternatives.append(" ".join(extract_keywords(pq.search_query, 2)))
        return next((q for q in alternatives if q and q.casefold() != pq.search_query.casefold()), None)

    async def _deep_search(self, req: SearchRequest, key: str, t0: float) -> SearchResponse:
        """Multi-hop Deep Search ('搜得深'): query decomposition -> Hop-1 parallel retrieval &
        enrichment -> adaptive Hop-2 lead discovery (follow-up queries + deeply linked primary
        citations/subpages) -> cross-hop canonical dedup + strict precision rerank."""
        s = get_settings()
        timings: dict[str, int] = {}
        deep_trace: list[dict[str, Any]] = []
        livecrawl = req.livecrawl or s.livecrawl_default

        # 1. Query understanding + sub-query planning -----------------------------------
        t = time.time()
        allow_llm = req.use_llm is not False
        pq = await self.qu.understand(req.query, category=req.category, use_llm=allow_llm and not req.skip_qu_llm, language=req.language)
        if req.include_domains:
            pq.include_domains = list(dict.fromkeys(d.strip().lower() for d in req.include_domains))
        if req.exclude_domains:
            pq.exclude_domains = list(dict.fromkeys(pq.exclude_domains + [d.lower() for d in req.exclude_domains]))
        if req.start_published_date:
            pq.start_date = parse_date(req.start_published_date) or pq.start_date
        if req.end_published_date:
            pq.end_date = parse_date(req.end_published_date) or pq.end_date
        timings["understand"] = int((time.time() - t) * 1000)
        pq = self._enforce_faithful_queries(pq)

        from .intent_guard import build_intent, guard_query, query_faithfulness

        orig_intent = build_intent(pq.original)

        def _keeps_anchor(cand_q: str) -> bool:
            """A generated sub-query must still target the user's original question."""
            return query_faithfulness(cand_q, orig_intent).ok

        # Deep-search follow-ups are sanitized the same way as Agent queries.
        def _safe_followup(cand_q: str) -> str | None:
            return guard_query(cand_q, orig_intent)[0]

        raw_h1 = list(dict.fromkeys([pq.search_query] + list(pq.neural_queries or [])))
        hop1_queries = [q for q in raw_h1 if q == pq.search_query or _keeps_anchor(q)][:3]
        deep_trace.append({"stage": "decompose", "queries": hop1_queries, "entities": pq.core_entities})

        # 2. Hop-1 parallel multi-angle retrieval ---------------------------------------
        t = time.time()
        providers = self.registry.for_query(pq)
        per_provider = max(req.num_results + 4, s.vertical_results_per_provider)

        async def _run_subq(sub_q: str, *, first_pass: bool = False) -> dict[str, list[SearchHit]]:
            sub_pq = replace(
                pq, search_query=sub_q, neural_queries=[sub_q],
                literal_web_query=pq.literal_web_query if first_pass else None,
            )
            sub_provs = self.registry.for_query(sub_pq) if sub_q != pq.search_query else providers
            return await self._gather(sub_provs, sub_pq, per_provider, req.pageno)

        hop1_dicts = await asyncio.gather(*(_run_subq(q, first_pass=i == 0) for i, q in enumerate(hop1_queries)))
        combined_lists: dict[str, list[SearchHit]] = {}
        for idx, d in enumerate(hop1_dicts):
            tag = "" if idx == 0 else f"@hop1_{idx}"
            for src, rows in d.items():
                combined_lists[f"{src}{tag}"] = rows
        timings["hop1_retrieve"] = int((time.time() - t) * 1000)

        # 3. Hop-1 fusion + strict noise gate + canonical dedup + enrich ----------------
        t = time.time()
        hop1_hits, fuse_stats = fuse_with_stats(
            combined_lists,
            pq,
            limit=max(20, req.num_results * 2),
            dedup_canonical=req.dedup_canonical,
            strict_filter=req.strict_filter,
        )
        deduped_count = fuse_stats["deduped_count"]
        filtered_noise_count = fuse_stats["filtered_noise_count"]
        raw_total = sum(len(v) for v in combined_lists.values())
        await self._mark_indexed(hop1_hits[:10])
        need_h1 = [h for h in hop1_hits[:6] if h.text is None]
        if livecrawl != "never" and need_h1:
            await self._enrich(need_h1, timeout=4.5)
        allowed = apply_filters(hop1_hits, pq)
        filtered_noise_count += len(hop1_hits) - len(allowed)
        hop1_hits = allowed
        timings["hop1_enrich"] = int((time.time() - t) * 1000)
        deep_trace.append(
            {
                "stage": "hop1",
                "candidates": raw_total,
                "kept": len(hop1_hits),
                "enriched": sum(bool(h.text and h.extra.get("_read_url") == h.url) for h in hop1_hits),
            }
        )

        # 4. Hop-2 adaptive deep lead expansion (verified aliases, buried citations/PDFs/subpages & new queries)
        t = time.time()
        clues = discover_verified_clues(pq, hop1_hits, orig_intent, max_queries=2, max_links=4)
        if clues.verified_aliases:
            orig_intent = orig_intent.with_verified_aliases(clues.verified_aliases)
        seen_urls = {h.norm_url for h in hop1_hits}
        candidate_links: list[dict[str, str]] = list(clues.buried_links)
        seen_cand: set[str] = {normalize_url(x["url"]) for x in candidate_links if x.get("url")}
        for h in hop1_hits[:6]:
            for bucket in ("citations", "subpages"):
                for item in ((h.links or {}).get(bucket) or [])[:6]:
                    u = (item.get("url") or "").strip()
                    nu = normalize_url(u)
                    if not u.startswith("http") or nu in seen_urls or nu in seen_cand:
                        continue
                    seen_cand.add(nu)
                    candidate_links.append({"url": u, "title": (item.get("title") or url_domain(u))[:100], "kind": bucket})

        followup_queries: list[str] = list(clues.followup_queries)
        drill_urls: list[str] = [x["url"] for x in clues.buried_links[:2] if x.get("url")]
        if allow_llm and s.llm_configured and (hop1_hits or candidate_links):
            from ..llm.client import LLMClient

            h1_lines = [
                f"- {h.title[:90]} ({url_domain(h.url)}): {(h.snippet or (h.text or ''))[:180]}"
                for h in hop1_hits[:6]
            ]
            link_lines = [f"[{i}] {lk['title']} ({lk['url'][:100]})" for i, lk in enumerate(candidate_links[:12])]
            alias_note = f"Verified target aliases discovered: {clues.verified_aliases}\n" if clues.verified_aliases else ""
            plan_prompt = (
                "You are a Deep Search planner for an AI Agent search engine.\n"
                "Review Hop-1 findings and deeply linked candidate URLs. Decide how to dig DEEPER for authoritative primary facts that aren't fully covered yet.\n"
                f"Original query: {req.query}\n"
                f"{alias_note}"
                f"Hop-1 queries already run: {hop1_queries + followup_queries}\n\n"
                "Hop-1 findings:\n" + ("\n".join(h1_lines) or "(none)") + "\n\n"
                "Candidate linked primary pages/citations/subpages:\n" + ("\n".join(link_lines) or "(none)") + "\n\n"
                "Return strict JSON only:\n"
                '{"followup_queries": ["0-2 new razor-sharp follow-up queries that MUST retain the core target entity (NEVER drop the target company/person name or invent unrelated companies!)"], '
                '"drill_indices": [0-3 indices from candidate links worth reading directly]}'
            )
            try:
                client = LLMClient.get()
                plan = await client.chat_json(
                    [{"role": "system", "content": "Output strict JSON only."}, {"role": "user", "content": plan_prompt}],
                    model=getattr(client, "fast_model", None),
                    temperature=0.0,
                    timeout=6.5,
                    max_tokens=240,
                    enable_thinking=False,
                )
                if isinstance(plan, dict):
                    seen_qs = {q.lower().strip() for q in hop1_queries + followup_queries}
                    for fq in plan.get("followup_queries") or []:
                        fqs = str(fq).strip()
                        if len(fqs) < 2:
                            continue
                        safe_q = guard_query(fqs, orig_intent)[0]
                        if safe_q and safe_q.lower() not in seen_qs:
                            seen_qs.add(safe_q.lower())
                            followup_queries.append(safe_q)
                    followup_queries = followup_queries[:3]
                    for idx in plan.get("drill_indices") or []:
                        if isinstance(idx, int) and 0 <= idx < len(candidate_links):
                            drill_urls.append(candidate_links[idx]["url"])
                    drill_urls = list(dict.fromkeys(drill_urls))[:4]
            except Exception as e:  # noqa: BLE001
                log.debug("deep search hop-2 planner skipped: %s", e)
        elif candidate_links and not drill_urls:
            ranked_lk = self._rank_child_links(hop1_hits[0].url if hop1_hits else "", candidate_links, query=pq.search_query, limit=2)
            drill_urls = [x["url"] for x in ranked_lk if x.get("url")]

        # Execute Hop-2 follow-up searches and primary link crawls in parallel
        hop2_lists: dict[str, list[SearchHit]] = {}
        hop2_link_hits: list[SearchHit] = []
        hop2_tasks: list[Any] = [_run_subq(fq) for fq in followup_queries]
        if livecrawl == "never":
            drill_urls = []
        if drill_urls:
            hop2_tasks.append(self._read_citations(drill_urls, pq.original, timeout=5.0, score=0.85))
        if hop2_tasks:
            hop2_res = await asyncio.gather(*hop2_tasks, return_exceptions=True)
            for idx, _fq in enumerate(followup_queries):
                res_d = hop2_res[idx]
                if isinstance(res_d, dict):
                    for src, rows in res_d.items():
                        hop2_lists[f"{src}@hop2_{idx}"] = rows
            if drill_urls and isinstance(hop2_res[-1], list):
                hop2_link_hits = hop2_res[-1]
        timings["hop2_expand"] = int((time.time() - t) * 1000)
        deep_trace.append(
            {
                "stage": "hop2",
                "followup_queries": followup_queries,
                "drilled_urls": [h.url for h in hop2_link_hits],
            }
        )

        # 5. Cross-hop merge + canonical dedup + strict noise removal + graded rerank ---
        t = time.time()
        all_lists = {**combined_lists, **hop2_lists}
        if hop2_link_hits:
            all_lists["deep_citation"] = hop2_link_hits
        providers_used = list(dict.fromkeys(src.split("@")[0] for src, rows in all_lists.items() if rows))
        total_candidates = sum(len(v) for v in all_lists.values())

        # Preserve already-enriched full text across hop1 hits
        enriched_by_url = {h.norm_url: h for h in hop1_hits + hop2_link_hits if h.text}
        merged, final_fuse_stats = fuse_with_stats(
            all_lists,
            pq,
            limit=max(24, req.num_results * 2),
            dedup_canonical=req.dedup_canonical,
            strict_filter=req.strict_filter,
        )
        deduped_count = final_fuse_stats["deduped_count"]
        filtered_noise_count = final_fuse_stats["filtered_noise_count"]
        for h in merged:
            prev = enriched_by_url.get(h.norm_url)
            if prev:
                h.merge(prev)

        need_h2 = [h for h in merged[: max(s.enrich_top_k, req.num_results)] if h.text is None]
        if livecrawl != "never" and need_h2:
            await self._enrich(need_h2[:6], timeout=4.0)
        allowed = apply_filters(merged, pq)
        filtered_noise_count += len(merged) - len(allowed)
        merged = allowed
        if req.dedup_canonical and len(merged) >= 2:
            merged, post_dups = deduplicate_canonical(merged, pq)
            deduped_count += post_dups

        head = merged[: max(18, req.num_results * 2)]
        if req.rerank and head:
            head = await rerank(pq.original, head, llm=allow_llm, pq=pq)
            if any("llm_grade" in h.extra for h in head):
                pre_n = len(head)
                good_hits = [h for h in head if h.extra.get("llm_grade", 1) > 0]
                high_hits = [h for h in good_hits if h.extra.get("llm_grade", 1) >= 2]
                head = high_hits if (req.strict_filter and len(high_hits) >= min(4, req.num_results)) else good_hits
                filtered_noise_count += pre_n - len(head)
            elif req.strict_filter:
                pre_n = len(head)
                head = apply_rerank_floor(head)
                filtered_noise_count += pre_n - len(head)
        timings["rerank_dedup"] = int((time.time() - t) * 1000)

        final_hits = head[: req.num_results]
        if livecrawl != "never" and req.subpages > 0 and final_hits:
            target_q = req.subpage_target or pq.search_query
            await asyncio.gather(
                *(
                    self._attach_subpages(h, query=target_q, max_subpages=min(req.subpages, 5), max_chars=req.text_max_chars or 1500)
                    for h in final_hits[: min(len(final_hits), 4)]
                )
            )
        if req.highlights:
            with_highlights(req.highlight_query or req.query, final_hits, req.highlight_max_chars, req.highlight_items)

        results = [self._to_dict(h, req, pq) for h in final_hits]
        deep_trace.append(
            {
                "stage": "finalize",
                "returned": len(results),
                "deduped": deduped_count,
                "filtered_noise": filtered_noise_count,
            }
        )
        resp = SearchResponse(
            query=req.query,
            results=results,
            manual_search_links=[] if results else [link for p in providers if (link := p.manual_search_link(pq))],
            request_id=key[-16:],
            resolved_query=self._resolved(pq),
            search_type="deep",
            latency_ms=int((time.time() - t0) * 1000),
            timings=timings,
            providers_used=providers_used,
            total_candidates=total_candidates,
            deduped_count=deduped_count,
            filtered_noise_count=filtered_noise_count,
            deep_trace=deep_trace,
        )
        if not req.debug and results:
            cache_set(key, {k: v for k, v in resp.__dict__.items() if k != "cached"}, s.cache_ttl_search)
        if livecrawl != "never" and s.index_on_search and final_hits:
            try:
                from ..indexing.pipeline import IndexingPipeline

                indexable = [
                    h
                    for h in final_hits[: s.enrich_top_k]
                    if not h.extra.get("low_confidence") and h.extra.get("llm_grade", 2) >= 2 and h.final_score >= 0.35
                ]
                if indexable:
                    IndexingPipeline.get().enqueue_background(indexable, source="deep_search")
            except Exception:
                log.warning("background indexing enqueue failed", exc_info=True)
        return resp

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _enforce_faithful_queries(pq: ParsedQuery) -> ParsedQuery:
        """Drop generated query variants that drifted away from the user's original question.

        The precision pipeline (fusion gates, strict filter, graded rerank) is anchored to
        ``pq.search_query`` / ``pq.neural_queries``, so a single drifted variant would make the
        whole pipeline optimise for the wrong target.
        """
        from .intent_guard import build_intent, guard_query

        intent = build_intent(pq.original)
        if not intent.enforceable:
            return pq

        main_q, _ = guard_query(pq.search_query, intent)
        if main_q:
            pq.search_query = main_q

        kept: list[str] = [pq.search_query]
        for cand in pq.neural_queries or []:
            if cand == pq.search_query:
                continue
            # guard_query strips anything the user did not write, so a drifted variant becomes a
            # safe (if less specific) query for the SAME target instead of a different one.
            run_q, _verdict = guard_query(cand, intent)
            if run_q and run_q not in kept:
                kept.append(run_q)
        pq.neural_queries = list(dict.fromkeys(kept))[:4]
        return pq

    async def _gather(self, providers, pq: ParsedQuery, limit: int, pageno: int = 1) -> dict[str, list[SearchHit]]:
        if not providers:
            return {}
        s = get_settings()

        async def run(p):
            try:
                coro = p.search_page(pq, limit, pageno)
                cap = min(s.searxng_timeout, 5.2) + 0.5 if p.name == "searxng" else min(s.provider_timeout, 5.0) + 0.5
                return p.name, await asyncio.wait_for(coro, timeout=cap)
            except asyncio.CancelledError:
                return p.name, []
            except TimeoutError:
                log.warning("provider %s timed out", p.name)
                return p.name, []
            except Exception as e:  # noqa: BLE001
                log.warning("provider %s failed: %s", p.name, e)
                return p.name, []

        t_start = time.monotonic()
        has_searxng = any(p.name == "searxng" for p in providers)
        task_map = {asyncio.create_task(run(p)): p.name for p in providers}
        pending = set(task_map.keys())
        pairs: list[tuple[str, list[SearchHit]]] = []
        eligible_urls: set[str] = set()
        subject = lookup_subject(pq.original)
        matching_urls: set[str] = set()
        searxng_done = not has_searxng

        # Straggler-proof progressive gather: never let a single slow/throttled secondary upstream
        # stall the entire search once our primary engines already delivered ample candidates.
        while pending:
            done, pending = await asyncio.wait(pending, timeout=0.35, return_when=asyncio.FIRST_COMPLETED)
            for tk in done:
                pname, phits = tk.result()
                pairs.append((pname, phits))
                # Off-domain rows cannot fill a scoped request or justify cancelling a slower index.
                eligible = apply_filters(phits, pq) if pq.include_domains or pq.exclude_domains else phits
                eligible_urls.update(h.url for h in eligible)
                if subject:
                    matching_urls.update(h.url for h in eligible if subject.evidence_fields(
                        url=h.url, title=h.title, author=h.author or "", snippet=h.snippet, text=h.text or "",
                        work=h.extra.get("work"),
                    ))
                if pname == "searxng":
                    searxng_done = True
            elapsed = time.monotonic() - t_start
            if (
                pending
                and searxng_done
                and len(pairs) >= min(2, len(providers))
                and len(matching_urls if subject else eligible_urls) >= max(14, limit)
                and elapsed >= 1.9
            ):
                grace_done, still_pending = await asyncio.wait(pending, timeout=0.30)
                for tk in grace_done:
                    pairs.append(tk.result())
                for tk in still_pending:
                    log.debug("cancelling slow straggler provider %s after %.2fs", task_map.get(tk), time.monotonic() - t_start)
                    tk.cancel()
                if still_pending:
                    await asyncio.gather(*still_pending, return_exceptions=True)
                break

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

    async def _verify_lookup_leads(
        self, pools: list[dict[str, list[SearchHit]]], pq: ParsedQuery, subject: LookupSubject | None,
    ) -> list[SearchHit]:
        """On a miss, read a bounded batch of URLs independently returned for the same subject."""
        settings = get_settings()
        budget = min(settings.rescue_max_hits, settings.enrich_top_k)
        if budget <= 0:
            return []
        votes: dict[str, set[str]] = {}
        best: dict[str, SearchHit] = {}
        for pool in pools:
            for source, rows in pool.items():
                # Rewrites and language variants of the same index count once.
                engine = source_engine(source)
                if engine == "neural":
                    continue
                for h in rows:
                    try:
                        url = h.norm_url
                        path = urlsplit(url).path
                    except ValueError as exc:
                        log.debug("discarding malformed candidate address: %s", exc)
                        continue
                    if not url or not path.strip("/"):
                        continue
                    votes.setdefault(url, set()).add(engine)
                    if url not in best or h.rank < best[url].rank:
                        best[url] = h
        agreed = sorted((u for u in votes if len(votes[u]) > 1), key=lambda u: (-len(votes[u]), best[u].rank, u))
        leads = apply_filters([best[u] for u in agreed], pq)[:budget]
        if not leads:
            return []
        pages = await self._fetch_pages_with_deadline([h.url for h in leads], settings.enrich_time_budget)

        async def verify(page) -> SearchHit | None:
            if not page.ok:
                return None
            url = page.final_url or page.url
            extracted = await asyncio.to_thread(extract_page, page)
            if not extracted.ok:
                return None
            media = extracted.compact_media(pq.original)
            labels = [label for image in media.get("images", []) for label in image_labels(image, url)]
            if subject and not subject.evidence_fields(url=url, title=extracted.title, author=extracted.author or "",
                    snippet=extracted.description or "", text=extracted.text, highlights=labels, work=extracted.extra.get("work")):
                return None
            return SearchHit(
                url=url, title=extracted.title, snippet=extracted.description or "", text=extracted.text,
                author=extracted.author, published_date=parse_date(extracted.published_date),
                source="verified_page", sources=sorted(votes.get(normalize_url(page.url), ())),
                media=media, links=extracted.compact_links(), extra={**extracted.extra, "_read_url": url},
            )

        order = {h.norm_url: n for n, h in enumerate(leads)}
        pages.sort(key=lambda page: order.get(normalize_url(page.url), len(order)))
        checks = await asyncio.gather(*(verify(page) for page in pages))
        return [hit for hit in checks if hit is not None]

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
                        h.extra["_read_url"] = pl.get("url") or h.url
                    if not h.author and pl.get("author"):
                        h.author = pl["author"]
                    if not h.published_date and pl.get("published"):
                        h.published_date = pl["published"]
                    if (not h.category or h.category == "general") and pl.get("category"):
                        h.category = pl["category"]
                    pl_extra = pl.get("extra") or {}
                    if pl_extra.get("work"):
                        h.extra.setdefault("work", pl_extra["work"])
                    if pl_extra.get("media"):
                        h.media = merge_media(h.media or {}, pl_extra["media"])
                    if not h.links and pl_extra.get("links"):
                        h.links = pl_extra["links"]
                    if not h.outline and pl_extra.get("outline"):
                        h.outline = pl_extra["outline"]
        except Exception as e:  # noqa: BLE001
            log.debug("mark_indexed skipped: %s", e)

    @staticmethod
    async def _read_citations(urls: list[str], query: str, *, timeout: float, score: float) -> list[SearchHit]:
        pages = await fetch_many(urls, timeout=timeout, respect_robots=None)
        extracted = await asyncio.gather(
            *(asyncio.to_thread(extract_page, page) for page in pages if page.ok), return_exceptions=True,
        )
        hits: list[SearchHit] = []
        for ex in extracted:
            if not isinstance(ex, Extracted) or not ex.ok:
                continue
            hits.append(SearchHit(
                url=ex.url, title=ex.title or ex.url, snippet=truncate_chars(ex.description or ex.text, 340),
                source="deep_citation", sources=["deep_citation"], score=score, fused_score=0.055,
                published_date=parse_date(ex.published_date) if ex.published_date else None,
                category=guess_category(ex.url, ex.title, ex.text[:300]), lang=ex.lang, author=ex.author,
                text=ex.text, media=ex.compact_media(query), links=ex.compact_links(max_citations=8, max_subpages=8),
                outline=ex.outline[:16], extra={**ex.extra, "deep_hop": 2, "_read_url": ex.url},
            ))
        return hits

    @staticmethod
    async def _fetch_pages_with_deadline(urls: list[str], timeout: float) -> list[Any]:
        """Fetch pages concurrently and keep every page that finished before ``timeout``.

        ``fetch_many`` only resolves once the slowest URL settles, so a single stalled host used to
        discard the whole batch (every ``includeText`` page came back empty). Per-URL tasks plus
        ``asyncio.wait`` keep the completed pages and cancel the stragglers instead.
        """
        if not urls:
            return []
        tasks = [asyncio.create_task(fetch_one(u, timeout=timeout)) for u in urls]
        done, pending = await asyncio.wait(tasks, timeout=timeout)
        pages: list[Any] = []
        for task in done:
            try:
                page = task.result()
            except Exception as e:  # noqa: BLE001 - a failed URL must not drop the others
                log.debug("enrich fetch failed: %s", e)
                continue
            if page is not None:
                pages.append(page)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
            log.info("enrichment deadline hit: kept %d/%d pages", len(pages), len(urls))
        return pages

    async def _enrich(self, hits: list[SearchHit], timeout: float | None = None) -> None:
        from ..indexing.classifier import CategoryClassifier

        s = get_settings()
        urls = [h.url for h in hits]
        budget = min(timeout or s.fetch_timeout, s.enrich_time_budget)
        pages = await self._fetch_pages_with_deadline(urls, budget)
        # Deadlines return completions out of order. Join by the exact requested URL
        # so two requests that land on the same page cannot borrow each other's response.
        by_url = {p.url: p for p in pages}
        clf = CategoryClassifier.get()
        # Extract DOM/text across all fetched pages in parallel across the threadpool
        ok_fps: list[tuple[int, Any]] = []
        for idx_h, h in enumerate(hits):
            fp = by_url.get(h.url)
            # The HTTP destination is known even when no readable text can be extracted.
            if fp and fp.final_url and fp.final_url != h.url:
                h.extra.setdefault("redirect_from", h.url)
                h.url = fp.final_url
            if fp and fp.ok:
                ok_fps.append((idx_h, fp))
        extracted_list = (
            await asyncio.gather(*(asyncio.to_thread(extract_page, fp) for _, fp in ok_fps))
            if ok_fps
            else []
        )
        ex_by_idx = {idx_h: (fp, ex) for (idx_h, fp), ex in zip(ok_fps, extracted_list, strict=True)}

        for idx_h, h in enumerate(hits):
            pair = ex_by_idx.get(idx_h)
            if pair is not None:
                fp, ex = pair
                if ex.ok:
                    h.text = ex.text
                    h.extra["_read_url"] = ex.url
                    if not h.title or len(h.title) < 4:
                        h.title = ex.title
                    h.author = h.author or ex.author
                    if h.published_date is None and ex.published_date is not None:
                        h.published_date = (
                            ex.published_date
                            if isinstance(ex.published_date, date)
                            else parse_date(str(ex.published_date))
                        )
                    h.lang = h.lang or ex.lang
                    # The output boundary ranks this bounded DOM pool for the actual query.
                    ex_media = ex.media
                    if ex_media:
                        h.media = merge_media(h.media or {}, ex_media)
                    h.links = ex.compact_links(max_citations=10, max_subpages=10) or h.links
                    h.outline = ex.outline[:16] if ex.outline else h.outline
                    if not h.category or h.category == "general":
                        h.category = clf.classify_one(fp.final_url or h.url, h.title, ex.text[:500])
                    if ex.extra.get("work"):
                        h.extra["work"] = ex.extra["work"]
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
        subject = lookup_subject(pq.original) if pq else None
        if subject and h.text and not subject.evidence_fields(
            url=h.url, title=h.title, author=h.author or "", snippet=d["snippet"], highlights=h.highlights or (),
        ):
            excerpt = subject.excerpt(h.text, s.highlight_max_chars * 2)
            if excerpt:
                d["snippet"] = excerpt
        if req.highlights:
            d["highlights"] = h.highlights or []
            d["highlight_source"] = ("page" if h.text and h.extra.get("_read_url") == h.url
                                     else "provider") if d["highlights"] else None
        if req.include_text:
            d["text"] = truncate_chars(h.text or "", max_chars) if h.text else None
        if req.include_media and h.media:
            d["media"] = dict(h.media)
            if h.media.get("images"):
                d["media"]["images"] = ranked_images(h.media["images"], h.url, req.query)[:15]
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
                    "authority_tier",
                    "authority_label",
                    "authority_score",
                    "duplicate_count",
                    "also_seen_on",
                    "relevance_cov",
                    "matched_anchors",
                    "matched_clues",
                    "work",
                    "deep_hop",
                    "low_confidence",
                    "redirect_from",
                )
                and v is not None
            }
            if keep:
                d["extra"] = keep
            if h.extra.get("authority_tier"):
                d["authority"] = {
                    "tier": h.extra.get("authority_tier"),
                    "label": h.extra.get("authority_label"),
                    "score": h.extra.get("authority_score"),
                }
            if h.extra.get("duplicate_count"):
                d["duplicate_count"] = h.extra.get("duplicate_count")
                if h.extra.get("also_seen_on"):
                    d["also_seen_on"] = h.extra.get("also_seen_on")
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
        pages = await fetch_many(urls, timeout=4.5, respect_robots=None)
        sub_out: list[dict[str, Any]] = []
        for u, fp in zip(urls, pages, strict=True):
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
                    "media": ex.compact_media(query or ""),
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
        fp = await fetch_one(url, timeout=6.5, respect_robots=None)
        ex: Extracted | None = None
        if fp.ok:
            ex = await asyncio.to_thread(extract_page, fp)
            # Clean fallback for public client-rendered JS SPA pages (e.g. React/Vue/Next.js docs)
            if (not ex.ok or len(ex.text) < 180) and fp.is_html and looks_like_spa_shell(fp.text()):
                rendered = await fetch_rendered_dom(fp.final_url or url, timeout=7.5)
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
                **({"work": pl_extra["work"]} if pl_extra.get("work") else {}),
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
                **({"work": ex.extra["work"]} if ex.extra.get("work") else {}),
                "description": ex.description,
                "text": truncate_chars(ex.text, max_chars),
                "highlights": make_highlights(ex.text, query, 300) if query else [],
                "outline": ex.outline,
                "media": ex.compact_media(query or ""),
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
                child_fps = await fetch_many(child_urls, timeout=6.0, respect_robots=None)
                for u_child, cfp in zip(child_urls, child_fps, strict=True):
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
                            "author": cex.author,
                            **({"work": cex.extra["work"]} if cex.extra.get("work") else {}),
                            "category": CategoryClassifier.get().classify_one(fu, cex.title, cex.text[:400]),
                            "published_date": cex.published_date,
                            "snippet": truncate_chars(cex.description or cex.text, 280),
                            "text": truncate_chars(cex.text, min(max_chars, 2500)),
                            "highlights": make_highlights(cex.text, query, 240, max_items=2) if query else [],
                            "outline": cex.outline[:10],
                            "media": cex.compact_media(query or ""),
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
            fp = await fetch_one(url, respect_robots=None)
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
        highlight_max_chars: int | None = None,
        highlight_items: int = 3,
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
        # Search dedup keys can collapse distinct resources. Bind reads by input position.
        out: list[dict] = []
        passage_size = s.highlight_max_chars if highlight_max_chars is None else highlight_max_chars
        live = livecrawl or "preferred"
        if live == "never":
            for u in urls:
                pl = await asyncio.to_thread(store.get_page, u)
                out.append(
                    self._content_from_payload(pl, u, text_max_chars, highlights_query, with_text, with_highlights_flag, with_media, with_links, passage_size, highlight_items)
                    if pl
                    else {"url": u, "error": "not in index (livecrawl=never)"}
                )
        elif urls:
            pages = await fetch_many(urls, respect_robots=None)
            for u, fp in zip(urls, pages, strict=True):
                if not fp.ok:
                    pl = await asyncio.to_thread(store.get_page, u)
                    if pl:
                        out.append(self._content_from_payload(
                            pl, u, text_max_chars, highlights_query, with_text, with_highlights_flag, with_media, with_links, passage_size, highlight_items
                        ))
                        continue
                    out.append({"url": u, "error": fp.error or f"http {fp.status}"})
                    continue
                ex = await asyncio.to_thread(extract_page, fp)
                if not ex.ok:
                    out.append({"url": u, "error": "extraction failed", "title": ex.title})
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
                        ex.text, highlights_query or "", passage_size, highlight_items
                    )
                if with_media:
                    d["media"] = ex.compact_media(highlights_query or "")
                if with_links:
                    d["links"] = ex.compact_links()
                if subpages > 0 and ex.links.get("subpages"):
                    tmp_hit = SearchHit(url=fp.final_url or u, title=ex.title, links=ex.links)
                    await self._attach_subpages(tmp_hit, query=subpage_target or highlights_query, max_subpages=min(subpages, 8))
                    if tmp_hit.subpages:
                        d["subpages"] = tmp_hit.subpages
                out.append(d)
        for u, item in zip(urls, out, strict=True):
            if item["url"] != u:
                item["requested_url"] = u
            if item.get("highlights"):
                item["highlight_source"] = "index" if item.get("indexed") else "page"
        return out

    def _content_from_payload(self, pl: dict, u: str, max_chars, hq, with_text, with_hl, with_media=True, with_links=True,
                              passage_size: int | None = None, highlight_items: int = 3) -> dict:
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
            d["highlights"] = make_highlights(pl.get("text") or pl.get("summary") or "", hq or "",
                                              s.highlight_max_chars if passage_size is None else passage_size, highlight_items)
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
