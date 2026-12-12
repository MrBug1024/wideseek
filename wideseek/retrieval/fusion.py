"""Weighted reciprocal rank fusion, canonical deduplication, diversity and request filters."""
from __future__ import annotations

import logging
import math
import re
from collections import defaultdict
from dataclasses import replace
from urllib.parse import unquote, urlsplit

from ..config import get_settings
from ..models import ParsedQuery, SearchHit, source_engine
from ..net_guard import check_url_static
from ..utils import url_domain
from .quality import technical_query_terms, technical_source

log = logging.getLogger("wideseek.fusion")

# Categories where strict hard-filtering is appropriate (narrow verticals); broad/cross-cutting intents use soft boosting
_HARD_FILTER_CATS = {"research paper", "github", "pdf", "video", "patent", "dataset", "jobs"}


def wants_corp_registry(pq: ParsedQuery) -> bool:
    return pq.category == "company" or pq.intent == "company"


_YEAR = re.compile(r"(?<![a-z0-9])(?:19|20)\d{2}(?![a-z0-9])", re.I)
# FY is the compact identifier for a fiscal period. Prefer that explicit
# identifier to incidental four-digit numbers elsewhere in a headline.
_FISCAL_YEAR = re.compile(r"(?<![a-z0-9])fy[ ’'-]?(\d{4}|\d{2})(?!\d)", re.I)


def _named_years(text: str) -> set[str]:
    return set(_FISCAL_YEAR.findall(text)) or set(_YEAR.findall(text))


def _matches_year(hit: SearchHit, requested: set[str]) -> bool:
    # Path as fallback only. A URL's publication year or numeric tracking parameter
    # must not override the reporting period stated in the headline.
    years = _named_years(hit.title) or _named_years(urlsplit(hit.url).path)
    return not years or any(a.endswith(b) or b.endswith(a) for a in years for b in requested)


def _reconcile_publisher_links(lists: dict[str, list[SearchHit]]) -> None:
    """Match opaque feed entries to an unambiguous article returned by another source."""
    unresolved = [h for hits in lists.values() for h in hits if h.extra.get("unresolved_publisher")]
    if not unresolved:
        return
    by_host: dict[str, list[SearchHit]] = defaultdict(list)
    for hits in lists.values():
        for h in hits:
            if h.title and not h.extra.get("unresolved_publisher"):
                by_host[url_domain(h.url)].append(h)
    for h in unresolved:
        publisher = h.extra["unresolved_publisher"]
        suffix = f" - {h.author}".casefold() if h.author else ""
        title = h.title.casefold().removesuffix(suffix).strip()
        matches = {
            cand.norm_url: cand.url for host, candidates in by_host.items()
            if host == publisher or host.endswith("." + publisher)
            for cand in candidates
            if cand.title.casefold().removesuffix(suffix).strip() == title and urlsplit(cand.url).path.strip("/")
        }
        if len(matches) == 1:
            try:
                url = check_url_static(next(iter(matches.values())))
            except ValueError as exc:
                log.debug("ignoring invalid publisher article: %s", exc)
                continue
            h.extra["redirect_from"] = h.url
            h.extra.pop("unresolved_publisher")
            h.url = url


def fuse_with_stats(
    lists: dict[str, list[SearchHit]],
    pq: ParsedQuery,
    limit: int,
    *,
    dedup_canonical: bool = True,
    strict_filter: bool = True,
) -> tuple[list[SearchHit], dict[str, int]]:
    """Weighted Reciprocal Rank Fusion + authority/originality calibration +
    canonical content deduplication + strict noise gating + domain diversity."""
    from .quality import authority_profile, competing_titles, deduplicate_canonical, filter_irrelevant_hits

    s = get_settings()
    k = s.rrf_k
    by_url: dict[str, SearchHit] = {}
    votes: dict[str, dict[str, float]] = defaultdict(dict)
    # Enrichment and reranking mutate hits. Keep the provider lists and their
    # original ranks intact for a second fusion pass after a retry or deep hop.
    lists = {src: [replace(h, extra=h.extra.copy(), sources=[]) for h in hits] for src, hits in lists.items()}
    _reconcile_publisher_links(lists)
    raw_url_dups = 0
    for provider_name, hits in sorted(lists.items()):
        base = provider_name.partition("@")[0]
        engine = source_engine(base)
        w = s.source_weights.get(provider_name, s.source_weights.get(base, s.source_weights.get(engine, 1.0)))
        for h in hits:
            if not h.url or not h.url.startswith("http"):
                continue
            # Crossref's content-negotiation REST route identifies the work by DOI.
            # Expose its landing identifier for unscoped queries, not the API response.
            try:
                parts = urlsplit(h.url)
                _ = parts.port  # Reject an invalid authority before dedup parses it again.
            except ValueError as exc:
                log.debug("discarded malformed provider address: %s", exc)
                continue
            if parts.hostname == "api.crossref.org" and not pq.include_domains:
                work = re.fullmatch(r"/(?:v\d+/)?works/(10\.\d{4,9}/.+?)/transform(?:/[^/]*)?", unquote(parts.path), re.I)
                if work:
                    h.url = "https://doi.org/" + work[1]
            u = h.norm_url
            if u in by_url:
                by_url[u].merge(h)
                raw_url_dups += 1
            else:
                by_url[u] = h
            contribution = w / (k + h.rank + 1)
            if engine not in votes[u]:
                by_url[u].sources.append(base)
                votes[u][engine] = contribution
            else:
                votes[u][engine] = max(votes[u][engine], contribution)

    merged = list(by_url.values())
    want_images = pq.category == "image" or "images" in (pq.verticals or [])
    tech_terms = technical_query_terms(pq)
    query_years = set() if pq.start_date or pq.end_date else _named_years(pq.original)

    for h in merged:
        # Local neural cache corroboration gets half weight so stale cached pages never drown fresh primary docs
        contributions = votes[h.norm_url]
        has_neural = "neural" in contributions
        live_sources = len(contributions) - int(has_neural)
        extra_sources = max(0, live_sources - 1) + (0.45 if has_neural and live_sources else 0.0)
        h.extra["_index_rrf"] = sum(contributions.values())
        h.fused_score = sum(contributions.values()) + s.multi_source_boost * extra_sources
        h.fused_score += _popularity_bonus(h)
        prof = authority_profile(h, pq)
        h.extra["authority_tier"] = prof.tier
        h.extra["authority_label"] = prof.label
        h.extra["authority_score"] = round(prof.score, 3)

        # Authority & originality calibration: reward official/primary sources, demote syndicated reposts
        if prof.is_official_entity:
            h.fused_score += 0.065
        elif prof.tier == "primary":
            h.fused_score += 0.022
        elif prof.tier == "authoritative":
            h.fused_score += 0.012
        elif prof.tier == "aggregator":
            h.fused_score *= 0.72
        if prof.is_redirect_wrapper:
            h.fused_score *= 0.75

        if pq.category and pq.category != "general" and h.category == pq.category:
            h.fused_score += 0.035
        if want_images and (h.media or {}).get("images"):
            h.fused_score += 0.06
        # Core entity match bonus in title/snippet
        if pq.core_entities:
            blob = f"{h.title} {h.snippet}".lower()
            ent_hits = sum(1 for e in pq.core_entities if e.lower() in blob)
            if ent_hits:
                h.fused_score += 0.03 * (ent_hits / len(pq.core_entities))
        if tech_terms:
            kind = technical_source(h, pq, tech_terms)
            if kind == "repo":
                h.fused_score += s.tech_repo_root_bonus
            elif kind:
                h.fused_score += s.tech_official_doc_bonus
        if query_years and not _matches_year(h, query_years):
            h.fused_score *= s.year_mismatch_penalty

    merged.sort(key=lambda h: -h.fused_score)
    pre_filter = len(merged)
    merged = apply_filters(merged, pq)
    filtered_domain_spam = pre_filter - len(merged)

    # Strict relevance precision gate (runs even in fast mode — drops completely unrelated noise!)
    filtered_irrelevant = 0
    if strict_filter and len(pq.search_query.strip()) >= 2:
        cleaned, dropped_rel = filter_irrelevant_hits(merged, pq, strict=True, rescue_limit=limit)
        # Keep cleaned even if smaller than limit (precision > padding with garbage!)
        merged = cleaned
        filtered_irrelevant = dropped_rel

    # Content-level canonical deduplication: collapse syndicated reposts to the single best original source
    deduped_content = 0
    if dedup_canonical and len(merged) >= 2:
        merged, deduped_content = deduplicate_canonical(merged, pq)

    if want_images:
        # A thumbnail alone cannot outrank a page matching more of the requested subject.
        merged.sort(key=lambda h: (-float(h.extra.get("anchor_coverage", 0)), -h.final_score, -h.fused_score))

    if strict_filter and any(h.extra.get("matched_clues") for h in merged):
        merged.sort(key=lambda h: -len(h.extra.get("matched_clues") or ()))

    conflicts = competing_titles(merged, pq.original)
    if conflicts:
        merged.sort(key=lambda h: h.url in conflicts)

    # Give independent hosts a turn before backfilling repeated hosts.
    if not pq.include_domains:
        diverse: list[SearchHit] = []
        dom_counts: dict[str, int] = defaultdict(int)
        overflow: list[SearchHit] = []
        for h in merged:
            dom = url_domain(h.url)
            if dom_counts[dom] >= 2:
                overflow.append(h)
                continue
            dom_counts[dom] += 1
            diverse.append(h)
        diverse.extend(overflow[:max(0, limit - len(diverse))])
        merged = diverse

    for i, h in enumerate(merged):
        h.rank = i
    stats = {
        "raw_url_dups": raw_url_dups,
        "content_dups": deduped_content,
        "deduped_count": raw_url_dups + deduped_content,
        "filtered_noise_count": filtered_domain_spam + filtered_irrelevant,
    }
    return merged[:limit], stats


def fuse(
    lists: dict[str, list[SearchHit]],
    pq: ParsedQuery,
    limit: int,
    *,
    dedup_canonical: bool = True,
    strict_filter: bool = True,
) -> list[SearchHit]:
    """Weighted Reciprocal Rank Fusion with canonical deduplication, noise gating & domain diversity."""
    hits, _ = fuse_with_stats(
        lists,
        pq,
        limit,
        dedup_canonical=dedup_canonical,
        strict_filter=strict_filter,
    )
    return hits


def _popularity_bonus(h: SearchHit) -> float:
    ex = h.extra or {}
    for key, scale in (("citations", 5000.0), ("stars", 50000.0), ("points", 1000.0)):
        v = ex.get(key)
        if isinstance(v, (int, float)) and v > 0:
            return 0.02 * min(1.0, math.log10(1 + v) / math.log10(1 + scale))
    return 0.0


def apply_filters(
    hits: list[SearchHit],
    pq: ParsedQuery,
    include_domains: list[str] | None = None,
    exclude_domains: list[str] | None = None,
    category: str | None = None,
    start_date=None,
    end_date=None,
) -> list[SearchHit]:
    inc = [d.lower() for d in (include_domains or pq.include_domains or [])]
    exc = [d.lower() for d in (exclude_domains or pq.exclude_domains or [])]
    cat = category or pq.category
    start = start_date or pq.start_date
    end = end_date or pq.end_date
    out = []
    for h in hits:
        dom = url_domain(h.url)
        try:
            check_url_static(h.url, allow_private=get_settings().fetch_allow_private_hosts)
        except ValueError as error:
            log.debug("discarded invalid result address: %s", error)
            continue
        if inc and not any(dom == d or dom.endswith("." + d) for d in inc):
            continue
        if exc and any(dom == d or dom.endswith("." + d) for d in exc):
            continue
        if (pq.explicit_category or category) and cat in _HARD_FILTER_CATS and h.category not in (None, "general", cat):
            continue
        if (start or end) and h.published_date:
            pd = h.published_date
            if isinstance(pd, str):
                from ..utils import parse_date as _pd

                pd = _pd(pd[:10])
            if pd is not None:
                if start and pd < start:
                    continue
                if end and pd > end:
                    continue
        out.append(h)
    return out
