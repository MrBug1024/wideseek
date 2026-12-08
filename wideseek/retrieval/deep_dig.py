"""Clue-driven Deep Web Excavation & Co-Referent Entity Discovery ('挖得深 · 验得准').

How WideSeek differs from surface search engines (Baidu / Google):
1. Surface SERPs only match shallow title/snippet keywords; if an entity is referred to by its full
   registered legal name, canonical specification ID (PEP/RFC/DOI/arXiv), or buried on an internal
   subpage / cited primary URL / PDF attachment, surface search misses it or forces the user to hunt
   through 100 noisy links.
2. ``discover_verified_clues`` inspects Hop-1 verified hits (snippets + live-crawled full texts +
   outbound citation links + internal subpages + downloadable PDFs) and deterministically extracts:
   - **Verified Co-Referent Aliases** (ONLY from sentences where the user's own anchors co-occur,
     so it NEVER drifts to unrelated entities B/C/D!), e.g. discovering full registered company name
     "贵州人和致远数据服务有限责任公司" from short brand "人和数据", or "PEP 703" from "Python 3.13 free-threaded".
   - **Targeted Deep Excavation Queries** (exact quoted multi-anchor queries + verified canonical
     alias queries) that stay 100% faithful to the user's target.
   - **Buried Primary Links** (high-authority outbound citations, official specs, Baike/LinkedIn/bio
     pages, PDFs, and deep internal `/docs`, `/team`, `/about`, `/paper` subpages) ranked by anchor
     relevance and source authority.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlsplit

from ..extraction.chunker import split_sentences
from ..keywords import tokenize_for_match
from ..models import ParsedQuery, SearchHit
from ..utils import normalize_url, url_domain
from .intent_guard import IntentSpec, guard_query
from .quality import (
    _COMPOUND_BRAND_SUFFIXES_Q,
    _NON_ALNUM_CJK_RE,
    _PRIMARY_EXACT_OR_SUFFIX,
    _SPACED_SPEC_RE,
    _anchor_matches_text,
    _dom_matches,
    extract_query_anchors,
    extract_zh_company_info,
)

_DEEP_PATH_SIGNAL_RE = re.compile(
    r"/(?:docs?|documentation|spec|specs|pep-\d+|rfc\d+|abs|pdf|paper|whitepaper|report|"
    r"about|team|people|person|leader|executive|profile|bio|faculty|member|detail|item|in)/",
    re.I,
)
_LOW_VALUE_LINK_RE = re.compile(
    r"(^https?://(?:www\.)?(?:baidu|sogou|so|bing|google)\.[a-z.]+/(?:s|search|link)\?|"
    r"/(?:login|signin|signup|register|privacy|terms|cookie|help|feedback|contact|advertise|download-app)\b|"
    r"author\.baidu\.com|beian\.miit\.gov\.cn)",
    re.I,
)
_ARXIV_INLINE_RE = re.compile(r"\barXiv:\s*(\d{4}\.\d{4,5})\b", re.I)


@dataclass
class DeepClues:
    verified_aliases: list[str] = field(default_factory=list)
    followup_queries: list[str] = field(default_factory=list)
    buried_links: list[dict[str, str]] = field(default_factory=list)
    official_domains: list[str] = field(default_factory=list)


def discover_verified_clues(
    pq: ParsedQuery,
    hits: list[SearchHit],
    intent: IntentSpec,
    *,
    max_queries: int = 2,
    max_links: int = 4,
) -> DeepClues:
    """Deterministically mine co-referent entity aliases, follow-up deep queries, and buried primary URLs
    strictly from anchor-verified Hop-1 evidence."""
    clues = DeepClues()
    spec = extract_query_anchors(pq)
    seen_urls = {h.norm_url for h in hits if h.url}

    # Existing company names & spec IDs already written by the user
    known_full_companies = {c["full"] for c in spec.companies}
    known_norms = {_NON_ALNUM_CJK_RE.sub("", (pq.original or "").lower())}

    verified_aliases: list[str] = []
    seen_alias: set[str] = set()

    def _add_alias(val: str) -> None:
        v = (val or "").strip()
        nv = _NON_ALNUM_CJK_RE.sub("", v.lower())
        if len(v) < 3 or not nv or nv in seen_alias or nv in known_norms:
            return
        seen_alias.add(nv)
        verified_aliases.append(v)

    # 1. Scan verified hits for co-referent canonical names in sentences that match ALL user anchors
    brand_stems: list[str] = []
    for d in spec.distinctive_terms:
        if len(d) == 4 and any(d.endswith(sfx) for sfx in _COMPOUND_BRAND_SUFFIXES_Q):
            brand_stems.append(d[:2])
        elif re.fullmatch(r"[\u4e00-\u9fff]{2,4}", d):
            brand_stems.append(d[:2])
    for c in spec.companies:
        if c.get("brand"):
            brand_stems.append(c["brand"])

    for h in hits[:8]:
        passage_pool = [h.title or "", h.snippet or ""]
        if h.text:
            passage_pool.extend(split_sentences(h.text[:4000])[:30])
        for sent in passage_pool:
            if not sent or len(sent) < 6:
                continue
            s_low = sent.lower()
            s_norm = _NON_ALNUM_CJK_RE.sub("", s_low)
            if spec.distinctive_terms:
                matched = [
                    d for d in spec.distinctive_terms
                    if _anchor_matches_text(d, s_low, s_norm, spec.is_culinary_query)
                ]
                # Require strong anchor co-occurrence in the EXACT SAME sentence to prevent entity drift!
                need_n = min(2, len(spec.distinctive_terms))
                if len(matched) < need_n:
                    continue

            # a) Co-referent full Chinese legal company name sharing the user's brand stem
            for comp in extract_zh_company_info(sent):
                full = comp["full"]
                brand = comp["brand"]
                if full in known_full_companies:
                    continue
                if brand_stems and any(st in brand or brand in st or st in full for st in brand_stems):
                    _add_alias(full)
                    if len(brand) >= 2:
                        _add_alias(brand)

            # b) Co-referent canonical technical spec IDs (PEP / RFC / arXiv ID) mentioned alongside user's topic
            for m_sp in _SPACED_SPEC_RE.finditer(sent):
                spec_tag = f"{m_sp.group(1).upper()} {m_sp.group(2)}"
                _add_alias(spec_tag)
            for m_ax in _ARXIV_INLINE_RE.finditer(sent):
                _add_alias(f"arXiv {m_ax.group(1)}")

        # Track official entity domains discovered in Hop-1
        if h.extra.get("authority_label") == "官方来源":
            dom = url_domain(h.url)
            if dom and dom not in clues.official_domains:
                clues.official_domains.append(dom)

    clues.verified_aliases = verified_aliases[:6]
    updated_intent = intent.with_verified_aliases(clues.verified_aliases) if intent.enforceable else intent

    # 2. Construct deterministic, strictly anchored deep excavation queries
    existing_qs = {(pq.search_query or "").lower().strip()} | {q.lower().strip() for q in (pq.neural_queries or [])}
    followups: list[str] = []

    def _push_query(raw_cand: str) -> None:
        cand = re.sub(r"\s+", " ", (raw_cand or "")).strip()
        if not cand or cand.lower() in existing_qs:
            return
        if updated_intent.enforceable:
            safe_q, _ = guard_query(cand, updated_intent)
            if not safe_q or safe_q.lower() in existing_qs:
                return
            cand = safe_q
        existing_qs.add(cand.lower())
        followups.append(cand)

    # Strategy 2a: Full verified legal/canonical alias + secondary target anchor(s)
    # e.g. "人和数据江南" -> discovers "贵州人和致远数据服务有限责任公司" -> queries "贵州人和致远数据服务有限责任公司 江南"
    if clues.verified_aliases:
        top_alias = clues.verified_aliases[0]
        alias_norm = _NON_ALNUM_CJK_RE.sub("", top_alias.lower())
        other_anchors: list[str] = []
        for a in (intent.anchors or spec.distinctive_terms):
            an = _NON_ALNUM_CJK_RE.sub("", a.lower())
            if not an or an in alias_norm:
                continue
            # Skip short brand ("人和数据") when top_alias ("贵州人和致远数据服务有限责任公司") already expands it
            if _anchor_matches_text(a, top_alias.lower(), alias_norm, spec.is_culinary_query):
                continue
            other_anchors.append(a)
        facets = [f for f in (intent.facets[:2] if intent.facets else []) if f not in top_alias and f not in ("数据", "公司", "企业")]
        tail = " ".join((other_anchors[:2] + facets[:1]))
        _push_query(f"{top_alias} {tail}".strip())

    # Strategy 2b: Exact-quoted multi-anchor query when Hop-1 hits are sparse (<3) and query wasn't already quoted
    if len(hits) < 3 and not spec.quoted_phrases and len(spec.distinctive_terms) >= 2:
        q_anchors = (list(intent.anchors) if intent.anchors else spec.distinctive_terms)[:2]
        quoted_q = " ".join(f'"{a}"' for a in q_anchors if len(a) >= 2)
        if intent.facets:
            quoted_q = f"{quoted_q} {intent.facets[0]}"
        _push_query(quoted_q)

    # Strategy 2c: Official-domain deep site query when an official entity domain was discovered but hits are sparse
    if len(followups) < max_queries and clues.official_domains and len(hits) < 4 and not pq.include_domains:
        off_dom = clues.official_domains[0]
        _push_query(f"{pq.search_query} site:{off_dom}")

    clues.followup_queries = followups[:max_queries]

    # 3. Rank buried outbound citations, PDF attachments, and deep internal subpages across Hop-1 hits
    terms = tokenize_for_match(pq.search_query or pq.original or "")
    anchor_list = list(spec.distinctive_terms) + [a.lower() for a in clues.verified_aliases[:2]]
    scored_links: list[tuple[float, int, dict[str, str]]] = []
    seen_cand: set[str] = set()
    seq = 0

    for rank_idx, h in enumerate(hits[:8]):
        parent_bonus = 0.12 * max(0.0, 1.0 - rank_idx / 8.0)
        # a) Downloadable PDF / document attachments on verified hits
        for fl in ((h.media or {}).get("files") or [])[:4]:
            u = (fl.get("url") or "").strip()
            nu = normalize_url(u)
            if not u.startswith("http") or nu in seen_urls or nu in seen_cand or _LOW_VALUE_LINK_RE.search(u):
                continue
            seen_cand.add(nu)
            title = (fl.get("title") or "PDF Document").strip()
            blob = f"{title} {u}".lower()
            sc = 0.32 + parent_bonus
            if anchor_list:
                sc += 0.45 * (sum(1 for a in anchor_list if a in blob) / len(anchor_list))
            seq += 1
            scored_links.append((sc, -seq, {"url": u, "title": title[:120], "kind": "pdf"}))

        # b) Outbound primary citations & internal deep subpages
        for bucket in ("citations", "subpages"):
            for item in ((h.links or {}).get(bucket) or [])[:10]:
                u = (item.get("url") or "").strip()
                nu = normalize_url(u)
                if not u.startswith("http") or nu in seen_urls or nu in seen_cand or _LOW_VALUE_LINK_RE.search(u):
                    continue
                dom = url_domain(u)
                path = urlsplit(u).path or "/"
                # Skip bare domain homepages ("https://baidu.com/") — we want deep content pages!
                if path in ("", "/") and not urlsplit(u).query:
                    continue
                seen_cand.add(nu)
                title = (item.get("title") or dom).strip()
                blob = f"{title} {u}".lower()
                norm_blob = _NON_ALNUM_CJK_RE.sub("", blob)

                sc = parent_bonus
                if item.get("in_body") or bucket == "citations":
                    sc += 0.15
                if _dom_matches(dom, _PRIMARY_EXACT_OR_SUFFIX) or dom.endswith((".gov", ".gov.cn", ".edu", ".edu.cn")):
                    sc += 0.34
                elif dom in ("baike.baidu.com", "linkedin.com", "cn.linkedin.com") or dom in clues.official_domains:
                    sc += 0.30
                if _DEEP_PATH_SIGNAL_RE.search(path):
                    sc += 0.18
                if anchor_list:
                    a_hits = sum(
                        1 for a in anchor_list
                        if _anchor_matches_text(a, blob, norm_blob, spec.is_culinary_query)
                    )
                    sc += 0.50 * (a_hits / max(len(spec.distinctive_terms), 1))
                elif terms:
                    sc += 0.40 * (sum(1 for t in terms if t in blob) / len(terms))

                if sc >= 0.32:
                    seq += 1
                    scored_links.append((sc, -seq, {"url": u, "title": title[:120], "kind": bucket}))

    scored_links.sort(reverse=True)
    clues.buried_links = [it for _, _, it in scored_links[:max_links]]
    return clues
