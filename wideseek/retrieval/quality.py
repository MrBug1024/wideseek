"""Precision quality engine: domain authority/originality scoring, canonical content
deduplication (collapsing syndicated reposts to the single most authoritative/original
source), and strict relevance noise gating for AI Agents."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from urllib.parse import parse_qs, unquote, urlsplit

from ..config import get_settings
from ..keywords import tokenize_for_match
from ..media import image_labels
from ..models import ParsedQuery, SearchHit
from ..utils import normalize_url, parse_date, url_domain
from .names import extract_zh_company_info as extract_zh_company_info
from .names import is_compound
from .subject import LookupSubject, lookup_subject

log = logging.getLogger("wideseek.quality")

# --------------------------------------------------------------------------- Publisher evidence

_BRACKET_PREFIX_RE = re.compile(r"^(?:【[^】]{1,16}】|\[[^\]]{1,16}\]|「[^」]{1,16}」)\s*")
_NON_ALNUM_CJK_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")

_ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|ar5iv\.labs\.arxiv\.org/html/)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s&?#\"'<>]+)", re.I)
_GH_REPO_RE = re.compile(r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", re.I)
_BILI_BV_RE = re.compile(r"bilibili\.com/video/(BV[0-9A-Za-z]+)", re.I)


@dataclass(frozen=True)
class AuthorityProfile:
    score: float
    tier: str       # primary | authoritative | community | standard | aggregator | low
    label: str      # UI badge label
    is_repost: bool = False
    is_official_entity: bool = False
    is_redirect_wrapper: bool = False


_HOST_MENTION = re.compile(r"(?<![\w.-])(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}(?![\w.-])", re.I)


def _identity_terms(pq: ParsedQuery | None) -> set[str]:
    if not pq:
        return set()
    return set(re.findall(r"[a-z0-9][a-z0-9-]{2,}", " ".join([pq.search_query, *pq.core_entities]).lower()))


def authority_profile(h: SearchHit, pq: ParsedQuery | None = None) -> AuthorityProfile:
    """Estimate provenance from this result. Unknown publishers start at the same score."""
    dom = url_domain(h.url)
    terms = _identity_terms(pq)
    labels = dom.split(".")
    # Require agreement between the publisher's own label and the result's topic.
    # Trailing DNS labels alone say nothing about the authorship of a page.
    title = (h.title or "").lower()
    if len(labels) > 1 and labels[-2] in terms and labels[-2] in title:
        return AuthorityProfile(0.98, "primary", "主题来源", is_official_entity=True)
    if h.extra.get("unresolved_publisher"):
        return AuthorityProfile(0.24, "aggregator", "中转链接", is_repost=True, is_redirect_wrapper=True)
    # A page attributing material to the matching project host is indirect evidence.
    for ref in _HOST_MENTION.findall((h.snippet or "")[:350].lower()) if terms else ():
        if ref != dom and ref.split(".")[-2] in terms:
            return AuthorityProfile(0.43, "aggregator", "间接来源", is_repost=True)
    if h.extra.get("duplicate_count") and h.extra.get("authority_tier") == "authoritative":
        return AuthorityProfile(0.80, "authoritative", "较早发布")
    return AuthorityProfile(0.54, "standard", "网页")


# --------------------------------------------------------------------------- Canonical Content Deduplication

def _canonical_entity_key(h: SearchHit) -> str | None:
    """Stable identifier for identical canonical objects across mirrors/indexes."""
    url = h.url or ""
    ex = h.extra or {}

    arxiv_id = ex.get("arxiv_id")
    if not arxiv_id:
        m = _ARXIV_ID_RE.search(url)
        if m:
            arxiv_id = m.group(1)
    if arxiv_id:
        clean_id = re.sub(r"v\d+$", "", str(arxiv_id).strip().lower())
        if clean_id:
            return f"arxiv:{clean_id}"

    doi = ex.get("doi")
    if not doi and "doi.org/" in url.lower():
        m = _DOI_RE.search(url)
        if m:
            doi = m.group(1)
    if doi:
        m = _DOI_RE.search(str(doi))
        if m:
            return f"doi:{m.group(1).lower().rstrip('.')}"

    m = _GH_REPO_RE.match(url.split("?", 1)[0])
    if m:
        return f"github:{m.group(1).lower()}"

    if "youtube.com/watch" in url.lower() or "youtu.be/" in url.lower():
        parts = urlsplit(url)
        if "youtube.com" in parts.netloc:
            v_vals = parse_qs(parts.query).get("v")
            vid = v_vals[0] if v_vals else ""
        else:
            vid = parts.path.strip("/")
        if vid and len(vid) >= 8:
            return f"yt:{vid}"

    m = _BILI_BV_RE.search(url)
    if m:
        return f"bili:{m.group(1)}"

    return None


def normalize_title_for_dedup(title: str) -> str:
    """Strip site suffixes, repost tags, and punctuation to compare underlying article titles."""
    t = (title or "").strip()
    if not t:
        return ""
    for _ in range(2):
        t = _BRACKET_PREFIX_RE.sub("", t).strip()
    t = _NON_ALNUM_CJK_RE.sub("", t.lower())
    return t


def _char_ngrams(norm_text: str, n: int = 3, stride: int = 1, max_items: int = 400) -> set[str]:
    if not norm_text:
        return set()
    if len(norm_text) <= n:
        return {norm_text}
    out: set[str] = set()
    for i in range(0, len(norm_text) - n + 1, stride):
        out.add(norm_text[i : i + n])
        if len(out) >= max_items:
            break
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _overlap_coeff(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / min(len(a), len(b))


def _body_fingerprint(h: SearchHit) -> tuple[str, set[str]]:
    raw = (h.text or "")[:900] if h.text and len(h.text) >= 120 else (h.snippet or "")[:600]
    norm = _NON_ALNUM_CJK_RE.sub("", raw.lower())
    return norm, _char_ngrams(norm, n=5, stride=2, max_items=350)


def _is_content_duplicate(
    a_key: str | None,
    a_title: str,
    a_tgrams: set[str],
    a_bnorm: str,
    a_bgrams: set[str],
    b_key: str | None,
    b_title: str,
    b_tgrams: set[str],
    b_bnorm: str,
    b_bgrams: set[str],
) -> bool:
    # 1. Exact canonical identifier (arXiv ID, DOI, GitHub repo, Video ID)
    if a_key and b_key and a_key.partition(":")[0] == b_key.partition(":")[0]:
        return a_key == b_key

    # 2. Normalized title identity / near-duplicate headline (syndicated news & reposts)
    if a_title and b_title:
        if a_title == b_title and len(a_title) >= 6:
            return True
        shorter, longer = (a_title, b_title) if len(a_title) <= len(b_title) else (b_title, a_title)
        if len(shorter) >= 11 and shorter in longer and (len(shorter) / len(longer)) >= 0.62:
            return True
        if len(shorter) >= 8 and _jaccard(a_tgrams, b_tgrams) >= 0.66:
            return True

    # 3. Body / snippet shingle overlap (catches rewritten clickbait headlines wrapping the same article!)
    if len(a_bnorm) >= 48 and len(b_bnorm) >= 48:
        jac = _jaccard(a_bgrams, b_bgrams)
        if jac >= 0.42:
            return True
        if len(a_bnorm) >= 75 and len(b_bnorm) >= 75 and _overlap_coeff(a_bgrams, b_bgrams) >= 0.64:
            return True

    return False


def _hit_pub_date(h: SearchHit) -> date | None:
    if isinstance(h.published_date, date):
        return h.published_date
    if isinstance(h.published_date, str):
        return parse_date(h.published_date[:10])
    return None


def _origin_rank_key(
    h: SearchHit,
    prof: AuthorityProfile,
    earliest_date: date | None,
) -> tuple[float, float]:
    """Higher score wins canonical representation within a duplicate cluster."""
    sc = 0.46 * prof.score
    if prof.is_official_entity:
        sc += 0.16
    if not prof.is_repost:
        sc += 0.12
    if prof.is_redirect_wrapper:
        sc -= 0.22

    # Prefer original / earliest publication date (reposts come after the original!)
    pd = _hit_pub_date(h)
    if pd is not None and earliest_date is not None:
        delta_days = max(0, (pd - earliest_date).days)
        if delta_days == 0:
            sc += 0.12
        elif delta_days <= 2:
            sc += 0.06
        elif delta_days <= 7:
            sc += 0.02

    # Prefer a landing page whose path identifies the work and which links its
    # downloadable representation. A mirror may carry the ID only as metadata.
    key = _canonical_entity_key(h)
    path = unquote(urlsplit(h.url).path).casefold()
    if key and key.partition(":")[2] in path:
        sc += 0.04
    download = h.extra.get("pdf_url")
    if isinstance(download, str) and normalize_url(download) != h.norm_url:
        sc += 0.02

    # Richness & relevance tie-breaker
    rel = h.final_score if h.final_score > 0 else (h.rerank_score if h.rerank_score is not None else min(1.0, h.fused_score))
    sc += 0.14 * min(1.0, max(0.0, float(rel)))
    if h.text and len(h.text) >= 200:
        sc += 0.04
    if (h.extra or {}).get("pdf_url") or (h.extra or {}).get("citations") or (h.extra or {}).get("stars"):
        sc += 0.03
    return (round(sc, 6), float(rel))


def competing_titles(hits: list[SearchHit], question: str) -> set[str]:
    """Find siblings with a different qualifier in the same position of a title.

    Three shared neighbours identify a title template. Require a phrase from the
    question containing the distinguishing word. Comparisons retain both versions.
    """
    from ..extraction.passages import match_tokens

    words = list(match_tokens(question))
    terms = set(words)
    pairs = set(zip(words, words[1:], strict=False))
    slots: dict[tuple[str, str, str], list[tuple[str, str, bool]]] = {}
    for hit in hits:
        title = list(match_tokens(hit.title))[:80]
        for i in range(2, len(title) - 1):
            before, previous, value, after = title[i - 2:i + 2]
            selected = (previous, value) in pairs or (value, after) in pairs
            slots.setdefault((before, previous, after), []).append((hit.url, value, selected))
    preferred: set[str] = set()
    conflicting: set[str] = set()
    for entries in slots.values():
        chosen = {url for url, _, selected in entries if selected}
        if chosen and any(word not in terms for _, word, _ in entries):
            preferred.update(chosen)
            conflicting.update(url for url, word, _ in entries if word not in terms)
    return conflicting - preferred


def deduplicate_canonical(
    hits: list[SearchHit],
    pq: ParsedQuery | None = None,
) -> tuple[list[SearchHit], int]:
    """Cluster exact/near-duplicate content across URLs & domains, retaining ONLY the single
    most authoritative/original canonical source per cluster.

    Returns ``(canonical_hits, collapsed_duplicate_count)``.
    """
    if not hits:
        return [], 0

    profiles = [authority_profile(h, pq) for h in hits]
    subject = lookup_subject(pq.original) if pq else None
    conflicts = competing_titles(hits, pq.original) if pq else set()
    sigs = []
    for h in hits:
        ckey = _canonical_entity_key(h)
        # Independent profiles or works often have the same display title. For
        # identity lookups require matching content or a shared work identifier.
        ntitle = "" if subject else normalize_title_for_dedup(h.title)
        tgrams = _char_ngrams(ntitle, n=3, stride=1, max_items=150)
        bnorm, bgrams = _body_fingerprint(h)
        sigs.append((ckey, ntitle, tgrams, bnorm, bgrams))

    clusters: list[list[int]] = []
    for idx in range(len(hits)):
        a_sig = sigs[idx]
        placed = False
        for cl in clusters:
            # Compare against cluster anchor and up to 2 recent members
            for member_idx in cl[:3]:
                if (hits[idx].url in conflicts) != (hits[member_idx].url in conflicts):
                    continue
                if _is_content_duplicate(*a_sig, *sigs[member_idx]):
                    cl.append(idx)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            clusters.append([idx])

    out: list[SearchHit] = []
    collapsed = 0
    for cl in clusters:
        if len(cl) == 1:
            idx = cl[0]
            h = hits[idx]
            prof = profiles[idx]
            h.extra["authority_tier"] = prof.tier
            h.extra["authority_label"] = prof.label
            h.extra["authority_score"] = round(prof.score, 3)
            out.append(h)
            continue

        collapsed += len(cl) - 1
        dates = [d for i in cl if (d := _hit_pub_date(hits[i])) is not None]
        earliest = min(dates) if dates else None

        best_idx = max(cl, key=lambda i: _origin_rank_key(hits[i], profiles[i], earliest))
        winner = hits[best_idx]
        w_prof = profiles[best_idx]
        if (w_prof.tier == "standard" and earliest is not None and _hit_pub_date(winner) == earliest
                and any(d > earliest for d in dates)):
            w_prof = AuthorityProfile(0.80, "authoritative", "较早发布")
        w_dom = url_domain(winner.url)

        also_seen: list[str] = []
        seen_doms = {w_dom}
        best_score = winner.final_score
        best_fused = winner.fused_score
        best_rerank = winner.rerank_score

        for i in cl:
            if i == best_idx:
                continue
            other = hits[i]
            odom = url_domain(other.url)
            if odom and odom not in seen_doms:
                seen_doms.add(odom)
                also_seen.append(odom)
            # A repost can corroborate a document but cannot supply excerpts,
            # authorship or image labels for the canonical page.
            if winner.norm_url == other.norm_url:
                winner.merge(other)
            elif sigs[best_idx][0] and sigs[best_idx][0] == sigs[i][0]:
                # Bibliographic counts describe the identified work across its landing pages.
                for field in ("citations", "doi", "arxiv_id", "pdf_url"):
                    if field in other.extra:
                        winner.extra.setdefault(field, other.extra[field])
            for s_name in other.sources or [other.source]:
                if s_name and s_name not in winner.sources:
                    winner.sources.append(s_name)
            if other.final_score > best_score:
                best_score = other.final_score
            if other.fused_score > best_fused:
                best_fused = other.fused_score
            if other.rerank_score is not None and (best_rerank is None or other.rerank_score > best_rerank):
                best_rerank = other.rerank_score

        # Preserve earliest publication date if known
        if earliest and (_hit_pub_date(winner) is None or (_hit_pub_date(winner) or earliest) > earliest):
            winner.published_date = earliest

        # Slight multi-outlet corroboration bonus (capped) while keeping winner's authority intact
        corrob_bonus = min(0.04, 0.012 * (len(cl) - 1))
        winner.fused_score = best_fused + corrob_bonus
        if best_score > 0:
            winner.final_score = min(1.0, best_score + corrob_bonus)
        if best_rerank is not None:
            winner.rerank_score = best_rerank

        winner.extra["authority_tier"] = w_prof.tier
        winner.extra["authority_label"] = w_prof.label
        winner.extra["authority_score"] = round(w_prof.score, 3)
        winner.extra["duplicate_count"] = int(winner.extra.get("duplicate_count") or 0) + (len(cl) - 1)
        prev_seen = list(winner.extra.get("also_seen_on") or [])
        for seen_url in also_seen:
            if seen_url not in prev_seen:
                prev_seen.append(seen_url)
        if prev_seen:
            winner.extra["also_seen_on"] = prev_seen[:4]

        out.append(winner)

    # Preserve best ranking order after collapsing duplicates
    if any(h.final_score > 0 for h in out):
        out.sort(key=lambda h: (-h.final_score, -h.fused_score))
    else:
        out.sort(key=lambda h: -h.fused_score)

    for i, h in enumerate(out):
        h.rank = i
    return out, collapsed


# --------------------------------------------------------------------------- Strict Precision Relevance Gate

_SPACED_SPEC_RE = re.compile(r"\b([a-z]{2,})[- _]+0*(\d+(?:-\d+)?)\b", re.I)


@dataclass
class QueryAnchorSpec:
    quoted_phrases: list[str]
    companies: list[dict[str, str]]
    distinctive_terms: list[str]
    context_terms: list[str]
    all_terms: tuple[str, ...]
    is_comparison_query: bool = False
    subject: LookupSubject | None = None


def has_zh_full_company_name(text: str) -> bool:
    return bool(extract_zh_company_info(text))


def _query_term_sets(pq: ParsedQuery) -> list[tuple[str, ...]]:
    sets: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for cand in [pq.search_query] + list(pq.neural_queries or []):
        t = tokenize_for_match(cand)
        if t and t not in seen:
            seen.add(t)
            sets.append(t)
    return sets


def extract_query_anchors(pq: ParsedQuery) -> QueryAnchorSpec:
    from .intent_guard import build_intent

    intent = build_intent(pq.original or pq.search_query)
    terms = tokenize_for_match(pq.search_query)
    if intent.subject:
        # Occupation, previous affiliations and publishing platforms are useful
        # context. A byline on an independent site need not repeat those clues.
        return QueryAnchorSpec(list(intent.quoted), [], [intent.subject.value.casefold()],
                               list(intent.soft_terms), terms, subject=intent.subject)
    anchors = list(dict.fromkeys(a.casefold() for a in (*intent.anchors, *pq.core_entities)
                                 if a and a.casefold() in intent.question.casefold()))
    # A category descriptor in a multi-term question is a facet. Requiring a
    # company's own page to repeat the generic description can remove it entirely.
    if pq.category and anchors:
        from ..lexicon import infer_topic

        quoted = {phrase.casefold() for phrase in intent.quoted}
        subjects = [a for a in anchors if a in quoted or is_compound(a) or infer_topic(a) != pq.category]
        if not subjects:
            # If the only tagged entity describes the requested type, preserve a
            # separate, literal subject supplied by the caller. Do not invent a name.
            remainder = [part for part in pq.search_query.casefold().split() if part not in anchors]
            if len(remainder) == 1 and remainder[0] not in anchors and len(remainder[0]) >= 2:
                subjects = remainder
        anchors = subjects or anchors
    # In a conversational Latin query, the reference corpus can separate rare
    # subject words from ubiquitous framing. Keep both sides if no clear gap exists.
    words = [a for a in anchors if a.isascii() and a.isalpha() and a not in intent.quoted]
    if len(words) >= 4:
        from ..lexicon import frequencies

        counts = frequencies()
        levels = sorted({counts.get(word, 0) + 1 for word in words})
        if len(levels) > 1:
            lower, upper = max(zip(levels, levels[1:], strict=False), key=lambda pair: pair[1] / pair[0])
            if upper >= 10 * lower:
                anchors = [a for a in anchors if a not in words or counts.get(a, 0) + 1 <= lower]
    if not anchors:
        anchors.extend(terms)
    context_text = pq.search_query
    for company in intent.companies:
        # The legal-form suffix is shared by independent organizations. Only the
        # requested place, trade or other query terms corroborate a short brand.
        context_text = context_text.replace(company["full"], f" {company['city']} {company['industry']} ")
    context = [t for t in tokenize_for_match(context_text) if not any(t in a for a in anchors)]
    # Enumerated identifiers can each have their own primary source.
    enumerated = len(anchors) >= 2 and bool(re.search(r"[,、，;/]", intent.question))
    return QueryAnchorSpec(list(intent.quoted), list(intent.companies), anchors, context, terms, enumerated)


@lru_cache(maxsize=4096)
def _version_anchor(anchor: str) -> re.Pattern[str] | None:
    pair = re.fullmatch(r"([a-z][a-z0-9]+) (\d+(?:\.\d+)+)", anchor)
    if not pair:
        return None
    # Product and exact version can have a short intervening label in a title.
    # Digits in the gap would allow a different version to borrow this match.
    product, version = map(re.escape, pair.groups())
    return re.compile(rf"(?<![a-z0-9_]){product}(?:[ -]+[a-z]+){{0,2}}[ -]+v?{version}(?![a-z0-9]|\.\d)")


@lru_cache(maxsize=4096)
def _translated_anchor(anchor: str) -> re.Pattern[str] | None:
    if not re.fullmatch(r"[\u3400-\u9fff]+", anchor):
        return None
    from ..lexicon import dictionaries

    glosses, chars = dictionaries()
    gloss = glosses.get(anchor.translate(chars), "")
    # Only accept the full multi-word gloss of a single corpus entry. Joining
    # translations of fragments can invent entities that the document never named.
    if not re.fullmatch(r"[a-z]+(?: [a-z]+)+", gloss):
        return None
    return re.compile(rf"(?<![a-z]){re.escape(gloss)}(?![a-z])")


def _anchor_matches_text(anchor: str, text_low: str, norm_text: str) -> bool:
    """Check whether ``anchor`` genuinely matches ``text_low`` (guarding polysemous false substrings)."""
    a = anchor.lower()
    version = _version_anchor(a)
    if version:
        return bool(version.search(text_low))
    translated = _translated_anchor(a)
    if translated and translated.search(text_low):
        return True
    # Spaced specification IDs: "pep 703" matches "pep 703", "pep-703", "pep-0703", "pep0703"
    m_sp = _SPACED_SPEC_RE.fullmatch(a)
    if m_sp:
        prefix, num = m_sp.group(1).lower(), m_sp.group(2).lower()
        if re.search(rf"\b{re.escape(prefix)}[-\s_]*0*{re.escape(num)}\b", text_low):
            return True
        return False
    # Compound Chinese short brand ("人和数据" -> matches "人和数据" OR "人和致远数据服务" within 0..4 CJK chars)
    if is_compound(a):
        if a in text_low:
            return True
        stem, sfx = a[:2], a[2:]
        return bool(re.search(rf"{re.escape(stem)}[\u4e00-\u9fff]{{0,4}}{re.escape(sfx)}", text_low))
    if a in text_low:
        return True
    na = _NON_ALNUM_CJK_RE.sub("", a)
    return len(na) >= 3 and na in norm_text


def _is_wrong_chinese_company(h: SearchHit, companies: list[dict[str, str]]) -> bool:
    """Reject pages that are positively about a DIFFERENT Chinese company.

    Only positive evidence counts: a page that merely omits the city (very common on 爱企查 /
    企查查 / news titles) is NOT a different company — the previous version rejected those and
    made company lookups return nothing.
    """
    if not companies:
        return False
    title = h.title or ""
    blob = f"{title} {h.snippet or ''} {(h.text or '')[:800]}"

    # 1. Positive match with the target company -> definitely not wrong.
    for comp in companies:
        if comp["full"] in blob:
            return False
        if comp["brand"] in blob:
            if comp["city"] and comp["city"] in blob:
                return False  # brand + city
            if any(ind in blob for ind in tokenize_for_match(comp["industry"])):
                return False  # brand + industry (city simply not repeated on this page)

    # 2. Positive evidence of a DIFFERENT company in the title.
    for tc in extract_zh_company_info(title):
        for comp in companies:
            if tc["full"] == comp["full"]:
                return False
            if tc["brand"] != comp["brand"]:
                return True  # a different brand altogether
            if comp["city"] and tc["city"] and tc["city"] != comp["city"]:
                return True  # same brand, explicitly different city

    # 3. The brand appears with a DIFFERENT industry and without the target city
    #    (e.g. "优创科技(中国)有限公司" when searching "贵阳优创办公商业管理有限公司").
    for comp in companies:
        if comp["brand"] not in blob:
            continue
        if comp["city"] and comp["city"] in blob:
            continue  # city matches -> same company
        if any(ind in blob for ind in tokenize_for_match(comp["industry"])):
            continue  # target industry present -> same company
        if extract_zh_company_info(blob):
            return True
    return False


def _anchor_only_inside_other_company(h: SearchHit, spec: QueryAnchorSpec) -> bool:
    """True when a distinctive anchor occurs ONLY inside a different company's legal name.

    "广州白巧志贸易有限公司" matches the person-name anchor "白巧" purely by accident; the old
    city/industry heuristic caught it but also rejected correct pages that omit the city.
    """
    if not spec.distinctive_terms or not spec.companies:
        # Without a known target company we cannot call any page company "another" one.
        return False
    blob = f"{h.title or ''} {h.snippet or ''} {(h.text or '')[:800]}"
    target_brands = {c["brand"] for c in spec.companies}
    target_fulls = {c["full"] for c in spec.companies}

    stripped = blob
    for tc in extract_zh_company_info(blob):
        if tc["full"] in target_fulls or tc["brand"] in target_brands:
            continue  # the target company itself
        forms = [tc["full"], tc["brand"]]
        if tc.get("city"):
            forms.append(tc["city"] + tc["brand"])
        for form in forms:
            if form:
                stripped = stripped.replace(form, " ")

    for d in spec.distinctive_terms:
        if d in blob and d not in stripped:
            return True
    return False


def technical_query_terms(pq: ParsedQuery) -> set[str]:
    """Literal identifiers supplied by the caller for this vertical."""
    if pq.category not in ("documentation", "github") and not {"code", "docs"}.intersection(pq.verticals):
        return set()
    return set(re.findall(r"[a-z][a-z0-9_+#.-]*", pq.original.lower()))


def technical_source(h: SearchHit, pq: ParsedQuery, terms: set[str]) -> str:
    """Use agreement between title, address and provider metadata as evidence of identity."""
    parts = urlsplit(h.url)
    path = [seg.casefold() for seg in parts.path.split("/") if seg]
    labels = (parts.hostname or "").casefold().split(".")[:-1]
    title = h.title.casefold()
    if (pq.want_repos or pq.category == "github" or "code" in pq.verticals) and len(path) == 2:
        owner, repo = path
        repo = repo.removesuffix(".git")
        if (h.category == "github" or f"{owner}/{repo}" in title) and repo in terms:
            return "repo"
    identifiers = set(re.findall(r"[a-z0-9]+", title))
    if terms and terms <= identifiers:
        if terms.intersection(labels):
            return "project_doc"
        if h.category == "documentation" or any(
            len(terms.intersection(symbol.split("."))) >= 2
            for symbol in re.findall(r"[a-z0-9_]+(?:\.[a-z0-9_]+)+", title)
        ):
            return "doc"
    return ""


def _precision_score(
    h: SearchHit, pq: ParsedQuery, spec: QueryAnchorSpec, term_sets: list[tuple[str, ...]],
    prof: AuthorityProfile, title_low: str, joined: str, norm_joined: str, matched_dist: list[str],
    lookup_terms: set[str],
) -> tuple[float, float, float]:
    """Score a candidate using the query features and anchor matches prepared by the gate."""
    # Prioritize distinctive anchors in coverage so generic words ("贵阳"/"公司"/"Co"/"Ltd") don't inflate score
    eval_terms = tuple(lookup_terms) or tuple(spec.distinctive_terms) or (term_sets[0] if term_sets else ())
    best_cov = 0.0
    best_title_cov = 0.0
    best_bg = 0.0
    if eval_terms:
        norm_title = _NON_ALNUM_CJK_RE.sub("", title_low)
        t_hits = sum(1 for t in eval_terms if _anchor_matches_text(t, title_low, norm_title))
        if lookup_terms:
            j_hits = len(lookup_terms)  # verified in the project host, document title or identifier path
        elif spec.distinctive_terms:
            j_hits = len(matched_dist)
        else:
            j_hits = sum(1 for t in eval_terms if _anchor_matches_text(t, joined, norm_joined))
        denom = 1 if (spec.is_comparison_query and len(eval_terms) >= 2 and j_hits >= 1) else len(eval_terms)
        best_title_cov = min(1.0, t_hits / denom)
        best_cov = min(1.0, j_hits / denom)
    for terms in term_sets:
        j_all = sum(1 for t in terms if t in joined) / len(terms)
        if not spec.distinctive_terms and j_all > best_cov:
            best_cov = j_all
            best_title_cov = sum(1 for t in terms if t in title_low) / len(terms)
        if len(terms) >= 2:
            bgs = [f"{terms[i]} {terms[i + 1]}" for i in range(len(terms) - 1)]
            bg_c = sum(1 for bg in bgs if bg in joined or bg.replace(" ", "") in joined) / len(bgs)
            if bg_c > best_bg:
                best_bg = bg_c

    # Context modifier bonus (e.g., matching city/industry IN ADDITION to distinctive anchor)
    ctx_bonus = 0.0
    if spec.context_terms and best_cov > 0:
        ctx_hits = sum(1 for c in spec.context_terms if c in joined)
        ctx_bonus = 0.12 * (ctx_hits / len(spec.context_terms))

    ent_cov = 1.0
    if spec.distinctive_terms:
        ent_cov = len(matched_dist) / len(spec.distinctive_terms)

    score = 0.42 * best_title_cov + 0.36 * best_cov + 0.10 * best_bg + ctx_bonus
    nq = _NON_ALNUM_CJK_RE.sub("", (pq.search_query or "").lower())
    nt = _NON_ALNUM_CJK_RE.sub("", title_low)
    if nq and len(nq) >= 3 and nq in nt:
        score += 0.22
    # Exact full Chinese company name match bonus
    if any(comp["full"] in (h.title or "") or comp["full"] in joined for comp in spec.companies):
        score += 0.25

    if spec.distinctive_terms:
        if ent_cov == 1.0:
            score += 0.12
        elif ent_cov == 0.0:
            score *= 0.10

    # Authority is a calibration tie-breaker among RELEVANT hits (never rescues 0-anchor hits!)
    if best_cov > 0:
        score = score * (0.86 + 0.20 * prof.score)
        if prof.is_official_entity:
            score += 0.16
    if prof.tier == "low":
        score *= 0.30
    elif prof.is_repost and prof.tier == "aggregator":
        score *= 0.78

    if (pq.category == "image" or "images" in (pq.verticals or [])) and (h.media or {}).get("images"):
        score += 0.16 * ent_cov

    return float(min(1.0, max(0.0, score))), float(best_cov), float(ent_cov)


def _score_candidate(
    h: SearchHit, pq: ParsedQuery, spec: QueryAnchorSpec, term_sets: list[tuple[str, ...]], tech_terms: set[str],
) -> tuple[float, float, float, AuthorityProfile, str, str, list[str], bool]:
    title_low = (h.title or "").lower()
    body_low = f"{h.snippet or ''} {(h.text or '')[:1500]}".lower()
    labels = [label for im in (h.media or {}).get("images", []) for label in image_labels(im, h.url)]
    if pq.category == "image" and labels:
        body_low += " " + " ".join(labels).casefold()
    h.extra.pop("matched_clues", None)
    if spec.subject:
        fields = spec.subject.evidence_fields(url=h.url, title=h.title, author=h.author or "", snippet=h.snippet,
                                              text=h.text or "", highlights=labels, work=h.extra.get("work"))
        matched_dist = spec.distinctive_terms if fields else []
        if fields and spec.subject.clues:
            h.extra["matched_clues"] = spec.subject.matching_clues(h.title, h.author or "", h.snippet, h.text or "")
        # Put structured authorship on an equal footing with a title match. The
        # query string cannot establish identity, even on a high-scoring result.
        title_low = " ".join(part for part in (h.title, h.author) if part).casefold()
        joined = f"{title_low} {body_low} {unquote(urlsplit(h.url).path).casefold()}"
    else:
        address = urlsplit(h.url)
        # Reflected query strings are caller input. Only the host and path
        # can supply independent address evidence for a document.
        joined = f"{title_low} {body_low} {address.hostname or ''} {unquote(address.path).casefold()}"
    norm_joined = _NON_ALNUM_CJK_RE.sub("", joined)
    if not spec.subject:
        matched_dist = [d for d in spec.distinctive_terms if _anchor_matches_text(d, joined, norm_joined)]
    prof = authority_profile(h, pq)
    # In mixed-script lookups, "framework" or "tutorial" in one language need not
    # occur verbatim on the matching project's own repository or reference page.
    lookup = False
    if tech_terms and technical_source(h, pq, tech_terms) in ("repo", "project_doc"):
        parts = urlsplit(h.url)
        identity = f"{parts.hostname or ''} {unquote(parts.path)} {title_low}".casefold()
        lookup = all(t in identity for t in tech_terms)
    rel, cov, ecov = _precision_score(
        h, pq, spec, term_sets, prof, title_low, joined, norm_joined, matched_dist, tech_terms if lookup else set(),
    )
    return rel, cov, ecov, prof, joined, norm_joined, matched_dist, lookup


def _mixed_lookup_terms(pq: ParsedQuery, spec: QueryAnchorSpec) -> set[str]:
    if spec.subject or spec.companies or not any(not t.isascii() for t in spec.distinctive_terms):
        return set()
    return technical_query_terms(pq)


def compute_precision_score(h: SearchHit, pq: ParsedQuery) -> tuple[float, float, float]:
    """Return relevance, best term coverage and entity coverage for a single hit."""
    spec = extract_query_anchors(pq)
    rel, cov, ecov, *_ = _score_candidate(h, pq, spec, _query_term_sets(pq), _mixed_lookup_terms(pq, spec))
    return rel, cov, ecov


_EDITION_DIR = re.compile(r"((?:[\w.-]+[-_])?v?)(\d+(?:\.\d+)+)", re.I)
_DOTTED_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)+(?!\d|\.\d)")


def _prefer_requested_edition(hits: list[SearchHit], question: str) -> list[SearchHit]:
    """Exclude a conflicting edition only with a matching sibling in the same URL series."""
    from .intent_guard import _VERSION_RE

    if not _VERSION_RE.search(question):
        return hits
    editions = set(_DOTTED_NUMBER.findall(question))
    if len(editions) != 1:
        return hits
    requested = editions.pop()
    matching_series: set[tuple[str, str]] = set()
    conflicts: list[set[tuple[str, str]]] = []
    for hit in hits:
        url = urlsplit(hit.url)
        dirs = unquote(url.path).split("/")
        wrong: set[tuple[str, str]] = set()
        for i, directory in enumerate(dirs):
            match = _EDITION_DIR.fullmatch(directory)
            if match:
                series = (url.netloc.casefold(), "/".join([*dirs[:i], match[1]]))
                if match[2] == requested:
                    matching_series.add(series)
                else:
                    wrong.add(series)
        conflicts.append(wrong)
    return [h for h, wrong in zip(hits, conflicts, strict=True)
            if wrong.isdisjoint(matching_series) or requested in _DOTTED_NUMBER.findall(h.title)]


def filter_irrelevant_hits(
    hits: list[SearchHit],
    pq: ParsedQuery,
    *,
    strict: bool = True,
    rescue_limit: int = 0,
) -> tuple[list[SearchHit], int]:
    """Strict relevance precision gate: enforces quoted phrases, distinctive high-IDF anchors,
    co-occurrence and cross-company disambiguation BEFORE returning to the Agent.

    Returns ``(clean_hits, dropped_noise_count)``.
    """
    if not hits:
        return [], 0
    from .intent_guard import build_intent, image_name_in, requested_image_names

    term_sets = _query_term_sets(pq)
    if not term_sets and not lookup_subject(pq.original):
        return hits, 0

    spec = extract_query_anchors(pq)
    is_image_request = pq.category == "image" or "images" in pq.verticals
    names = requested_image_names(build_intent(pq.original)) if is_image_request and strict else set()
    tech_terms = _mixed_lookup_terms(pq, spec)
    primary_terms = term_sets[0] if term_sets else ()
    has_distinctive = bool(spec.distinctive_terms)
    scored_rows: list[tuple[SearchHit, float, float, float, AuthorityProfile, str, str, list[str], bool]] = []
    entity_hit_count = 0
    multi_anchor_hit_count = 0

    for h in hits:
        rel, cov, ecov, prof, joined, norm_joined, matched_dist, lookup = _score_candidate(h, pq, spec, term_sets, tech_terms)
        if matched_dist:
            entity_hit_count += 1
        if len(matched_dist) >= 2:
            multi_anchor_hit_count += 1
        scored_rows.append((h, rel, cov, ecov, prof, joined, norm_joined, matched_dist, lookup))

    kept: list[SearchHit] = []
    partial: list[tuple[float, SearchHit]] = []
    settings = get_settings()
    dropped = 0
    for h, rel, cov, ecov, prof, joined, _, matched_dist, lookup in scored_rows:
        has_requested_media = (pq.category == "image" or "images" in pq.verticals) and bool((h.media or {}).get("images"))
        is_image_verified = has_requested_media and bool(matched_dist) and len(matched_dist) == len(spec.distinctive_terms)
        if len(names) >= 2 and not spec.is_comparison_query:
            # A lead can be a text article or an image-index record. Keep the
            # same disambiguating names in both, including beyond the snippet.
            if not all(image_name_in(joined, name) or (h.text and image_name_in(h.text, name)) for name in names):
                dropped += 1
                continue
        is_neural_only = (h.sources == ["neural"]) or (not h.sources and h.source == "neural")

        # 1. Exact quoted phrase enforcement: if caller wrote "优创办公", hits MUST contain it!
        if spec.quoted_phrases:
            missing_quote = False
            for qp in spec.quoted_phrases:
                if spec.subject and matched_dist and qp.casefold().lstrip("@") == spec.subject.value.casefold().lstrip("@"):
                    continue
                if qp.casefold() not in joined.casefold():
                    missing_quote = True
                    break
            if missing_quote:
                dropped += 1
                continue

        # 3. Mandatory distinctive anchor gate: NEVER accept pages matching only generic words
        #    (e.g. "贵阳", "公司", "Co", "Ltd", "管理") when high-IDF anchors ("优创", "白巧", "vLLM") exist!
        if has_distinctive and ecov == 0.0 and not is_image_verified:
            dropped += 1
            continue

        # 4. Zero substantive overlap -> hard noise drop
        if cov == 0.0 and not is_image_verified:
            dropped += 1
            continue

        # 5. Cross-company disambiguation: drop pages clearly about a DIFFERENT Chinese company
        if strict and spec.companies and _is_wrong_chinese_company(h, spec.companies):
            dropped += 1
            continue

        # 5b. An anchor that only survives inside ANOTHER company's legal name is a false match
        if strict and _anchor_only_inside_other_company(h, spec):
            dropped += 1
            continue

        # 6. Coupled Multi-Anchor Co-Occurrence Gate ("搜A+B绝不返回只含A或只含B的噪音"):
        #    a) When >=2 distinctive anchors exist (non-comparison query) and at least one candidate
        #       genuinely matches >=2 anchors (e.g. "人和数据" + "江南", or "vLLM" + "PagedAttention"),
        #       reject single-anchor decoys ("江南百景图", "中科江南", "江南吐鲁番", unrelated vLLM papers)
        #       unless the hit matches an exact full legal company name or quoted phrase from the query.
        has_exact_full_company = any(comp["full"].lower() in joined for comp in spec.companies)
        if (
            strict
            and not is_image_verified
            and not spec.is_comparison_query
            and not lookup
            and len(spec.distinctive_terms) >= 2
            and len(matched_dist) < 2
            and not has_exact_full_company
            and not spec.quoted_phrases
        ):
            if multi_anchor_hit_count >= 1:
                dropped += 1
                continue
            # Even when 0 full-co-occurrence surface snippets exist yet, NEVER accept a bare 2-char
            # polysemous CJK token ("江南", "白巧", "人和") alone with zero other anchor or context match!
            if len(matched_dist) == 1 and re.fullmatch(r"[\u4e00-\u9fff]{2}", matched_dist[0]):
                meaningful_ctx = [c for c in spec.context_terms if len(c) >= 2]
                if not meaningful_ctx or not any(c in joined for c in meaningful_ctx):
                    dropped += 1
                    continue

        #    b) Single-anchor + context guard (e.g. "白巧 贵阳 公司"): short 2-char name without context is dropped
        if strict and not is_image_verified and len(spec.distinctive_terms) >= 1 and spec.context_terms:
            ctx_matched = any(c in joined for c in spec.context_terms)
            if len(matched_dist) == 1 and len(matched_dist[0]) <= 2 and re.fullmatch(r"[\u4e00-\u9fff]{2}", matched_dist[0]):
                if not ctx_matched:
                    dropped += 1
                    continue

        # 7. Local Qdrant index strict guard (never let stale unrelated cached pages hijack fresh queries)
        if is_neural_only:
            min_neural_cov = 0.45 if len(primary_terms) >= 2 else 0.5
            if cov < min_neural_cov or (has_distinctive and ecov == 0.0):
                dropped += 1
                continue
            if len(spec.distinctive_terms) >= 2 and not spec.is_comparison_query and len(matched_dist) < 2 and not has_exact_full_company:
                dropped += 1
                continue

        if strict:
            # 8. Core entity dominance gate
            if has_distinctive and entity_hit_count >= 2 and ecov == 0.0:
                dropped += 1
                continue

            # Only a soft lexical/quality miss can enter the fallback pool. Every hard
            # constraint above (including identity, quotes and stale-index checks) still applies.
            incidental = (
                not spec.is_comparison_query and len(primary_terms) >= 3
                and cov < 0.28 and (not has_distinctive or ecov < 0.34)
            )
            if incidental or (prof.tier == "low" and rel < 0.35) or (rel < 0.16 and not is_image_verified):
                if rescue_limit and not spec.quoted_phrases and cov >= settings.rescue_min_coverage and prof.tier != "low":
                    partial.append((rel, h))
                dropped += 1
                continue

        name_only = bool(spec.subject and spec.subject.clues and not h.extra.get("matched_clues"))
        if strict and (name_only or (not lookup and not is_image_verified and not spec.is_comparison_query and cov < 0.5 and not has_exact_full_company)):
            h.extra["low_confidence"] = True
        else:
            h.extra.pop("low_confidence", None)
        h.extra.pop("_lookup_precision", None)
        if lookup:
            h.extra["_lookup_precision"] = (pq.original, rel)
        # Populate fast precision baseline if rerank hasn't set scores yet
        h.extra["authority_tier"] = prof.tier
        h.extra["authority_label"] = prof.label
        h.extra["authority_score"] = round(prof.score, 3)
        h.extra["relevance_cov"] = round(cov, 3)
        if has_distinctive:
            h.extra["anchor_coverage"] = round(ecov, 3)
        if matched_dist:
            h.extra["matched_anchors"] = matched_dist[:5]
        if h.rerank_score is None:
            h.rerank_score = round(rel, 4)
        kept.append(h)

    if not kept and partial:
        partial.sort(key=lambda pair: -pair[0])  # stable on fused order for ties
        for rel, h in partial[:min(rescue_limit, settings.rescue_max_hits)]:
            h.extra["low_confidence"] = True
            h.rerank_score = round(rel, 4)
            kept.append(h)
        dropped -= len(kept)
    if strict and len(kept) > 1:
        selected = _prefer_requested_edition(kept, pq.original)
        dropped += len(kept) - len(selected)
        kept = selected
    if kept:
        max_fused = max((h.fused_score for h in kept), default=0.0) or 1.0
        for h in kept:
            if h.final_score <= 0:
                rel_s = h.rerank_score if h.rerank_score is not None else 0.5
                fused_norm = min(1.0, h.fused_score / max_fused) if h.fused_score > 0 else 0.0
                # Multiplicatively gate fused_norm by relevance so low-relevance rank-1 provider hits
                # never get artificially inflated above 0.35+.
                eff_fused = fused_norm * min(1.0, rel_s / 0.45)
                h.final_score = round(min(1.0, 0.76 * rel_s + 0.24 * eff_fused), 4)

    return kept, dropped


def apply_rerank_floor(hits: list[SearchHit]) -> list[SearchHit]:
    """Keep passing scores, or a capped, labelled set of weak hits from the verified pool."""
    s = get_settings()
    kept = [h for h in hits if h.rerank_score is None or h.rerank_score >= s.rerank_floor]
    if kept:
        return kept
    weak = [h for h in hits if h.rerank_score is not None and h.rerank_score >= s.rescue_rerank_floor]
    weak.sort(key=lambda h: -(h.rerank_score or 0.0))
    weak = weak[:s.rescue_max_hits]
    for h in weak:
        h.extra["low_confidence"] = True
    return weak


def normalize_url_safe(u: str) -> str:
    try:
        return normalize_url(u)
    except Exception:
        return u
