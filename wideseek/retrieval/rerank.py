"""Re-ranking (bilingual lexical scorer + graded remote LLM/API rerank) and highlight extraction.

Zero local AI models: combines a fast bilingual lexical/entity/anti-spam scorer (<1 ms)
with graded 0-3 remote LLM listwise re-ranking (or an optional remote ``/rerank`` endpoint).
"""
from __future__ import annotations

import hashlib
import logging
import re
from urllib.parse import unquote, urlsplit

from ..config import get_settings
from ..extraction.passages import make_highlights as make_highlights
from ..extraction.passages import match_tokens
from ..http import get_client
from ..keywords import tokenize_for_match
from ..media import image_labels, image_overlap
from ..models import ParsedQuery, SearchHit
from .quality import _anchor_matches_text, _translated_anchor, authority_profile, competing_titles

log = logging.getLogger("wideseek.rerank")

def content_query(q: str) -> str:
    """An auxiliary identifier phrase for mixed-script searches, kept in original order."""
    spans = list(re.finditer(r"[A-Za-z][A-Za-z0-9_.+#-]*", q))
    if spans and not q[spans[-1].end():].isascii():
        return q[:spans[-1].end()].strip()
    return q.strip()


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", s.lower())


def _rerank_text(h: SearchHit, query: str, max_chars: int = 420) -> str:
    """Compact representation: title + snippet + query-relevant passage."""
    parts = [h.title[:120]]
    if h.author:
        parts.append(f"By: {h.author[:120]}")
    if h.snippet:
        parts.append(h.snippet[:180])
    if h.text:
        hls = make_highlights(h.text, query, 180, max_items=1) if query else []
        if hls and hls[0] not in (h.snippet or ""):
            parts.append(hls[0][:180])
        elif not h.snippet:
            parts.append(h.text[:260])
    return "\n".join(p for p in parts if p)[:max_chars]


def lexical_score(query: str, h: SearchHit, pq: ParsedQuery | None = None) -> float:
    """Calibrated 0..1 bilingual lexical, entity & quality score (runs locally in <0.1 ms)."""
    terms = tokenize_for_match(query)
    if not terms:
        return min(1.0, h.fused_score)
    title_low = (h.title or "").lower()
    body_low = f"{h.snippet or ''} {(h.text or '')[:1200]}".lower()
    joined = f"{title_low} {body_low}"
    def matched_terms(text: str) -> set[str]:
        return {term for term in terms if term in text or ((gloss := _translated_anchor(term)) and gloss.search(text))}

    in_title, in_body = matched_terms(title_low), matched_terms(body_low)
    title_cov, body_cov = len(in_title) / len(terms), len(in_body) / len(terms)
    # A literal project, publisher or identifier can be visible in a canonical
    # address even when its snippet is in a different language. Ignore query strings.
    parts = urlsplit(h.url)
    address = f"{parts.hostname or ''} {unquote(parts.path)}".casefold()
    address_terms = set(re.findall(r"[^\W_]+(?:\.[0-9]+)*", address))
    combined_cov = len(in_title | in_body | address_terms.intersection(terms)) / len(terms)
    score = 0.40 * title_cov + 0.16 * body_cov + 0.28 * combined_cov

    # Exact / normalized phrase match bonus
    nq, nt = _norm(query), _norm(h.title or "")
    if nq and len(nq) >= 3:
        if nq in nt:
            score += 0.22
        elif nt and len(nt) >= 4 and (nt in nq or nt == _norm(content_query(query))):
            score += 0.12

    # Ordered bigram bonus
    if len(terms) >= 2:
        bigrams = [f"{terms[i]} {terms[i + 1]}" for i in range(len(terms) - 1)]
        bg_hits = sum(1 for bg in bigrams if bg in joined or bg.replace(" ", "") in joined)
        score += 0.12 * (bg_hits / len(bigrams))

    # Core entity presence signal (strong penalty if target entity is completely absent)
    if pq and pq.core_entities:
        norm_joined = _norm(joined)
        ent_matched = sum(_anchor_matches_text(e, joined, norm_joined) or e.casefold() in address_terms for e in pq.core_entities)
        if ent_matched == len(pq.core_entities):
            score += 0.12
        elif ent_matched == 0:
            score *= 0.45

    # Reward hits with real images when searching for photos/images
    if pq is not None and (pq.category == "image" or "images" in (pq.verticals or [])):
        terms_for_image = set(match_tokens(query))
        score += max((image_overlap(image_labels(im, h.url), terms_for_image)
                      for im in (h.media or {}).get("images", [])), default=0.0) * 0.20

    # Authority & originality calibration: official/primary origins outrank repost aggregators
    prof = authority_profile(h, pq)
    h.extra.setdefault("authority_tier", prof.tier)
    h.extra.setdefault("authority_label", prof.label)
    h.extra.setdefault("authority_score", round(prof.score, 3))
    if prof.is_official_entity:
        score += 0.10
    elif prof.tier == "primary":
        score += 0.05
    elif prof.tier == "aggregator":
        score *= 0.82

    if pq and "relevance_cov" in h.extra and h.rerank_score is not None:
        # Fuse independently verified query/identity coverage with lexical evidence.
        score = (score + h.rerank_score) / 2

    # Carry the precision gate's verified project identity into lexical reranking;
    # scoring only translated prose a second time would discard that evidence.
    lookup = h.extra.get("_lookup_precision")
    if pq and isinstance(lookup, tuple) and lookup[0] == pq.original:
        score = max(score, lookup[1])
    return float(min(1.0, max(0.0, score)))


async def remote_rerank_scores(query: str, documents: list[str]) -> list[float] | None:
    """Call an optional remote ``/rerank`` endpoint (vLLM / Jina / Cohere compatible)."""
    s = get_settings()
    if not s.remote_reranker_configured:
        return None
    base = s.reranker_base_url
    if not base:
        return None
    url = f"{base.rstrip('/')}/rerank"
    headers = {"Content-Type": "application/json"}
    if s.reranker_api_key:
        headers["Authorization"] = f"Bearer {s.reranker_api_key}"
    try:
        hc = await get_client()
        r = await hc.post(
            url,
            headers=headers,
            json={"model": s.reranker_model, "query": query, "documents": documents},
            timeout=6.5,
        )
        r.raise_for_status()
        data = r.json()
        scores = [0.0] * len(documents)
        for item in data.get("results") or data.get("data") or []:
            idx = item.get("index")
            sc = item.get("relevance_score", item.get("score"))
            if isinstance(idx, int) and 0 <= idx < len(documents) and sc is not None:
                scores[idx] = float(sc)
        return scores
    except Exception as e:  # noqa: BLE001
        log.warning("remote /rerank call failed: %s", e)
        return None


async def rerank(
    query: str,
    hits: list[SearchHit],
    *,
    top_k: int | None = None,
    llm: bool = True,
    pq: ParsedQuery | None = None,
) -> list[SearchHit]:
    """Re-score hits using lexical signals + remote reranker/LLM (in place) and return sorted."""
    s = get_settings()
    if not hits:
        return hits
    top_k = top_k or s.rerank_candidates
    head, tail = hits[:top_k], hits[top_k:]
    clean_q = query.strip()

    if not s.reranker_enabled:
        for i, h in enumerate(hits):
            h.final_score = min(1.0, h.fused_score)
            h.rank = i
        return hits

    # 1. Fast lexical baseline for all head candidates
    lex_scores = [lexical_score(clean_q, h, pq=pq) for h in head]

    # 2. Dedicated remote /rerank API if configured
    api_scores = (
        await remote_rerank_scores(clean_q, [_rerank_text(h, clean_q) for h in head])
        if s.remote_reranker_configured
        else None
    )
    max_fused = max((h.fused_score for h in head), default=0.0) or 1.0
    max_index_rrf = max((h.extra.get("_index_rrf", 0) for h in head), default=0)
    if api_scores is not None:
        for h, api_sc, lex_sc in zip(head, api_scores, lex_scores, strict=False):
            norm_api = api_sc if 0.0 <= api_sc <= 1.0 else float(1.0 / (1.0 + pow(2.718281828, -api_sc / 2.0)))
            fused_norm = min(1.0, h.fused_score / max_fused) if h.fused_score > 0 else 0.0
            h.rerank_score = 0.8 * norm_api + 0.2 * lex_sc
            h.final_score = round(min(1.0, 0.75 * h.rerank_score + 0.25 * fused_norm), 4)
        head.sort(key=lambda h: -h.final_score)
    else:
        for h, lex_sc in zip(head, lex_scores, strict=False):
            fused_norm = min(1.0, h.fused_score / max_fused) if h.fused_score > 0 else 0.0
            h.rerank_score = round(lex_sc, 4)
            h.final_score = round(min(1.0, 0.68 * lex_sc + 0.32 * fused_norm), 4)
        head.sort(key=lambda h: -h.final_score)

        if max_index_rrf and len(head) > 1:
            # Combine two rankings, not uncalibrated score scales. Tied index
            # votes get identical ranks regardless of provider completion order.
            votes = sorted((h.extra.get("_index_rrf", 0.0) for h in head), reverse=True)
            if votes[0] != votes[-1]:
                # Put both ranks on the local score distribution. Use the middle
                # score of each tied index group, so a tie cannot manufacture support.
                scores = [h.final_score for h in head]
                index_scores = {}
                for start, vote in enumerate(votes):
                    if vote not in index_scores:
                        end = start + votes.count(vote) - 1
                        index_scores[vote] = (scores[start] + scores[end]) / 2
                for hit in head:
                    index_score = index_scores[hit.extra.get("_index_rrf", 0.0)]
                    hit.final_score = round((hit.final_score + index_score) / 2, 4)
                head.sort(key=lambda h: -h.final_score)

        # 3. Remote LLM graded relevance reranking (fast, cached & bypassed when few unambiguous verified hits)
        if llm and s.llm_configured and s.llm_rerank and len(head) >= 2:
            # Fast-path bypass: if strict multi-anchor filtering already produced a compact set of
            # cleanly verified hits (<=6 with full anchor coverage & lexical score >= 0.45, or <=4 >= 0.45),
            # skip the remote LLM rerank round-trip to save 1.5-3.5s without losing precision.
            all_strong_lex = all((h.rerank_score or 0.0) >= 0.45 for h in head)
            all_full_anchor = all(float(h.extra.get("anchor_coverage", 1.0)) >= 1.0 for h in head)
            bypass = (len(head) <= 4 and all_strong_lex) or (len(head) <= 6 and all_strong_lex and all_full_anchor)
            if not bypass:
                head[:8] = await llm_rerank(pq.original if pq else clean_q, head[:8], pq=pq)
                head.sort(key=lambda h: -h.final_score)

    for h in tail:
        h.final_score = min(1.0, h.fused_score * 0.5)
    combined = head + tail
    # Literal multi-word names or designations in the question distinguish
    # a requested work from pages that merely discuss its general subject.
    phrases = [list(match_tokens(m[0])) for m in re.finditer(r"\b[A-Z][\w.-]*(?: [A-Z][\w.-]*)+", query)]
    if phrases:
        for hit in combined:
            title_words = list(match_tokens(hit.title))
            pairs = set(zip(title_words, title_words[1:], strict=False))
            if any(set(phrase).issubset(title_words) and any(pair in pairs for pair in zip(phrase, phrase[1:], strict=False))
                   for phrase in phrases):
                hit.final_score = round(hit.final_score + 0.12 * (1 - hit.final_score), 4)
        combined.sort(key=lambda h: -h.final_score)
    conflicts = competing_titles(combined, query)
    if conflicts:
        boundary = min((h.final_score for h in combined if h.url not in conflicts), default=1.0)
        for hit in combined:
            if hit.url in conflicts:
                hit.final_score = round(hit.final_score * boundary, 4)
        combined.sort(key=lambda h: (h.url in conflicts, -h.final_score))
    for i, h in enumerate(combined):
        h.rank = i
    return combined


async def llm_rerank(query: str, hits: list[SearchHit], *, pq: ParsedQuery | None = None) -> list[SearchHit]:
    """Graded 0-3 listwise remote LLM re-ranking (distinguishes genuine hits from irrelevant noise)."""
    from ..llm.client import LLMClient
    from ..utils import url_domain

    n = len(hits)
    lines = []
    for i, h in enumerate(hits):
        tags = []
        if h.extra.get("authority_label"):
            tags.append(str(h.extra["authority_label"]))
        if h.extra.get("duplicate_count"):
            tags.append(f"+{h.extra['duplicate_count']}reposts")
        media = h.media or {}
        images = media.get("images") or []
        if images:
            tags.append(f"img:{len(images)}")
        tag_str = f" [{' '.join(tags)}]" if tags else ""
        byline = f" | by {h.author[:120]}" if h.author else ""
        snip = (h.snippet or (h.text or ""))[:105].replace("\n", " ")
        lines.append(f"[{i}] {h.title[:78]}{tag_str} | {url_domain(h.url)}{byline} | {snip}")
    items = "\n".join(lines)
    ent_note = f"Entities: {', '.join(pq.core_entities)}\n" if (pq and pq.core_entities) else ""
    prompt = (
        "Grade each result 0-3 for an AI Agent search engine (best-to-worst). "
        "3=direct authoritative/official answer; 2=relevant & helpful; 1=tangential/shallow; "
        "0=unrelated to the requested subject or unsupported by the result. "
        "Prefer official/primary sources over repost portals.\n"
        'Return compact JSON only: {"grades":[{"i":0,"s":3},...]}\n'
        f"Query: {query}\n{ent_note}{items}"
    )
    sig = "|".join(f"{h.norm_url}:{h.author}:{(h.snippet or '')[:48]}" for h in hits)
    ck = "llm_rr:v3:" + hashlib.md5(f"{query}||{sig}".encode()).hexdigest()
    try:
        client = LLMClient.get()
        fast_m = getattr(client, "fast_model", None)
        data = await client.chat_json(
            [{"role": "system", "content": "Output strict compact JSON only."}, {"role": "user", "content": prompt}],
            cache_key=ck,
            cache_ttl=3600 * 6,
            model=fast_m,
            temperature=0.0,
            timeout=5.0,
            max_tokens=400,
            enable_thinking=False,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("llm rerank skipped: %s", e)
        return hits
    if not isinstance(data, dict):
        return hits

    # New graded format: {"grades": [{"i": 0, "s": 3}, ...]}
    grades_raw = data.get("grades")
    if isinstance(grades_raw, list) and grades_raw:
        grade_map: dict[int, tuple[int, int]] = {}  # idx -> (grade, rank_order)
        for pos, item in enumerate(grades_raw):
            if isinstance(item, dict):
                idx, sc = item.get("i"), item.get("s")
                if isinstance(idx, int) and 0 <= idx < n and isinstance(sc, (int, float)) and idx not in grade_map:
                    grade_map[idx] = (max(0, min(3, int(round(sc)))), pos)
            elif isinstance(item, (int, float)) and pos < n:
                grade_map[pos] = (max(0, min(3, int(round(item)))), pos)

        if len(grade_map) >= min(2, n):
            grade_base = {3: 0.92, 2: 0.70, 1: 0.34, 0: 0.06}
            ranked: list[SearchHit] = []
            denom = max(n, 1)
            for idx, h in enumerate(hits):
                lex_sc = h.rerank_score if h.rerank_score is not None else 0.3
                if idx in grade_map:
                    g, pos = grade_map[idx]
                    # Preserve fine-grained tie-breaking within the same grade
                    pos_adj = 0.06 * (1.0 - pos / denom)
                    llm_sc = min(1.0, grade_base[g] + pos_adj)
                    h.extra["llm_grade"] = g
                    if g == 0:
                        h.rerank_score = round(0.85 * llm_sc + 0.15 * min(lex_sc, 0.3), 4)
                        h.final_score = round(0.90 * h.rerank_score + 0.10 * min(0.3, h.fused_score), 4)
                    else:
                        h.rerank_score = round(0.75 * llm_sc + 0.25 * lex_sc, 4)
                        h.final_score = round(0.80 * h.rerank_score + 0.20 * min(1.0, h.fused_score), 4)
                else:
                    h.final_score = round(0.45 * lex_sc + 0.25 * min(1.0, h.fused_score), 4)
                ranked.append(h)
            ranked.sort(key=lambda h: -h.final_score)
            return ranked

    # Legacy fallback format: {"order": [indices...]}
    order = data.get("order")
    if not isinstance(order, list):
        return hits
    valid: list[int] = []
    seen: set[int] = set()
    for idx in order:
        if isinstance(idx, int) and 0 <= idx < n and idx not in seen:
            valid.append(idx)
            seen.add(idx)
    if len(valid) < min(3, n):
        return hits
    for idx in range(n):
        if idx not in seen:
            valid.append(idx)
    ranked = []
    denom = max(n - 1, 1)
    for pos, idx in enumerate(valid):
        h = hits[idx]
        llm_pos_score = 1.0 - 0.75 * (pos / denom)
        lex_sc = h.rerank_score if h.rerank_score is not None else 0.5
        h.rerank_score = round(0.65 * llm_pos_score + 0.35 * lex_sc, 4)
        h.final_score = 0.75 * h.rerank_score + 0.25 * min(1.0, h.fused_score)
        ranked.append(h)
    ranked.sort(key=lambda h: -h.final_score)
    return ranked


def with_highlights(query: str, hits: list[SearchHit], max_chars: int | None = None, max_items: int = 3) -> None:
    s = get_settings()
    mc = s.highlight_max_chars if max_chars is None else max_chars
    for h in hits:
        excerpts = dict.fromkeys([h.snippet or "", *(h.extra.get("_provider_excerpts") or ())])
        h.highlights = make_highlights(h.text or "\n".join(excerpts), query, mc, max_items)
