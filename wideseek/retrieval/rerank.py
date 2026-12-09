"""Re-ranking (bilingual lexical scorer + graded remote LLM/API rerank) and highlight extraction.

Zero local AI models: combines a fast bilingual lexical/entity/anti-spam scorer (<1 ms)
with graded 0-3 remote LLM listwise re-ranking (or an optional remote ``/rerank`` endpoint).
"""
from __future__ import annotations

import hashlib
import logging
import re

from ..config import get_settings
from ..extraction.chunker import split_sentences
from ..http import get_client
from ..keywords import tokenize_for_match
from ..models import ParsedQuery, SearchHit
from .fusion import is_corp_directory_domain, wants_corp_registry

log = logging.getLogger("wideseek.rerank")

_TYPE_CUES = re.compile(
    r"\b(paper|papers|arxiv|preprint|news|article|repository|repo|repos|recommend|recommended)\b"
    r"|(论文|文献|新闻|资讯|推荐|一下|请问|谢谢|开源|代码库|最新消息|综述)",
    re.IGNORECASE,
)


def content_query(q: str) -> str:
    """Query with vertical/type cue words removed (improves lexical/LLM rerank and highlight matching)."""
    return re.sub(r"\s+", " ", _TYPE_CUES.sub(" ", q)).strip(" ?？!！,，。") or q


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9\u4e00-\u9fff]", "", s.lower())


def _rerank_text(h: SearchHit, query: str, max_chars: int = 420) -> str:
    """Compact representation: title + snippet + query-relevant passage."""
    parts = [h.title[:120]]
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
    title_cov = sum(1 for t in terms if t in title_low) / len(terms)
    body_cov = sum(1 for t in terms if t in body_low) / len(terms)
    score = 0.45 * title_cov + 0.35 * body_cov

    # Exact / normalized phrase match bonus
    nq, nt = _norm(query), _norm(h.title or "")
    if nq and len(nq) >= 3:
        if nq in nt:
            score += 0.22
        elif nt and len(nt) >= 4 and nt in nq:
            score += 0.12

    # Ordered bigram bonus
    if len(terms) >= 2:
        bigrams = [f"{terms[i]} {terms[i + 1]}" for i in range(len(terms) - 1)]
        bg_hits = sum(1 for bg in bigrams if bg in joined or bg.replace(" ", "") in joined)
        score += 0.12 * (bg_hits / len(bigrams))

    # Core entity presence signal (strong penalty if target entity is completely absent)
    if pq and pq.core_entities:
        ent_matched = sum(1 for e in pq.core_entities if e.lower() in joined)
        if ent_matched == len(pq.core_entities):
            score += 0.12
        elif ent_matched == 0:
            score *= 0.45

    # Demote enterprise directory farms when user didn't ask for corporate registry info
    if pq is not None and not wants_corp_registry(pq) and is_corp_directory_domain(h.url):
        score *= 0.35

    # Reward hits with real images when searching for photos/images
    if pq is not None and (pq.category == "image" or "images" in (pq.verticals or [])):
        if (h.media or {}).get("images"):
            score += 0.12

    # Authority & originality calibration: official/primary origins outrank repost aggregators
    from .quality import authority_profile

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
    clean_q = content_query(query)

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
        snip = (h.snippet or (h.text or ""))[:105].replace("\n", " ")
        lines.append(f"[{i}] {h.title[:78]}{tag_str} | {url_domain(h.url)} | {snip}")
    items = "\n".join(lines)
    ent_note = f"Entities: {', '.join(pq.core_entities)}\n" if (pq and pq.core_entities) else ""
    prompt = (
        "Grade each result 0-3 for an AI Agent search engine (best-to-worst). "
        "3=direct authoritative/official answer; 2=relevant & helpful; 1=tangential/shallow; "
        "0=irrelevant noise, wrong entity, dictionary spam, or enterprise-credit directories (企查查/水滴信用/爱企查/启信宝) unless asking for corporate filings. "
        "Prefer official/primary sources over repost portals.\n"
        'Return compact JSON only: {"grades":[{"i":0,"s":3},...]}\n'
        f"Query: {query}\n{ent_note}{items}"
    )
    sig = "|".join(f"{h.norm_url}:{(h.snippet or '')[:48]}" for h in hits)
    ck = "llm_rr:v2:" + hashlib.md5(f"{query}||{sig}".encode()).hexdigest()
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


# --------------------------------------------------------------------------- highlights
_BOILERPLATE_SENT_RE = re.compile(
    r"(设为首页|使用百度前必读|京ICP证|ICP备\d+号|All Rights Reserved|Copyright\s*©|点击查看|扫码关注|下载APP|打开APP)",
    re.I,
)
_FACT_DENSITY_RE = re.compile(
    r"(\d{4}\s*年|\d+(?:\.\d+)?%|\d+(?:\.\d+)?\s*(?:万|亿|倍|ms|GB|MB|TB|x|tokens)|"
    r"法定代表人|创始人|副总经理|董事长|提出|架构|支持|实现|propose|introduce|benchmark|throughput|latency)",
    re.I,
)


def make_highlights(text: str, query: str, max_chars: int = 300, max_items: int = 3) -> list[str]:
    if not text:
        return []
    sents = split_sentences(text)
    if not sents:
        return [text[:max_chars]]
    terms = tokenize_for_match(query)
    if not terms:
        return [sents[0][:max_chars]]
    scored = []
    for i, sent in enumerate(sents):
        s_clean = sent.strip()
        if len(s_clean) < 12 or _BOILERPLATE_SENT_RE.search(s_clean):
            continue
        low = s_clean.lower()
        matched_cnt = sum(1 for t in terms if t in low)
        if matched_cnt == 0:
            continue
        cov = matched_cnt / len(terms)
        # Heavily reward deep buried passages where MULTIPLE query anchors co-occur with concrete facts
        cooccur_bonus = 0.28 if (len(terms) >= 2 and matched_cnt >= min(len(terms), 2)) else 0.0
        fact_bonus = 0.12 if _FACT_DENSITY_RE.search(s_clean) else 0.0
        pos_bonus = 0.08 * (1 - min(i, 60) / 60.0)
        length_ok = 0.10 if 35 <= len(s_clean) <= max_chars else 0.0
        scored.append((cov + cooccur_bonus + fact_bonus + pos_bonus + length_ok, i, s_clean))
    if not scored:
        return [text[:max_chars]]
    scored.sort(key=lambda x: (-x[0], x[1]))
    picked = sorted(scored[:max_items], key=lambda x: x[1])
    groups: list[list[tuple[int, str]]] = []
    for _, i, sent in picked:
        if groups and i == groups[-1][-1][0] + 1:
            groups[-1].append((i, sent))
        else:
            groups.append([(i, sent)])
    out, total = [], 0
    for g in groups:
        sent = " ".join(x[1].strip() for x in g)[:max_chars]
        if total + len(sent) > max_chars * max_items:
            break
        out.append(sent)
        total += len(sent)
    return out or [text[:max_chars]]


def with_highlights(query: str, hits: list[SearchHit], max_chars: int | None = None) -> None:
    s = get_settings()
    mc = max_chars or s.highlight_max_chars
    query = content_query(query)
    for h in hits:
        if h.text:
            h.highlights = make_highlights(h.text, query, mc)
        elif h.snippet:
            h.highlights = [h.snippet[:mc]]
