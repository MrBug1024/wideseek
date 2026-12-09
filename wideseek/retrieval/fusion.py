"""Result fusion: weighted RRF over provider lists, spam/enterprise-farm demotion, diversity cap & post-filters."""
from __future__ import annotations

import logging
import math
import re
from collections import defaultdict

from ..config import get_settings
from ..models import ParsedQuery, SearchHit
from ..utils import url_domain

log = logging.getLogger("wideseek.fusion")

_BAD_DOMAINS = {
    ".schema.org",
    "w3.org",
    "example.com",
    "example.org",
    "localhost",
    "youtube.com/redirect",
    "ai.so.com",
    "api.crossref.org",
    "api.openalex.org",
    "api.semanticscholar.org",
    "api.github.com",
}
_BAD_URL_RE = re.compile(
    r"(^https?://api\.(?:crossref|openalex|semanticscholar|github)\.|/v1/works/[^/]+/transform\b)",
    re.I,
)

# Chinese character dictionary / decoy domains (filtered unless user actually asks about a character)
_DICT_SPAM_DOMAINS = {
    "zdic.net",
    "hanyuguoxue.com",
    "hgcha.com",
    "chagushici.com",
    "hanyu.baidu.com",
    "xh.5156edu.com",
    "zd.diyifanwen.com",
}
_DICT_TITLE_RE = re.compile(
    r"(汉语汉字|汉语文字|中华姓氏|的拼音[,，]|字的意思|部首[,，、]笔画|的意思与解释|历史上的\d+位杰出人物)",
    re.I,
)
_DICT_INTENT_RE = re.compile(r"(汉字|拼音|部首|笔画|组词|怎么读|的意思|姓氏|字源|definition|meaning|etymology)", re.I)

# Enterprise-registry / scraper directory farms that flood domestic search results whenever any company name appears
CORP_DIRECTORY_DOMAINS = {
    "qcc.com",
    "qichacha.com",
    "qichamao.com",
    "tianyancha.com",
    "tianyancha.cn",
    "aiqicha.baidu.com",
    "aiqicha.com",
    "xin.baidu.com",
    "qixin.com",
    "qixin007.com",
    "shuidi.cn",
    "shuididp.cn",
    "qinainai.com",
    "riskbird.com",
    "yellowurl.cn",
    "huaxiataike.com",
    "jobui.com",
    "kanzhun.com",
    "qianzhan.com",
    "10100.com",
    "leshanvc.net",
    "11467.com",
    "huangye88.com",
    "b2b.hc360.com",
}
_CORP_URL_RE = re.compile(r"(1688\.com/xinyong/|/company_annual_|/owner_resume\?|/firm_[a-z0-9]+|企业黄页|企业工商信用信息)", re.I)

_CORP_REGISTRY_INTENT_RE = re.compile(
    r"(工商|企查查|天眼查|爱企查|启信宝|水滴信用|注册资本|股权|股东|信用代码|企业年报|法律诉讼|企业风险|经营范围|企业信息|公司简介)"
    # Corporate roles: the ONLY sources that answer "法人是谁" are the registry sites, so they must
    # not be filtered out as directory spam.
    r"|(法人|法定代表人|法人代表|实控人|实际控制人|受益所有人|董监高|主要人员|高管|董事长|总经理|监事|董事|合伙人|创始人)"
    # Registration / filing attributes
    r"|(实缴资本|注册资金|统一社会信用代码|成立日期|工商登记|营业执照|注册地址|经营地址|企业类型|所属行业"
    r"|人员规模|核准日期|对外投资|分公司|子公司|控股|参股|行政处罚|经营异常|被执行人|失信|参保人数|年报"
    r"|股权结构|股权穿透|上市|股票代码|证券代码|法定代表人|企业信用)",
    re.I,
)

# Categories where strict hard-filtering is appropriate (narrow verticals); broad/cross-cutting intents use soft boosting
_HARD_FILTER_CATS = {"research paper", "github", "pdf", "video", "patent", "dataset", "jobs"}


def is_corp_directory_domain(url_or_dom: str) -> bool:
    if _CORP_URL_RE.search(url_or_dom or ""):
        return True
    dom = url_domain(url_or_dom) if "://" in url_or_dom else url_or_dom.lower().removeprefix("www.")
    return any(dom == d or dom.endswith("." + d) for d in CORP_DIRECTORY_DOMAINS)


def wants_corp_registry(pq: ParsedQuery) -> bool:
    if any(v in (pq.verticals or []) for v in ("images", "people")) or pq.category in ("image", "people"):
        return False
    if pq.category == "company":
        return True
    q = f"{pq.original or ''} {pq.search_query or ''}"
    if _CORP_REGISTRY_INTENT_RE.search(q):
        return True
    # Searching a full Chinese legal company name (without photo/LinkedIn intent) legitimately needs
    # primary corporate registry & annual report sources (企查查/启信宝/爱企查/红盾)
    if re.search(r"[\u4e00-\u9fff]{4,24}(?:有限责任公司|股份有限公司|有限公司)", q) and not re.search(
        r"(照片|头像|领英|linkedin|面试|面经|招聘)", q, re.I
    ):
        return True
    return False


def _is_dict_spam(h: SearchHit, pq: ParsedQuery) -> bool:
    if _DICT_INTENT_RE.search(pq.original or ""):
        return False
    dom = url_domain(h.url)
    if any(dom == d or dom.endswith("." + d) for d in _DICT_SPAM_DOMAINS):
        return True
    if _DICT_TITLE_RE.search(h.title or ""):
        return True
    return False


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
    from .quality import authority_profile, deduplicate_canonical, filter_irrelevant_hits

    s = get_settings()
    k = s.rrf_k
    by_url: dict[str, SearchHit] = {}
    scores: dict[str, float] = defaultdict(float)
    raw_url_dups = 0
    for provider_name, hits in lists.items():
        base = provider_name.split("@")[0]
        w = float(s.source_weights.get(provider_name, s.source_weights.get(base, 0.8)))
        for h in hits:
            if not h.url or not h.url.startswith("http"):
                continue
            u = h.norm_url
            if u in by_url:
                by_url[u].merge(h)
                raw_url_dups += 1
            else:
                by_url[u] = h
                h.sources = []
            if provider_name not in by_url[u].sources:
                by_url[u].sources.append(provider_name)
            scores[u] += w * 1.0 / (k + h.rank + 1)

    merged = list(by_url.values())
    allow_corp = wants_corp_registry(pq)
    want_images = pq.category == "image" or "images" in (pq.verticals or [])

    for h in merged:
        # Local neural cache corroboration gets half weight so stale cached pages never drown fresh primary docs
        non_neural_srcs = [src for src in h.sources if not src.startswith("neural")]
        has_neural = len(non_neural_srcs) < len(h.sources)
        eff_extra_srcs = max(0.0, (len(non_neural_srcs) - 1) + (0.45 if (has_neural and non_neural_srcs) else 0.0))
        h.fused_score = scores[h.norm_url] + s.multi_source_boost * eff_extra_srcs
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
        # Heavily demote Chinese enterprise-directory scraper farms unless user explicitly wants corporate/工商 info
        if not allow_corp and is_corp_directory_domain(h.url):
            h.fused_score *= 0.25

    merged.sort(key=lambda h: -h.fused_score)
    pre_filter = len(merged)
    merged = apply_filters(merged, pq)
    filtered_domain_spam = pre_filter - len(merged)

    # Strict relevance precision gate (runs even in fast mode — drops completely unrelated noise!)
    filtered_irrelevant = 0
    if strict_filter and len(pq.search_query.strip()) >= 2:
        cleaned, dropped_rel = filter_irrelevant_hits(merged, pq, strict=True)
        # Keep cleaned even if smaller than limit (precision > padding with garbage!)
        merged = cleaned
        filtered_irrelevant = dropped_rel

    # Content-level canonical deduplication: collapse syndicated reposts to the single best original source
    deduped_content = 0
    if dedup_canonical and len(merged) >= 2:
        merged, deduped_content = deduplicate_canonical(merged, pq)

    # Diversity & enterprise-directory capping (unless explicit domain filter is active)
    if not pq.include_domains:
        diverse: list[SearchHit] = []
        dom_counts: dict[str, int] = defaultdict(int)
        corp_dir_count = 0
        max_corp_dir = 4 if allow_corp else 1
        overflow: list[SearchHit] = []
        for h in merged:
            dom = url_domain(h.url)
            is_corp = is_corp_directory_domain(dom)
            if is_corp:
                if corp_dir_count >= max_corp_dir:
                    overflow.append(h)
                    continue
                corp_dir_count += 1
            if dom_counts[dom] >= 2:
                overflow.append(h)
                continue
            dom_counts[dom] += 1
            diverse.append(h)
        # Only backfill non-corp overflow if we still don't have enough results
        if len(diverse) < limit:
            for h in overflow:
                if len(diverse) >= limit:
                    break
                if not allow_corp and is_corp_directory_domain(h.url) and corp_dir_count >= 2:
                    continue
                diverse.append(h)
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
        if any(b in dom for b in _BAD_DOMAINS) or _BAD_URL_RE.search(h.url or ""):
            continue
        if _is_dict_spam(h, pq):
            continue
        if inc and not any(dom == d or dom.endswith("." + d) for d in inc):
            continue
        if exc and any(dom == d or dom.endswith("." + d) for d in exc):
            continue
        if cat and cat != "general" and h.category and h.category != cat:
            # Only hard-drop mismatched categories on strictly typed verticals so news/blog articles
            # containing a person's bio or photo are NOT destroyed when category="image"/"people"/"social".
            if cat in _HARD_FILTER_CATS:
                if pq.explicit_category:
                    if h.category != "general":
                        continue
                else:
                    if cat in {"research paper", "github", "pdf", "video", "patent", "dataset"} and h.category != "general":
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
