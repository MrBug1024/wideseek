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
}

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
    r"(工商|企查查|天眼查|爱企查|启信宝|水滴信用|注册资本|股权|股东|信用代码|企业年报|法律诉讼|企业风险|经营范围|企业信息|公司简介)",
    re.I,
)

# Categories where strict hard-filtering is appropriate (narrow verticals); broad/cross-cutting intents use soft boosting
_HARD_FILTER_CATS = {"research paper", "github", "pdf", "video", "patent", "dataset", "jobs"}


def is_corp_directory_domain(url_or_dom: str) -> bool:
    if _CORP_URL_RE.search(url_or_dom or ""):
        return True
    dom = url_domain(url_or_dom) if "://" in url_or_dom else url_or_dom.lower().lstrip("www.")
    return any(dom == d or dom.endswith("." + d) for d in CORP_DIRECTORY_DOMAINS)


def wants_corp_registry(pq: ParsedQuery) -> bool:
    if pq.category == "company" and not any(v in pq.verticals for v in ("images", "people")):
        return True
    return bool(_CORP_REGISTRY_INTENT_RE.search(pq.original or ""))


def _is_dict_spam(h: SearchHit, pq: ParsedQuery) -> bool:
    if _DICT_INTENT_RE.search(pq.original or ""):
        return False
    dom = url_domain(h.url)
    if any(dom == d or dom.endswith("." + d) for d in _DICT_SPAM_DOMAINS):
        return True
    if _DICT_TITLE_RE.search(h.title or ""):
        return True
    return False


def fuse(lists: dict[str, list[SearchHit]], pq: ParsedQuery, limit: int) -> list[SearchHit]:
    """Weighted Reciprocal Rank Fusion with enterprise-directory demotion, decoy filtering & domain diversity."""
    s = get_settings()
    k = s.rrf_k
    by_url: dict[str, SearchHit] = {}
    scores: dict[str, float] = defaultdict(float)
    for provider_name, hits in lists.items():
        base = provider_name.split("@")[0]
        w = float(s.source_weights.get(provider_name, s.source_weights.get(base, 0.8)))
        for h in hits:
            if not h.url or not h.url.startswith("http"):
                continue
            u = h.norm_url
            if u in by_url:
                by_url[u].merge(h)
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
        h.fused_score = scores[h.norm_url] + s.multi_source_boost * (len(h.sources) - 1)
        h.fused_score += _popularity_bonus(h)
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
    merged = apply_filters(merged, pq)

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
    return merged[:limit]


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
        if any(b in dom for b in _BAD_DOMAINS):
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
