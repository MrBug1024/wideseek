"""SearXNG metasearch provider (self-hosted, free) with Bing decoy guard & clean query variants."""
from __future__ import annotations

import asyncio
import logging
import re

from ..http import fetch_json
from ..models import ParsedQuery, SearchHit, guess_category
from ..utils import url_domain
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.searxng")

_LANG_MAP = {
    "zh": "zh-CN",
    "en": "en-US",
    "ja": "ja-JP",
    "ko": "ko-KR",
    "de": "de-DE",
    "fr": "fr-FR",
    "es": "es-ES",
    "ru": "ru-RU",
}

# SearXNG categories we add for each vertical. Academic/social/images are served by
# direct providers (arXiv/OpenAlex/HN/360Images/Toutiao/Wikipedia/StackOverflow).
_VERTICAL_CATEGORIES = {
    "academic": [],
    "code": ["it"],
    "docs": ["it"],
    "news": ["news"],
    "social": [],
    "people": [],
    "jobs": [],
    "images": [],
    "videos": ["videos"],
    "finance": ["news"],
}

# Clean single-term hints (avoid parenthesized English OR syntax that breaks 360search/sogou)
_CATEGORY_QUERY_HINT: dict[str, str] = {
    "jobs": "招聘",
    "patent": "专利",
    "dataset": "dataset",
}

# Dictionary/character-lookup domains & title markers that cn.bing.com serves when it truncates a query
_DICT_DOMAINS = {
    "zdic.net",
    "hanyuguoxue.com",
    "hgcha.com",
    "chagushici.com",
    "hanyu.baidu.com",
    "xh.5156edu.com",
    "zd.diyifanwen.com",
    "merriam-webster.com",
    "dictionary.cambridge.org",
    "oxfordlearnersdictionaries.com",
}
_DICT_TITLE_RE = re.compile(
    r"(汉语汉字|汉语文字|中华姓氏|的拼音[,，]|字的意思|部首[,，、]笔画|的意思与解释|历史上的\d+位杰出人物|Definition\s*&\s*Meaning|English meaning\s*-\s*Cambridge)",
    re.I,
)
_DICT_INTENT_RE = re.compile(r"(汉字|拼音|部首|笔画|组词|怎么读|的意思|姓氏|字源|definition|meaning|etymology)", re.I)

# Generic words that should NEVER be searched alone as an @en variant when Chinese entities were stripped
_BARE_VARIANT_STOPS = {
    "linkedin",
    "github",
    "twitter",
    "reddit",
    "youtube",
    "bilibili",
    "zhihu",
    "weibo",
    "news",
    "photo",
    "image",
    "video",
    "blog",
    "forum",
    "profile",
    "resume",
    "company",
    "official website",
    "tutorial",
    "documentation",
    "install",
    "download",
    "latest",
    "best",
    "review",
    "comparison",
    "jobs",
    "hiring",
    "careers",
    "paper",
    "survey",
}


def _is_dictionary_decoy(query: str, title: str, url: str) -> bool:
    if _DICT_INTENT_RE.search(query):
        return False
    dom = url_domain(url)
    if any(dom == d or dom.endswith("." + d) for d in _DICT_DOMAINS):
        return True
    if _DICT_TITLE_RE.search(title or ""):
        return True
    return False


def _filter_bing_decoys(query: str, rows: list[SearchHit]) -> list[SearchHit]:
    """Detect and reject cn.bing.com first-token-truncated / decoy SERP responses.

    cn.bing.com frequently truncates multi-term Chinese (and some English) HTTP queries down
    to the first character or first word (e.g. '杨大琼 LinkedIn' -> '杨 汉语汉字',
    'Python FastAPI 教程' -> Python.org only, '小米 SU7 最新消息' -> 小米商城 only).
    """
    if not rows:
        return rows
    from ..keywords import tokenize_for_match

    # 1. Count dictionary/single-char decoy pages
    dict_flags = [_is_dictionary_decoy(query, h.title, h.url) for h in rows]
    dict_ratio = sum(dict_flags) / len(rows)
    if dict_ratio >= 0.30:
        log.info("bing decoy SERP rejected for %r (%.0f%% dictionary decoys)", query, dict_ratio * 100)
        return []

    kept = [h for h, is_d in zip(rows, dict_flags) if not is_d]
    if not kept:
        return []

    # 2. First-token truncation & random cached decoy SERP guard (applies to BOTH EN and ZH queries!)
    terms = tokenize_for_match(query)
    if terms:
        overlap_hits = 0
        later_match = 0
        multi_match = 0
        later_terms = terms[1:] if len(terms) >= 2 else []
        for h in kept[:8]:
            blob = f"{h.title} {h.snippet} {h.url}".lower()
            matched = [t for t in terms if t in blob]
            if matched:
                overlap_hits += 1
            if len(matched) >= 2:
                multi_match += 1
            if later_terms and any(t in blob for t in later_terms):
                later_match += 1
        # Reject completely unrelated decoy SERP (e.g. cn.bing returning random cached pages like 江苏省考)
        if overlap_hits / min(len(kept), 8) < 0.25:
            log.info("bing unrelated decoy SERP rejected for %r (overlap=%d/%d)", query, overlap_hits, min(len(kept), 8))
            return []
        # Reject first-token-truncated SERP on multi-term queries
        if len(terms) >= 2 and later_match == 0 and multi_match == 0:
            log.info("bing first-token-truncated SERP rejected for %r (terms=%s)", query, terms[:5])
            return []
        if re.search(r"[\u4e00-\u9fff]", query):
            from ..retrieval.quality import extract_zh_company_info

            # Catch cn.bing.com city-prefix truncation on Chinese company names
            # (e.g. '贵阳优创办公商业管理有限公司' -> Bing returning '贵阳市_百度百科' / '贵阳旅游攻略')
            comps = extract_zh_company_info(query)
            if comps:
                brands = [c["brand"] for c in comps if c.get("brand")]
                if brands and not any(
                    any(b in f"{h.title} {h.snippet}" for b in brands) for h in kept[:8]
                ):
                    log.info("bing company-prefix-truncated SERP rejected for %r (brands=%s)", query, brands)
                    return []
            filtered = [
                h for h in kept
                if any(t in f"{h.title} {h.snippet} {h.url}".lower() for t in terms)
            ]
            if not filtered:
                log.info("bing zero-overlap Chinese SERP rejected for %r", query)
                return []
            kept = filtered

    return kept


def _worth_en_variant(orig_query: str, primary_q: str, variant: str) -> bool:
    """Only trigger a secondary @en search when the English variant carries real topical substance."""
    v = variant.strip().lower()
    if not v or len(v) < 6 or v == primary_q.lower():
        return False
    # Never run a bare platform/intent word like "linkedin" when Chinese entity names were stripped
    if v in _BARE_VARIANT_STOPS:
        return False
    tokens = [t for t in re.findall(r"[a-z0-9_\-\+\.#]+", v) if len(t) > 1]
    substantive = [t for t in tokens if t not in _BARE_VARIANT_STOPS]
    if not substantive:
        return False
    # If original query is mostly Chinese, a lossy dictionary translation of fragments
    # (e.g. '河南实验中学 ...' -> 'experiment') is pure noise. Require >=2 substantive English
    # tokens AND at least one Latin-script token the user literally wrote (e.g. 'SU7 Ultra').
    cjk_cnt = len(re.findall(r"[\u4e00-\u9fff]", orig_query))
    if cjk_cnt >= 3:
        if len(substantive) < 2:
            return False
        orig_latin = {t for t in re.findall(r"[a-z0-9_\-\+\.#]+", orig_query.lower()) if len(t) > 1}
        if not any(t in orig_latin for t in substantive):
            return False
    return True


# Noisy engines that leak irrelevant results when SearXNG uses default settings
_BLOCKED_SEARXNG_ENGINES = {
    "naver",
    "gentoo",
    "arch linux wiki",
    "mankier",
    "chefkoch",
    "piratebay",
    "kickass",
    "solidtorrents",
    "bt4g",
    "wordnik",
    "dictzone",
    "etymonline",
    "wiktionary",
    "mymemory translated",
    "lingva",
    "wttr.in",
    "currency",
}


class SearxngProvider(SearchProvider):
    name = "searxng"
    vertical = "web"

    def __init__(self, base_url: str, categories: list[str], timeout: float, page_size: int = 15):
        self.base_url = base_url.rstrip("/")
        self.categories = categories
        self.timeout = timeout
        self.page_size = page_size
        self._down_until: float = 0.0

    def describe(self) -> dict:
        return {**super().describe(), "url": self.base_url, "categories": self.categories}

    async def health(self) -> bool:
        from ..http import get_client

        try:
            r = await (await get_client()).get(f"{self.base_url}/healthz", timeout=3.0)
            ok = r.status_code == 200
            if ok:
                self._down_until = 0.0
            return ok
        except Exception:
            return False

    async def search(self, pq: ParsedQuery, limit: int, *, pageno: int = 1) -> list[SearchHit]:
        import time

        from ..keywords import english_variant, web_query

        if time.monotonic() < self._down_until:
            return []
        primary_q = web_query(pq.search_query)
        hits, reachable = await self._search(pq, limit, primary_q, variant="", pageno=pageno)
        if not reachable:
            self._down_until = time.monotonic() + 5.0
            return []

        # Secondary @en query ONLY when the English variant has real topical substance
        variant = english_variant(pq.search_query)
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", pq.search_query))
        if has_cjk and _worth_en_variant(pq.search_query, primary_q, variant):
            more, _ = await self._search(pq, limit, variant, variant="@en", lang="en-US", pageno=pageno)
            hits += more

        # Clean single-word category hint only for explicit vertical categories where it helps
        if pq.explicit_category and pq.category in _CATEGORY_QUERY_HINT and not pq.include_domains:
            hint = _CATEGORY_QUERY_HINT[pq.category]
            if hint.lower() not in primary_q.lower():
                v_hits, _ = await self._search(pq, limit, f"{primary_q} {hint}", variant="@cat", pageno=pageno)
                hits += v_hits
        return hits

    async def _search(
        self, pq: ParsedQuery, limit: int, query: str, *, variant: str = "", lang: str | None = None, pageno: int = 1
    ) -> tuple[list[SearchHit], bool]:
        categories = list(
            dict.fromkeys(self.categories + [c for v in pq.verticals for c in _VERTICAL_CATEGORIES.get(v, [])])
        )
        params: dict = {
            "q": query,
            "format": "json",
            "categories": ",".join(categories),
            "pageno": max(1, int(pageno)),
            "safesearch": 0,
        }
        lang = lang or pq.lang
        if lang in _LANG_MAP:
            params["language"] = _LANG_MAP[lang]
        if pq.include_domains and len(pq.include_domains) <= 2:
            if not re.search(r"[\u4e00-\u9fff]", query):
                # English/global queries: standard site: operator works accurately on Google/Bing
                site_ops = " OR ".join(f"site:{d.replace('www.', '')}" for d in pq.include_domains)
                params["q"] = f"{query} {site_ops}" if len(pq.include_domains) == 1 else f"{query} ({site_ops})"
            else:
                # Domestic engines often ignore site:; use domain name as keyword (strict filter runs in fusion.py)
                params["q"] = f"{query} {' '.join(d.replace('www.', '') for d in pq.include_domains)}"
        if pq.start_date:
            days = (__import__("datetime").date.today() - pq.start_date).days
            if days <= 1:
                params["time_range"] = "day"
            elif days <= 7:
                params["time_range"] = "week"
            elif days <= 31:
                params["time_range"] = "month"
            elif days <= 366:
                params["time_range"] = "year"
        data = await fetch_json(
            f"{self.base_url}/search",
            params=params,
            headers={"Accept": "application/json"},
            timeout=self.timeout,
            retries=0,
            cache_key=f"sx:v3:{params['q']}:{params.get('language','')}:{','.join(categories)}:{params['pageno']}",
            cache_ttl=1800,
        )
        if not data:
            log.warning("searxng%s returned nothing for %r", variant, query)
            return [], False
        unresp = data.get("unresponsive_engines") or []
        broken = [
            u for u in unresp if isinstance(u, list) and len(u) > 1 and u[1] not in ("timeout",) and "bing" in str(u[0])
        ]
        if broken and not any(r.get("engine") == "bing" for r in data.get("results", [])):
            await asyncio.sleep(0.8)
            data = (
                await fetch_json(
                    f"{self.base_url}/search",
                    params={**params, "pn": params["pageno"]},
                    headers={"Accept": "application/json"},
                    timeout=self.timeout,
                    retries=0,
                    cache_key=None,
                )
            ) or data
            unresp = data.get("unresponsive_engines") or []
        if unresp:
            log.info("searxng unresponsive engines: %s", [u[0] if isinstance(u, list) else u for u in unresp])

        by_engine: dict[str, list[dict]] = {}
        is_ko = (lang or "").startswith("ko")
        allow_news_engine = pq.intent in ("news", "finance") or "news" in (pq.verticals or []) or pq.start_date is not None
        for r in data.get("results", []):
            url = (r.get("url") or "").strip()
            if not url.startswith("http"):
                continue
            # Guard against malformed concatenated URLs (e.g. "https://a.comhttps://b.com")
            if url.count("http://") + url.count("https://") > 1:
                m_u = re.match(r"^(https?://.+?)(?=https?://)", url)
                if m_u:
                    url = m_u.group(1)
                    r = {**r, "url": url}
            engine = (r.get("engine") or "searxng").lower()
            if engine in _BLOCKED_SEARXNG_ENGINES and not (engine == "naver" and is_ko):
                continue
            if engine == "brave.news" and not allow_news_engine:
                continue
            if len(by_engine.get(engine, [])) >= max(limit, self.page_size):
                continue
            by_engine.setdefault(engine, []).append(r)

        hits: list[SearchHit] = []
        for engine, rows in by_engine.items():
            rows.sort(key=lambda r: -(float(r.get("score") or 0.0)))
            mx = max((float(r.get("score") or 0.0) for r in rows), default=1.0) or 1.0
            engine_hits: list[SearchHit] = []
            for i, r in enumerate(rows):
                url = r.get("url") or ""
                snippet = r.get("content") or ""
                title = r.get("title") or ""
                cat = guess_category(url, title, snippet)
                extra: dict = {}
                if r.get("img_src"):
                    extra["thumbnail"] = r["img_src"]
                if r.get("template") == "paper.html":
                    extra["authors"] = r.get("authors")
                    extra["doi"] = r.get("doi")
                    extra["pdf_url"] = r.get("pdf_url")
                    extra["journal"] = r.get("journal")
                    extra["publisher"] = r.get("publisher")
                    extra["type"] = "paper"
                    cat = "research paper"
                elif r.get("template") == "video.html":
                    cat = "video"
                    extra["duration"] = r.get("duration")
                    extra["author"] = r.get("author")
                elif r.get("template") == "repo.html":
                    cat = "github"
                    extra["stars"] = r.get("stars")
                    extra["forks"] = r.get("forks")
                    extra["language"] = r.get("language")
                elif engine == "hackernews":
                    cat = "social"
                elif engine == "github":
                    cat = "github"
                engine_hits.append(
                    SearchHit(
                        url=url,
                        title=re.sub(r"\s+", " ", title).strip(),
                        snippet=re.sub(r"\s+", " ", snippet).strip(),
                        source=f"searxng:{engine}{variant}",
                        score=float(r.get("score") or 0.0) / mx,
                        rank=i,
                        published_date=to_iso_date(r.get("publishedDate")),
                        category=cat,
                        author=r.get("author"),
                        extra=extra,
                    )
                )
            if engine == "bing":
                engine_hits = _filter_bing_decoys(query, engine_hits)
            hits.extend(engine_hits)

        log.info(
            "searxng%s: %d hits for %r (%s)",
            variant,
            len(hits),
            query,
            ", ".join(sorted({h.source for h in hits})),
        )
        return hits, True
