"""SearXNG metasearch provider (self-hosted, free) with Bing decoy guard & clean query variants."""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
import re

from ..config import get_settings
from ..http import fetch_json
from ..models import ParsedQuery, SearchHit, guess_category
from ..retrieval.subject import lookup_subject
from .base import SearchProvider, to_iso_date
from .wechat import WechatArticlesProvider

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

def _filter_truncated_serp(query: str, rows: list[SearchHit]) -> list[SearchHit]:
    """Detect lists that answer only a prefix of a multi-term search."""
    if not rows:
        return rows
    from ..keywords import tokenize_for_match

    subject = lookup_subject(query)
    if subject:
        # Evaluate individual results, including bylines and profile paths beyond
        # the first page of snippets. Neighbouring off-topic hits are independent.
        return [h for h in rows if subject.evidence_fields(
            url=h.url, title=h.title, author=h.author or "", snippet=h.snippet,
        )]
    kept = rows
    terms = tokenize_for_match(query)
    if terms:
        # A bad first screen does not invalidate a later result. Check the whole
        # bounded list before rejecting it for answering a truncated query.
        fields = [f"{h.title} {h.snippet} {h.url.partition('?')[0]}".casefold() for h in kept]
        matches = [sum(term in text for term in terms) for text in fields]
        head = matches[:8]
        if sum(bool(n) for n in head) < len(head) / 4:
            return [h for h, n in zip(kept, matches, strict=True) if n >= min(2, len(terms))]
        if len(terms) >= 2 and not any(t in text for text in fields[:8] for t in terms[1:]):
            return [h for h, n in zip(kept, matches, strict=True) if n >= 2]
        if re.search(r"[\u4e00-\u9fff]", query):
            from ..retrieval.quality import extract_zh_company_info

            # Catch cn.bing.com city-prefix truncation on Chinese company names
            # (e.g. '贵阳优创办公商业管理有限公司' -> Bing returning '贵阳市_百度百科' / '贵阳旅游攻略')
            comps = extract_zh_company_info(query)
            if comps:
                brands = [c["brand"] for c in comps if c.get("brand")]
                if brands and not any(
                    any(b in f"{h.title} {h.snippet}" for b in brands) for h in kept
                ):
                    log.info("company-prefix-truncated SERP rejected for %r (brands=%s)", query, brands)
                    return []
            filtered = [
                h for h in kept
                if any(t in f"{h.title} {h.snippet} {h.url}".lower() for t in terms)
            ]
            if not filtered:
                log.info("zero-overlap Chinese SERP rejected for %r", query)
                return []
            kept = filtered

    return kept


def _worth_en_variant(orig_query: str, primary_q: str, variant: str) -> bool:
    """Only trigger a secondary @en search when the English variant carries real topical substance."""
    v = variant.strip().lower()
    if not v or len(v) < 6 or v == primary_q.lower():
        return False
    substantive = re.findall(r"[a-z0-9][a-z0-9_.+#-]*", v)
    if len(substantive) < 2:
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


def _news_window(pq: ParsedQuery) -> int:
    if pq.category != "news" or pq.start_date or pq.end_date or re.search(r"\d{4}", pq.original):
        return 0
    return get_settings().news_default_window_days


def _web_queries(pq: ParsedQuery) -> list[tuple[str, str, str | None]]:
    from ..keywords import web_english_variant, web_query
    from ..retrieval.intent_guard import _QUOTED_RE
    from ..retrieval.subject import _OPERATOR_RE

    primary = pq.literal_web_query if pq.literal_web_query is not None else pq.search_query
    # Carry caller-written operators and exact phrases even into shortened retries.
    required = [m[0] for m in _OPERATOR_RE.finditer(pq.original) if not m[0].casefold().startswith("site:")]
    required.extend(m[0] for m in _QUOTED_RE.finditer(pq.original))
    if required:
        missing = [part for part in required if part not in primary]
        return [(" ".join([primary, *missing]), "", None)]

    queries: list[tuple[str, str, str | None]] = [(primary, "", None)]
    compact, tag, language = web_query(pq.search_query), "@terms", None
    if re.search(r"[\u4e00-\u9fff]", pq.search_query):
        english = web_english_variant(pq.search_query)
        subject = lookup_subject(pq.original)
        if (not subject or subject.in_query(english)) and _worth_en_variant(pq.search_query, primary, english):
            compact, tag, language = english, "@en", "en"
    if compact and compact.casefold() != primary.strip().strip(" ?？！!，,。").casefold():
        queries.append((compact, tag, language))
    elif _news_window(pq):
        queries.append((primary, "@recent", None))
    return queries


class SearxngProvider(SearchProvider):
    name = "searxng"
    vertical = "web"

    def __init__(self, base_url: str, categories: list[str], timeout: float, page_size: int = 15):
        self.base_url = base_url.rstrip("/")
        self.categories = categories
        self.timeout = timeout
        self.page_size = page_size
        self._down_until: float = 0.0
        # Circuit breaker: a single timeout under concurrent load must not blank out every
        # in-flight query for the next few seconds; only trip after repeated failures.
        self._fail_streak: int = 0

    def describe(self) -> dict:
        return {**super().describe(), "url": self.base_url, "categories": self.categories}

    async def health(self) -> bool:
        from ..http import get_client

        try:
            r = await (await get_client()).get(f"{self.base_url}/healthz", timeout=3.0)
            ok = r.status_code == 200
            if ok:
                self._down_until = 0.0
                self._fail_streak = 0
            return ok
        except Exception:
            return False

    async def search_page(self, pq: ParsedQuery, limit: int, pageno: int) -> list[SearchHit]:
        return await self.search(pq, limit, pageno=pageno)

    async def search(self, pq: ParsedQuery, limit: int, *, pageno: int = 1) -> list[SearchHit]:
        import time

        if time.monotonic() < self._down_until:
            return []

        async def run(query: str, tag: str, lang: str | None) -> tuple[list[SearchHit], bool]:
            try:
                return await asyncio.wait_for(
                    self._search(pq, limit, query, variant=tag, lang=lang, pageno=pageno),
                    timeout=min(self.timeout, 5.2),
                )
            except Exception as exc:  # A failed secondary index must not discard completed results.
                log.debug("searxng variant %r failed: %s", tag, exc)
                return [], False

        results = await asyncio.gather(*(run(q, tag, lang) for q, tag, lang in _web_queries(pq)))
        if any(reachable for _, reachable in results):
            self._fail_streak = 0
            self._down_until = 0.0
            return [hit for hits, _ in results for hit in hits]
        self._fail_streak += 1
        s = get_settings()
        if self._fail_streak >= s.searxng_failure_threshold:
            self._down_until = time.monotonic() + s.searxng_cooldown_seconds
        return []

    async def _search(
        self, pq: ParsedQuery, limit: int, query: str, *, variant: str = "", lang: str | None = None, pageno: int = 1
    ) -> tuple[list[SearchHit], bool]:
        verticals = pq.verticals if variant or pq.explicit_category else []
        categories = list(dict.fromkeys(self.categories + [c for v in verticals for c in _VERTICAL_CATEGORIES.get(v, [])]))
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
        if pq.include_domains:
            # Pass an explicit source constraint in the engine's query syntax in
            # every language. Fusion still checks actual returned destinations.
            site_ops = " OR ".join(f"site:{d.removeprefix('www.')}" for d in pq.include_domains)
            params["q"] = f"{query} {site_ops}" if len(pq.include_domains) == 1 else f"{query} ({site_ops})"
        if pq.exclude_domains:
            params["q"] = " ".join([params["q"], *(f"-site:{d}" for d in pq.exclude_domains)])
        days = (dt.date.today() - pq.start_date).days if pq.start_date else (_news_window(pq) if variant else 0)
        if pq.start_date or days:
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
            cache_key=f"sx:v4:{params.get('time_range', '')}:{params['q']}:{params.get('language','')}:{','.join(categories)}:{params['pageno']}",
            cache_ttl=1800,
        )
        if not data:
            log.warning("searxng%s returned nothing for %r", variant, query)
            return [], False
        unresp = data.get("unresponsive_engines") or []
        if unresp:
            log.debug("searxng unresponsive engines: %s", [u[0] if isinstance(u, list) else u for u in unresp])

        by_engine: dict[str, list[dict]] = {}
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
            primary = str(r.get("engine") or "searxng").casefold()
            # SearXNG merges URLs across engines. Its engines field is a set on
            # the server, so never zip it with the independently ordered positions.
            reported = r.get("engines")
            engines = {e.casefold() for e in reported if isinstance(e, str) and e} if isinstance(reported, list) else set()
            if not engines or r.get("engine"):
                engines.add(primary)
            if WechatArticlesProvider.engine in engines and not WechatArticlesProvider.is_article(url):
                continue
            for engine in sorted(engines):
                group = by_engine.setdefault(engine, [])
                if len(group) < max(limit, self.page_size):
                    group.append(r)

        subject = lookup_subject(pq.original)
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
            # Keep raw ranks for corroboration across engines. Fusion admits only
            # verified subjects, but can read a consensus URL on a total miss.
            hits.extend(engine_hits if subject else _filter_truncated_serp(query, engine_hits))

        if subject:
            return hits, True

        # Discard a truncated engine list only with positive cross-engine evidence.
        # This works for newly installed engines and keeps noisy-looking sources when relevant.
        from ..extraction.passages import match_tokens

        terms = set(match_tokens(query))
        if len(by_engine) > 1 and len(terms) >= 2:
            coverage = {h.source: 0 for h in hits}
            for h in hits:
                matched = sum(t in f"{h.title} {h.snippet}".casefold() for t in terms)
                coverage[h.source] = max(coverage[h.source], matched)
            if max(coverage.values(), default=0) == len(terms):
                hits = [h for h in hits if coverage[h.source] > len(terms) / 2]

        log.info(
            "searxng%s: %d hits for %r (%s)",
            variant,
            len(hits),
            query,
            ", ".join(sorted({h.source for h in hits})),
        )
        return hits, True
