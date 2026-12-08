"""Free direct global & domestic search providers (zero API keys required).

Includes:
- SeznamProvider: global English web search (search.seznam.cz, politely throttled)
- HuggingFaceProvider: AI/ML models & datasets (huggingface.co/api)
- PubMedProvider: biomedical & clinical research (NCBI E-utilities)
- V2exProvider: Chinese tech/dev community discussions (sov2ex.com API)
- WikimediaImagesProvider: global open-licensed images (commons.wikimedia.org API)
- PackageRegistryProvider: npm & crates.io package metadata
"""
from __future__ import annotations

import hashlib
import logging
import re
from urllib.parse import quote

from ..cache import cache_get, cache_set
from ..http import fetch_json, get_client
from ..keywords import content_terms, english_variant, web_query
from ..models import ParsedQuery, SearchHit, guess_category
from ..utils import strip_html
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.global_free")

_CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)
_BOT_UA = "WideSeekBot/0.5 (https://github.com/wideseek; contact@wideseek.local)"


class SeznamProvider(SearchProvider):
    """Global English web search via Seznam (clean HTML SERP, zero cost, politely throttled)."""

    name = "seznam"
    vertical = "web"
    min_interval = 0.35

    def __init__(self, timeout: float = 7.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        # Only run on primarily English/ASCII queries (Seznam defaults to Czech on CJK queries)
        if re.search(r"[\u4e00-\u9fff]", pq.search_query):
            return []
        q = web_query(pq.search_query, max_words=8)
        if len(q) < 3:
            return []
        ck = "seznam:v1:" + hashlib.md5(f"{q}:{limit}".encode("utf-8")).hexdigest()
        items = cache_get(ck)
        if not isinstance(items, list):
            await self.throttle_async()
            try:
                from lxml import html as lhtml

                client = await get_client()
                r = await client.get(
                    "https://search.seznam.cz/",
                    params={"q": q},
                    headers={"User-Agent": _CHROME_UA, "Accept-Language": "en-US,en;q=0.9"},
                    timeout=self.timeout,
                )
                if r.status_code != 200 or not r.text:
                    return []
                dom = lhtml.fromstring(r.text)
                items = []
                seen: set[str] = set()
                for card in dom.xpath('//div[.//h3//a[@href]]'):
                    anchors = card.xpath('.//h3//a[@href]')
                    if not anchors:
                        continue
                    a = anchors[0]
                    url = (a.get("href") or "").strip()
                    title = strip_html("".join(a.xpath(".//text()"))).strip()
                    if not url.startswith("http") or "seznam.cz" in url or not title or url in seen:
                        continue
                    seen.add(url)
                    # Extract nearby paragraph snippet if available
                    p_txts = [strip_html("".join(p.xpath(".//text()"))).strip() for p in card.xpath(".//p")[:2]]
                    snippet = " ".join(x for x in p_txts if x and x != title)[:350]
                    items.append({"title": title[:220], "url": url, "snippet": snippet})
                    if len(items) >= limit:
                        break
                if items:
                    cache_set(ck, items, 1800)
            except Exception as e:  # noqa: BLE001
                log.debug("seznam search failed for %r: %s", q, e)
                return []

        from ..retrieval.quality import extract_query_anchors

        spec = extract_query_anchors(pq)
        czech_re = re.compile(r"(\.cz(?:/|$)|^cz\.|\b(?:o nás|kontakt|úvod|stroje|společnost)\b)", re.I)
        hits: list[SearchHit] = []
        n = max(len(items), 1)
        for i, it in enumerate(items[:limit]):
            title = it["title"]
            url = it["url"]
            snip = it.get("snippet") or ""
            # Reject Czech/Slovak spam pages leaking from Seznam on non-Czech queries
            if czech_re.search(f"{url} {title}"):
                continue
            # Require at least one distinctive non-generic anchor match (blocks Co./Ltd. spam)
            if spec.distinctive_terms:
                blob = f"{title} {snip} {url}".lower()
                if not any(d in blob for d in spec.distinctive_terms):
                    continue
            hits.append(
                SearchHit(
                    url=url,
                    title=title,
                    snippet=snip,
                    source="seznam",
                    score=1.0 - i / (n + 1),
                    rank=len(hits),
                    category=guess_category(url, title, snip),
                    lang="en",
                )
            )
        if hits:
            log.info("seznam: %d hits for %r", len(hits), q)
        return hits


class HuggingFaceProvider(SearchProvider):
    """HuggingFace open models & datasets search API (free, structured JSON)."""

    name = "huggingface"
    vertical = "code"

    def __init__(self, timeout: float = 7.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            q = content_terms(cand, 4)
            if q and len(q) >= 2:
                break
        if not q:
            return []
        is_ds = pq.category == "dataset" or bool(re.search(r"数据集|\bdatasets?\b|benchmark", pq.original, re.I))
        kind = "datasets" if is_ds else "models"
        ck = f"hf:{kind}:" + hashlib.md5(f"{q}:{limit}".encode("utf-8")).hexdigest()
        data = await fetch_json(
            f"https://huggingface.co/api/{kind}",
            params={"search": q, "limit": min(limit, 8), "sort": "downloads", "direction": -1},
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=1,
            cache_key=ck,
            cache_ttl=3600,
        )
        if not isinstance(data, list) or not data:
            return []
        hits: list[SearchHit] = []
        n = max(len(data), 1)
        for i, it in enumerate(data[:limit]):
            rid = it.get("id") or ""
            if not rid:
                continue
            url = f"https://huggingface.co/{'datasets/' if is_ds else ''}{rid}"
            dl = it.get("downloads") or 0
            likes = it.get("likes") or 0
            tags = ", ".join((it.get("tags") or [])[:6])
            snippet = f"HuggingFace {'Dataset' if is_ds else 'Model'} · {dl:,} downloads · {likes} likes · {tags}"
            hits.append(
                SearchHit(
                    url=url,
                    title=f"{rid} · Hugging Face",
                    snippet=snippet[:400],
                    source="huggingface",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    published_date=to_iso_date(it.get("lastModified") or it.get("createdAt")),
                    category="dataset" if is_ds else "github",
                    lang="en",
                    extra={"stars": likes, "topics": (it.get("tags") or [])[:8]},
                )
            )
        if hits:
            log.info("huggingface(%s): %d hits for %r", kind, len(hits), q)
        return hits


class PubMedProvider(SearchProvider):
    """NCBI PubMed biomedical & clinical literature search (official free E-utilities API)."""

    name = "pubmed"
    vertical = "medical"

    def __init__(self, timeout: float = 8.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            t = content_terms(cand, 5)
            if t:
                q = t
                break
        if not q:
            return []
        ck = "pubmed:v1:" + hashlib.md5(f"{q}:{limit}".encode("utf-8")).hexdigest()
        cached = cache_get(ck)
        if isinstance(cached, list):
            rows = cached
        else:
            sr = await fetch_json(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": q, "retmode": "json", "retmax": min(limit, 8)},
                headers={"User-Agent": _BOT_UA},
                timeout=self.timeout,
                retries=1,
            )
            ids = ((sr or {}).get("esearchresult") or {}).get("idlist") or []
            if not ids:
                return []
            sm = await fetch_json(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                params={"db": "pubmed", "id": ",".join(ids), "retmode": "json"},
                headers={"User-Agent": _BOT_UA},
                timeout=self.timeout,
                retries=1,
            )
            res_map = (sm or {}).get("result") or {}
            rows = []
            for pid in ids:
                it = res_map.get(str(pid))
                if not isinstance(it, dict) or not it.get("title"):
                    continue
                authors = ", ".join(a.get("name", "") for a in (it.get("authors") or [])[:4] if isinstance(a, dict))
                rows.append(
                    {
                        "url": f"https://pubmed.ncbi.nlm.nih.gov/{pid}/",
                        "title": strip_html(it.get("title") or "").strip(),
                        "snippet": f"{it.get('fulljournalname') or it.get('source') or 'PubMed'} ({it.get('pubdate') or ''}) · {authors}",
                        "published": it.get("pubdate"),
                        "author": authors or None,
                        "journal": it.get("fulljournalname") or it.get("source"),
                    }
                )
            if rows:
                cache_set(ck, rows, 3600 * 6)

        hits: list[SearchHit] = []
        n = max(len(rows), 1)
        for i, r in enumerate(rows[:limit]):
            hits.append(
                SearchHit(
                    url=r["url"],
                    title=r["title"][:220],
                    snippet=r["snippet"][:400],
                    source="pubmed",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    published_date=to_iso_date(r.get("published")),
                    category="medical",
                    lang="en",
                    author=r.get("author"),
                    extra={"journal": r.get("journal")},
                )
            )
        if hits:
            log.info("pubmed: %d hits for %r", len(hits), q)
        return hits


class V2exProvider(SearchProvider):
    """Chinese tech/developer community discussions via SoV2EX open search API."""

    name = "v2ex"
    vertical = "social"

    def __init__(self, timeout: float = 6.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        if pq.lang and pq.lang != "zh" and not re.search(r"[\u4e00-\u9fff]", pq.search_query):
            return []
        q = web_query(pq.search_query, max_words=5)
        if not q:
            return []
        ck = "v2ex:v1:" + hashlib.md5(f"{q}:{limit}".encode("utf-8")).hexdigest()
        data = await fetch_json(
            "https://www.sov2ex.com/api/search",
            params={"q": q, "size": min(limit, 8)},
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=0,
            cache_key=ck,
            cache_ttl=1800,
        )
        rows = (data or {}).get("hits") or []
        hits: list[SearchHit] = []
        n = max(len(rows), 1)
        for i, row in enumerate(rows[:limit]):
            src = row.get("_source") or {}
            tid = src.get("id") or row.get("_id")
            title = (src.get("title") or "").strip()
            if not tid or not title:
                continue
            content = strip_html(src.get("content") or "")[:360]
            hits.append(
                SearchHit(
                    url=f"https://www.v2ex.com/t/{tid}",
                    title=f"{title} - V2EX",
                    snippet=content or f"V2EX 讨论 ({src.get('replies', 0)} 回复)",
                    source="v2ex",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    published_date=to_iso_date(src.get("created")),
                    category="qa",
                    lang="zh",
                    author=src.get("member"),
                    extra={"comments": src.get("replies")},
                )
            )
        if hits:
            log.info("v2ex: %d hits for %r", len(hits), q)
        return hits


class WikimediaImagesProvider(SearchProvider):
    """Global open-licensed image search via Wikimedia Commons official MediaWiki API."""

    name = "wikimedia_images"
    vertical = "images"

    def __init__(self, timeout: float = 6.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = web_query(pq.search_query, max_words=6)
        if not q:
            return []
        ck = "wmimg:v1:" + hashlib.md5(f"{q}:{limit}".encode("utf-8")).hexdigest()
        data = await fetch_json(
            "https://commons.wikimedia.org/w/api.php",
            params={
                "action": "query",
                "generator": "search",
                "gsrnamespace": 6,
                "gsrsearch": q,
                "gsrlimit": min(limit, 8),
                "prop": "imageinfo",
                "iiprop": "url|size|mime",
                "iiurlwidth": 640,
                "format": "json",
            },
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=1,
            cache_key=ck,
            cache_ttl=3600 * 6,
        )
        pages = ((data or {}).get("query") or {}).get("pages") or {}
        hits: list[SearchHit] = []
        items = list(pages.values())
        n = max(len(items), 1)
        for i, p in enumerate(items[:limit]):
            ii_list = p.get("imageinfo") or []
            if not ii_list:
                continue
            ii = ii_list[0]
            mime = (ii.get("mime") or "").lower()
            if not mime.startswith("image/") or "svg" in mime:
                continue
            img_u = ii.get("thumburl") or ii.get("url") or ""
            page_u = ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{quote(p.get('title', ''))}"
            title = (p.get("title") or "").replace("File:", "").rsplit(".", 1)[0]
            if not img_u.startswith("http"):
                continue
            hits.append(
                SearchHit(
                    url=page_u,
                    title=f"{title} - Wikimedia Commons"[:220],
                    snippet=f"[Wikimedia Image {ii.get('width', '')}x{ii.get('height', '')}] {title}",
                    source="wikimedia_images",
                    score=1.0 - i / (n + 1),
                    rank=i,
                    category="image",
                    media={
                        "images": [
                            {
                                "url": img_u,
                                "thumb": ii.get("thumburl") or img_u,
                                "alt": title[:140],
                                "width": ii.get("width"),
                                "height": ii.get("height"),
                                "type": "image_search",
                            }
                        ]
                    },
                    extra={"image": img_u, "thumbnail": ii.get("thumburl") or img_u},
                )
            )
        if hits:
            log.info("wikimedia_images: %d hits for %r", len(hits), q)
        return hits
