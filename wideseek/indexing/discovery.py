"""Free URL discovery: Common Crawl index (per-domain URL lists), sitemaps, RSS/Atom feeds, page links."""
from __future__ import annotations

import asyncio
import logging
import re
import xml.etree.ElementTree as ET
from urllib.parse import urljoin, urlsplit

from ..http import fetch_text, get_client
from ..keywords import extract_keywords
from ..net_guard import BlockedURLError, ensure_public_url, safe_get
from ..utils import normalize_url, url_domain

log = logging.getLogger("wideseek.discovery")

CC_INDEX = "https://index.commoncrawl.org"
_cc_collections: list[str] | None = None


async def cc_collections() -> list[str]:
    global _cc_collections
    if _cc_collections is None:
        from ..http import fetch_json

        data = await fetch_json(f"{CC_INDEX}/collinfo.json", timeout=15.0, cache_key="cc:collinfo", cache_ttl=86400)
        _cc_collections = [d["id"] for d in (data or []) if isinstance(d, dict) and "id" in d]
    return _cc_collections


async def commoncrawl_urls(domain: str, limit: int = 500, latest: int = 2) -> list[str]:
    """URLs of a domain from the latest Common Crawl indexes (newest first)."""
    domain = url_domain(domain) or domain
    out: list[tuple[str, str]] = []
    seen = set()
    for cid in (await cc_collections())[:latest]:
        url = f"{CC_INDEX}/{cid}-index?url={domain}/*&output=json&filter=status:200&collapse=urlkey"
        try:
            txt = await fetch_text(url, timeout=25.0, max_bytes=8_000_000)
        except Exception as e:  # noqa: BLE001
            log.info("commoncrawl query failed: %s", e)
            continue
        if not txt:
            continue
        for line in txt.splitlines():
            try:
                import json

                d = json.loads(line)
            except Exception:
                log.debug("skipping malformed JSONL line", exc_info=True)
            u = d.get("url")
            if not u or not u.startswith("http") or u in seen:
                continue
            if re.search(r"\.(jpg|jpeg|png|gif|svg|css|js|ico|woff2?|ttf|mp4|webm|zip|gz)(\?|$)", u, re.IGNORECASE):
                continue
            seen.add(u)
            out.append((d.get("timestamp") or "", u))
        if len(out) >= limit * 3:
            break
    out.sort(reverse=True)
    return [u for _, u in out[:limit]]


async def sitemap_urls(url: str, limit: int = 1000) -> list[str]:
    """Collect URLs from sitemap.xml / sitemap index / robots.txt Sitemap: directives."""
    parts = urlsplit(url if "://" in url else f"https://{url}")
    origin = f"{parts.scheme}://{parts.netloc}"
    await ensure_public_url(origin + "/")
    candidates = [urljoin(origin, "/sitemap.xml"), urljoin(origin, "/sitemap_index.xml"), urljoin(origin, "/sitemap-index.xml")]
    robots = await fetch_text(urljoin(origin, "/robots.txt"), timeout=8.0)
    if robots:
        candidates += [m.group(1).strip() for m in re.finditer(r"(?im)^sitemap:\s*(\S+)", robots)]
    urls: list[str] = []
    queue = [c for c in dict.fromkeys(candidates)]
    visited = set()
    while queue and len(urls) < limit:
        u = queue.pop(0)
        if u in visited:
            continue
        visited.add(u)
        try:
            await ensure_public_url(u)
        except BlockedURLError as e:
            log.info("sitemap: skipping blocked URL %s: %s", u, e)
            continue
        txt = await fetch_text(u, timeout=10.0, max_bytes=10_000_000)
        if not txt:
            continue
        try:
            root = ET.fromstring(txt)
        except ET.ParseError:
            log.debug("cannot parse sitemap/sitemapindex XML", exc_info=True)
        locs = [el.text.strip() for el in root.iter() if el.tag.endswith("loc") and el.text]
        if any(el.tag.endswith("sitemapindex") for el in root.iter()):
            queue += [l for l in locs if len(visited) + len(queue) < 50]
        else:
            urls += [l for l in locs if l.startswith("http")]
    # prefer html pages
    urls = [u for u in dict.fromkeys(urls) if not re.search(r"\.(jpg|jpeg|png|gif|svg|css|js|pdf|zip|mp4|xml)(\?|$)", u, re.IGNORECASE)]
    return urls[:limit]


async def rss_urls(feed_url: str, limit: int = 100) -> list[tuple[str, str, str]]:
    """(url, title, published) entries of an RSS/Atom feed."""
    import feedparser

    # Fetch the feed ourselves instead of letting feedparser do it: feedparser follows redirects
    # without validation, which would reopen the SSRF path through /v1/index.
    client = await get_client()
    resp = await safe_get(client, feed_url, timeout=15.0)
    d = await asyncio.to_thread(feedparser.parse, resp.content)
    out = []
    for e in d.entries[:limit]:
        link = e.get("link")
        if not link:
            continue
        out.append((link, e.get("title", ""), e.get("published") or e.get("updated") or ""))
    return out


async def links_from_page(url: str, same_site_only: bool = True, limit: int = 200) -> list[str]:
    await ensure_public_url(url)
    html = await fetch_text(url, timeout=10.0)
    if not html:
        return []
    base_dom = url_domain(url)
    out = []
    for m in re.finditer(r'<a[^>]+href=["\']([^"\'#]+)["\']', html, re.IGNORECASE):
        href = urljoin(url, m.group(1).strip())
        if not href.startswith("http"):
            continue
        if same_site_only and url_domain(href) != base_dom:
            continue
        if re.search(r"\.(jpg|jpeg|png|gif|svg|css|js|pdf|zip|mp4)(\?|$)", href, re.IGNORECASE):
            continue
        out.append(normalize_url(href))
    return list(dict.fromkeys(out))[:limit]


async def discover_commoncrawl_urls_for_query(query: str, limit: int = 20) -> list[str]:
    """Wildcard URL search in Common Crawl (cheap 'deep web' discovery for site-agnostic queries)."""
    kws = extract_keywords(query, 3)
    if not kws:
        return []
    urls: list[str] = []
    for cid in (await cc_collections())[:1]:
        for kw in kws[:2]:
            u = f"{CC_INDEX}/{cid}-index?url=*.com/*{kw}*&output=json&filter=status:200&limit={limit}"
            try:
                txt = await fetch_text(u, timeout=25.0, max_bytes=2_000_000)
            except Exception:
                log.debug("commoncrawl index fetch failed", exc_info=True)
            for line in (txt or "").splitlines()[:limit]:
                try:
                    import json

                    urls.append(json.loads(line)["url"])
                except Exception:
                    log.debug("skipping malformed commoncrawl JSONL line", exc_info=True)
    return list(dict.fromkeys(urls))[:limit]
