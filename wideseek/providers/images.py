"""360 Image Search provider (image.so.com JSON API, zero API cost).

Triggered when a query asks for photos, portraits, avatars, screenshots, or category == 'image'.
Returns SearchHits pointing to the source webpage with high-resolution image URLs populated in ``media.images``.
"""
from __future__ import annotations

import hashlib
import logging

from ..http import fetch_json
from ..keywords import tokenize_for_match, web_query
from ..models import ParsedQuery, SearchHit, guess_category
from ..utils import strip_html
from .base import SearchProvider

log = logging.getLogger("wideseek.providers.images")

_CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)


def _clean_image_query(q: str) -> str:
    from ..retrieval.names import extract_zh_company_info

    for company in extract_zh_company_info(q):
        q = q.replace(company["full"], company["brand"])
    return web_query(q, max_words=6)


class So360ImageProvider(SearchProvider):
    name = "so360_images"
    vertical = "images"

    def __init__(self, timeout: float = 8.0):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = _clean_image_query(pq.search_query)
        if not q:
            return []
        ck = "so360img:v1:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        data = await fetch_json(
            "https://image.so.com/j",
            params={"q": q, "sn": 0, "pn": max(limit * 2, 16)},
            headers={"User-Agent": _CHROME_UA, "Referer": "https://image.so.com/"},
            timeout=self.timeout,
            retries=1,
            cache_key=ck,
            cache_ttl=3600,
        )
        raw_items = (data or {}).get("list") if isinstance(data, dict) else None
        if not raw_items:
            return []

        terms = tokenize_for_match(q)
        scored: list[tuple[float, int, dict]] = []
        for idx, it in enumerate(raw_items):
            if not isinstance(it, dict):
                continue
            img_url = (it.get("img") or it.get("thumb") or "").strip()
            page_url = (it.get("link") or img_url).strip()
            title = strip_html(str(it.get("title") or "")).strip()
            if not img_url.startswith("http") or not page_url.startswith("http"):
                continue
            # Filter out completely off-topic images when searching for a specific person/entity
            t_low = f"{title} {page_url}".lower()
            cov = sum(1 for t in terms if t in t_low) / max(len(terms), 1) if terms else 0.5
            # Require at least one meaningful term match when query has >=2 terms
            if len(terms) >= 2 and cov == 0.0:
                continue
            pos_score = 1.0 - idx / (len(raw_items) + 1)
            scored.append((0.7 * cov + 0.3 * pos_score, idx, it))

        scored.sort(key=lambda x: (-x[0], x[1]))
        hits: list[SearchHit] = []
        seen_pages: set[str] = set()
        for _rank, (sc, _, it) in enumerate(scored):
            img_url = (it.get("img") or it.get("thumb") or "").strip()
            thumb_url = (it.get("thumb") or img_url).strip()
            page_url = (it.get("link") or img_url).strip()
            title = strip_html(str(it.get("title") or "")).strip()
            if page_url in seen_pages:
                # Attach extra image to existing hit from the same source page
                for prev in hits:
                    if prev.url == page_url and prev.media:
                        imgs = prev.media.setdefault("images", [])
                        if len(imgs) < 6 and not any(im.get("url") == img_url for im in imgs):
                            imgs.append({"url": img_url, "thumb": thumb_url, "alt": title, "type": "image_search"})
                continue
            seen_pages.add(page_url)
            w, h = it.get("width"), it.get("height")
            dim_note = f" ({w}x{h})" if w and h else ""
            hits.append(
                SearchHit(
                    url=page_url,
                    title=title[:220],
                    snippet=f"[图片检索结果{dim_note}] {title}",
                    source="so360_images",
                    score=min(1.0, sc),
                    rank=len(hits),
                    category="image" if guess_category(page_url, title) == "general" else guess_category(page_url, title),
                    media={
                        "images": [
                            {
                                "url": img_url,
                                "thumb": thumb_url,
                                "alt": title[:140],
                                "width": w,
                                "height": h,
                                "type": "image_search",
                            }
                        ]
                    },
                    extra={"image": img_url, "thumbnail": thumb_url},
                )
            )
            if len(hits) >= limit:
                break
        if hits:
            log.info("so360_images: %d hits for %r", len(hits), q)
        return hits
