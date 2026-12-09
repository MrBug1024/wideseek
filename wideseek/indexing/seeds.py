"""Load seed sources (config/seeds/*.yaml): feeds, stable URLs, HN front page."""
from __future__ import annotations

import asyncio
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from ..config import PROJECT_ROOT
from ..http import fetch_json
from ..utils import log

logger = log("wideseek.seeds")


def load_seed_files(seeds_dir: Path | None = None) -> list[dict]:
    d = seeds_dir or (PROJECT_ROOT / "config" / "seeds")
    out = []
    for f in sorted(Path(d).glob("*.yaml")):
        try:
            data = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
            data["_file"] = str(f)
            out.append(data)
        except Exception as e:  # noqa: BLE001
            logger.warning("bad seed file %s: %s", f, e)
    return out


async def hackernews_top(n: int = 20) -> list[str]:
    data = await fetch_json("https://hn.algolia.com/api/v1/search", params={"tags": "front_page", "hitsPerPage": n}, timeout=10, cache_key=f"hn:front:{n}", cache_ttl=1800)
    return [h["url"] for h in (data or {}).get("hits", []) if h.get("url")][:n]


async def collect(seed: dict) -> list[str]:
    """Expand one seed file into a de-duplicated URL list (feeds -> entries, hn top, static urls)."""
    from .discovery import rss_urls

    urls: list[str] = []
    for feed in seed.get("feeds") or []:
        try:
            entries = await asyncio.wait_for(rss_urls(feed, limit=int(seed.get("feed_limit", 25))), timeout=20)
            urls += [u for u, _, _ in entries]
            logger.info("feed %s -> %d", feed, len(entries))
        except Exception as e:  # noqa: BLE001
            logger.warning("feed %s failed: %s", feed, e)
    if seed.get("hackernews_top"):
        try:
            urls += await hackernews_top(int(seed["hackernews_top"]))
        except Exception as e:  # noqa: BLE001
            logger.warning("hackernews top failed: %s", e)
    urls += list(seed.get("urls") or [])
    return list(dict.fromkeys(u for u in urls if u and u.startswith("http")))
