"""Disk-backed TTL cache (diskcache) used for search results, pages and API responses."""
from __future__ import annotations

import logging
import threading
from typing import Any

import diskcache

from .config import Settings, get_settings

log = logging.getLogger("wideseek.cache")

_lock = threading.Lock()
_cache: diskcache.Cache | None = None


def _get_cache() -> diskcache.Cache:
    global _cache
    if _cache is None:
        with _lock:
            if _cache is None:
                s: Settings = get_settings()
                _cache = diskcache.Cache(str(s.cache_dir / "ttl"), size_limit=4 * 1024**3, eviction_policy="least-recently-used")
    return _cache


def cache_get(key: str) -> Any | None:
    try:
        return _get_cache().get(key)
    except Exception:  # noqa: BLE001 - a broken cache must degrade to a miss
        log.warning("cache read failed for %r; treating as a miss", key, exc_info=True)
        return None


def cache_set(key: str, value: Any, ttl: int) -> None:
    try:
        _get_cache().set(key, value, expire=ttl)
    except Exception:  # noqa: BLE001 - a broken cache must not fail the request
        log.warning("cache write failed for %r (ttl=%ss)", key, ttl, exc_info=True)


def cache_delete(prefix: str) -> int:
    n = 0
    try:
        c = _get_cache()
        for k in list(c.keys()):
            if isinstance(k, str) and k.startswith(prefix):
                c.delete(k)
                n += 1
    except Exception:  # noqa: BLE001 - invalidation is best-effort
        log.warning("cache invalidation failed for prefix %r", prefix, exc_info=True)
    return n


def cache_stats() -> dict:
    try:
        c = _get_cache()
        return {"size": len(c), "bytes": c.volume()}
    except Exception:  # noqa: BLE001 - stats are diagnostic only
        log.warning("cache stats unavailable", exc_info=True)
        return {}
