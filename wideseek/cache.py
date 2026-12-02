"""Disk-backed TTL cache (diskcache) used for search results, pages and API responses."""
from __future__ import annotations

import threading
from typing import Any

import diskcache

from .config import Settings, get_settings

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
    except Exception:
        return None


def cache_set(key: str, value: Any, ttl: int) -> None:
    try:
        _get_cache().set(key, value, expire=ttl)
    except Exception:
        pass


def cache_delete(prefix: str) -> int:
    n = 0
    try:
        c = _get_cache()
        for k in list(c.keys()):
            if isinstance(k, str) and k.startswith(prefix):
                c.delete(k)
                n += 1
    except Exception:
        pass
    return n


def cache_stats() -> dict:
    try:
        c = _get_cache()
        return {"size": len(c), "bytes": c.volume()}
    except Exception:
        return {}
