"""Third-party API Key authentication, rate limiting (RPM), and usage metering.

Supports standard developer auth conventions out-of-the-box:
- ``Authorization: Bearer wsk_...`` (OpenAI / MCP / REST convention)
- ``x-api-key: wsk_...`` (Exa SDK native header)
- ``?api_key=wsk_...`` (SSE / webhook query parameter)
"""
from __future__ import annotations

import collections
import hashlib
import json
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request

from .config import get_settings
from .utils import now_ts

ALL_SCOPES = ["search", "contents", "drilldown", "answer", "agent", "mcp", "index"]


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ApiKeyManager:
    _inst: ApiKeyManager | None = None
    _lock = threading.Lock()

    def __init__(self, store_path: Path | None = None):
        s = get_settings()
        self.path = Path(store_path or (s.data_dir / "api_keys.json"))
        self._rw_lock = threading.Lock()
        self._keys: dict[str, dict[str, Any]] = {}  # id -> record
        self._by_hash: dict[str, str] = {}          # sha256 -> id
        self._windows: dict[str, collections.deque] = collections.defaultdict(collections.deque)
        self._load()

    @classmethod
    def get(cls) -> ApiKeyManager:
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = ApiKeyManager()
        return cls._inst

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            items = json.loads(self.path.read_text("utf-8"))
            if isinstance(items, list):
                for rec in items:
                    if isinstance(rec, dict) and rec.get("id") and rec.get("key_hash"):
                        kid = rec["id"]
                        self._keys[kid] = rec
                        self._by_hash[rec["key_hash"]] = kid
        except Exception:
            pass

    def _save_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(list(self._keys.values()), ensure_ascii=False, indent=2), "utf-8")
        tmp.replace(self.path)

    def create_key(
        self,
        name: str,
        *,
        rate_limit_rpm: int = 60,
        quota_total: int | None = None,
        scopes: list[str] | None = None,
    ) -> dict[str, Any]:
        raw = "wsk_" + secrets.token_urlsafe(27)
        kid = uuid.uuid4().hex[:10]
        rec = {
            "id": kid,
            "name": name.strip() or f"key-{kid}",
            "prefix": f"{raw[:8]}...{raw[-4:]}",
            "key_hash": _hash_key(raw),
            "rate_limit_rpm": max(1, int(rate_limit_rpm)),
            "quota_total": int(quota_total) if quota_total else None,
            "scopes": list(scopes) if scopes else list(ALL_SCOPES),
            "usage_count": 0,
            "created_at": now_ts(),
            "last_used_at": None,
            "active": True,
        }
        with self._rw_lock:
            self._keys[kid] = rec
            self._by_hash[rec["key_hash"]] = kid
            self._save_unlocked()
        return {k: v for k, v in rec.items() if k != "key_hash"} | {"key": raw}

    def list_keys(self) -> list[dict[str, Any]]:
        with self._rw_lock:
            return [{k: v for k, v in rec.items() if k != "key_hash"} for rec in self._keys.values()]

    def revoke_key(self, id_or_prefix: str) -> bool:
        target = id_or_prefix.strip()
        with self._rw_lock:
            for kid, rec in self._keys.items():
                if kid == target or rec.get("prefix", "").startswith(target) or rec.get("name") == target:
                    rec["active"] = False
                    self._save_unlocked()
                    return True
        return False

    def verify(self, raw_key: str | None, *, scope: str | None = None) -> dict[str, Any] | None:
        s = get_settings()
        if not raw_key:
            if s.auth_required:
                raise HTTPException(
                    status_code=401,
                    detail="API key required. Pass 'Authorization: Bearer wsk_...' or 'x-api-key: wsk_...'.",
                )
            return None

        raw_key = raw_key.strip()
        # 1. Static environment keys
        if raw_key in (s.client_api_keys or []):
            return {"id": "env", "name": "env-static-key", "scopes": ALL_SCOPES}

        # 2. Managed keys
        kh = _hash_key(raw_key)
        with self._rw_lock:
            kid = self._by_hash.get(kh)
            rec = self._keys.get(kid) if kid else None
            if not rec or not rec.get("active", False):
                raise HTTPException(status_code=401, detail="Invalid or revoked API key")
            if scope and scope not in (rec.get("scopes") or ALL_SCOPES):
                raise HTTPException(status_code=403, detail=f"API key lacks required scope '{scope}'")
            quota = rec.get("quota_total")
            if quota is not None and rec.get("usage_count", 0) >= quota:
                raise HTTPException(status_code=429, detail="API key total quota exceeded")

            # Sliding 60s RPM window
            rpm = int(rec.get("rate_limit_rpm") or 60)
            now_m = time.monotonic()
            win = self._windows[kid]
            while win and (now_m - win[0]) > 60.0:
                win.popleft()
            if len(win) >= rpm:
                raise HTTPException(status_code=429, detail=f"Rate limit exceeded ({rpm} requests/min)")
            win.append(now_m)

            rec["usage_count"] = int(rec.get("usage_count") or 0) + 1
            rec["last_used_at"] = now_ts()
            self._save_unlocked()
            return {k: v for k, v in rec.items() if k != "key_hash"}


def extract_request_key(request: Request) -> str | None:
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    xkey = request.headers.get("x-api-key") or request.headers.get("wideseek-api-key")
    if xkey and xkey.strip():
        return xkey.strip()
    qkey = request.query_params.get("api_key")
    if qkey and qkey.strip():
        return qkey.strip()
    return None


def require_scope(scope: str):
    """FastAPI dependency enforcing third-party API key validation, scopes, and RPM limits."""

    async def _dep(request: Request) -> dict[str, Any] | None:
        raw = extract_request_key(request)
        return ApiKeyManager.get().verify(raw, scope=scope)

    return _dep


def verify_admin(request: Request) -> None:
    """Protect key-management endpoints (/admin/keys): requires WIDESEEK_ADMIN_KEY if set, else loopback only."""
    s = get_settings()
    raw = request.headers.get("x-admin-key") or extract_request_key(request)
    if s.admin_key:
        if raw != s.admin_key:
            raise HTTPException(status_code=403, detail="Valid admin key required (x-admin-key or Bearer)")
        return
    client_host = (request.client.host if request.client else "") or ""
    if client_host not in ("127.0.0.1", "::1", "localhost", "testclient", ""):
        raise HTTPException(status_code=403, detail="Set WIDESEEK_ADMIN_KEY to manage keys from non-local hosts")
