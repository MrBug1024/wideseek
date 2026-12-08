"""Third-party API Key authentication, rate limiting (RPM/QPS), secret encryption, and usage metering.

Supports standard developer auth conventions out-of-the-box:
- ``Authorization: Bearer wsk_...`` (OpenAI / MCP / REST convention)
- ``x-api-key: wsk_...`` (Exa SDK native header)
- ``?api_key=wsk_...`` (SSE / webhook query parameter)
- Authenticated SSO Console session cookie (for interactive Playground tools)
"""
from __future__ import annotations

import base64
import collections
import hashlib
import json
import secrets
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request

from .config import get_settings
from .utils import now_ts

ALL_SCOPES = ["search", "contents", "drilldown", "answer", "agent", "mcp", "index"]


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _get_fernet() -> Fernet:
    s = get_settings()
    s.ensure_dirs()
    secret = s.session_secret
    if not secret:
        sec_file = s.data_dir / ".key_vault_secret"
        if sec_file.exists():
            secret = sec_file.read_text("utf-8").strip()
        if not secret:
            secret = secrets.token_urlsafe(36)
            try:
                sec_file.write_text(secret, "utf-8")
            except Exception:
                pass
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def _encrypt_raw_key(raw: str) -> str:
    return _get_fernet().encrypt(raw.encode("utf-8")).decode("ascii")


def _decrypt_raw_key(token: str | None) -> str | None:
    if not token:
        return None
    try:
        return _get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, Exception):
        return None


def _public_rec(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if k not in ("key_hash", "encrypted_key")}
    rpm = int(out.get("rate_limit_rpm") or 60)
    out.setdefault("qps_limit", max(1, round(rpm / 6)))
    out["can_reveal"] = bool(rec.get("encrypted_key"))
    return out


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
        qps_limit: int | None = None,
        quota_total: int | None = None,
        scopes: list[str] | None = None,
        user_id: str | None = None,
    ) -> dict[str, Any]:
        raw = "wsk_" + secrets.token_urlsafe(27)
        kid = uuid.uuid4().hex[:10]
        eff_rpm = max(1, int(rate_limit_rpm))
        eff_qps = max(1, int(qps_limit)) if qps_limit else max(1, round(eff_rpm / 6))
        rec = {
            "id": kid,
            "user_id": user_id,
            "name": name.strip() or f"key-{kid}",
            "prefix": f"{raw[:8]}...{raw[-4:]}",
            "key_hash": _hash_key(raw),
            "encrypted_key": _encrypt_raw_key(raw),
            "rate_limit_rpm": eff_rpm,
            "qps_limit": eff_qps,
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
        return _public_rec(rec) | {"key": raw}

    def ensure_default_key(self, user_id: str, name: str = "Default") -> dict[str, Any]:
        with self._rw_lock:
            for rec in self._keys.values():
                if rec.get("active", True) and rec.get("user_id") == user_id:
                    return _public_rec(rec)
        return self.create_key(name, rate_limit_rpm=60, qps_limit=10, user_id=user_id)

    def list_keys(
        self,
        *,
        user_id: str | None = None,
        include_unowned: bool = True,
        active_only: bool = False,
    ) -> list[dict[str, Any]]:
        with self._rw_lock:
            out: list[dict[str, Any]] = []
            for rec in self._keys.values():
                if active_only and not rec.get("active", False):
                    continue
                if user_id is not None:
                    owner = rec.get("user_id")
                    if owner != user_id and not (include_unowned and owner is None):
                        continue
                out.append(_public_rec(rec))
            out.sort(key=lambda r: int(r.get("created_at") or 0), reverse=True)
            return out

    def reveal_key(self, key_id: str, *, user_id: str | None = None) -> str | None:
        with self._rw_lock:
            rec = self._keys.get(key_id)
            if not rec or not rec.get("active", False):
                return None
            if user_id is not None and rec.get("user_id") not in (user_id, None):
                return None
            return _decrypt_raw_key(rec.get("encrypted_key"))

    def update_key(
        self,
        key_id: str,
        *,
        user_id: str | None = None,
        name: str | None = None,
        rate_limit_rpm: int | None = None,
        qps_limit: int | None = None,
        quota_total: int | None = -1,
        scopes: list[str] | None = None,
    ) -> dict[str, Any] | None:
        with self._rw_lock:
            rec = self._keys.get(key_id)
            if not rec or not rec.get("active", False):
                return None
            if user_id is not None and rec.get("user_id") not in (user_id, None):
                return None
            if name is not None and name.strip():
                rec["name"] = name.strip()[:64]
            if qps_limit is not None:
                eff_qps = max(1, int(qps_limit))
                rec["qps_limit"] = eff_qps
                if rate_limit_rpm is None:
                    rec["rate_limit_rpm"] = eff_qps * 6
            if rate_limit_rpm is not None:
                eff_rpm = max(1, int(rate_limit_rpm))
                rec["rate_limit_rpm"] = eff_rpm
                if qps_limit is None:
                    rec["qps_limit"] = max(1, round(eff_rpm / 6))
            if quota_total != -1:
                rec["quota_total"] = int(quota_total) if quota_total else None
            if scopes is not None and len(scopes) > 0:
                rec["scopes"] = [s for s in scopes if s in ALL_SCOPES] or list(ALL_SCOPES)
            self._save_unlocked()
            return _public_rec(rec)

    def rotate_key(self, key_id: str, *, user_id: str | None = None) -> dict[str, Any] | None:
        with self._rw_lock:
            rec = self._keys.get(key_id)
            if not rec or not rec.get("active", False):
                return None
            if user_id is not None and rec.get("user_id") not in (user_id, None):
                return None
            old_hash = rec.get("key_hash")
            if old_hash:
                self._by_hash.pop(old_hash, None)
            raw = "wsk_" + secrets.token_urlsafe(27)
            rec["prefix"] = f"{raw[:8]}...{raw[-4:]}"
            rec["key_hash"] = _hash_key(raw)
            rec["encrypted_key"] = _encrypt_raw_key(raw)
            self._by_hash[rec["key_hash"]] = key_id
            self._save_unlocked()
            return _public_rec(rec) | {"key": raw}

    def revoke_key(self, id_or_prefix: str, *, user_id: str | None = None) -> bool:
        target = id_or_prefix.strip()
        with self._rw_lock:
            for kid, rec in self._keys.items():
                if kid == target or rec.get("prefix", "").startswith(target) or rec.get("name") == target:
                    if user_id is not None and rec.get("user_id") not in (user_id, None):
                        continue
                    rec["active"] = False
                    self._save_unlocked()
                    return True
        return False

    def delete_key(self, key_id: str, *, user_id: str | None = None) -> bool:
        with self._rw_lock:
            rec = self._keys.get(key_id)
            if not rec:
                return False
            if user_id is not None and rec.get("user_id") not in (user_id, None):
                return False
            kh = rec.get("key_hash")
            if kh:
                self._by_hash.pop(kh, None)
            self._keys.pop(key_id, None)
            self._save_unlocked()
            return True

    def verify(
        self,
        raw_key: str | None,
        *,
        scope: str | None = None,
        request: Request | None = None,
    ) -> dict[str, Any] | None:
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
            env_rec = {"id": "env", "name": "env-static-key", "scopes": ALL_SCOPES}
            if request is not None:
                request.state.api_key_rec = env_rec
            return env_rec

        # 2. Managed keys
        kh = _hash_key(raw_key)
        with self._rw_lock:
            kid = self._by_hash.get(kh)
            rec = self._keys.get(kid) if kid else None
            if rec and request is not None:
                request.state.attempted_key = _public_rec(rec)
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
            pub = _public_rec(rec)
            if request is not None:
                request.state.api_key_rec = pub
            return pub


def extract_request_key(request: Request) -> str | None:
    auth = request.headers.get("authorization") or ""
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok and not tok.startswith("wss_"):
            return tok
    xkey = request.headers.get("x-api-key") or request.headers.get("wideseek-api-key")
    if xkey and xkey.strip():
        return xkey.strip()
    qkey = request.query_params.get("api_key")
    if qkey and qkey.strip():
        return qkey.strip()
    return None


def require_scope(scope: str):
    """FastAPI dependency enforcing API key validation, scopes, RPM limits, or active SSO Playground session."""

    async def _dep(request: Request) -> dict[str, Any] | None:
        raw = extract_request_key(request)
        if raw:
            return ApiKeyManager.get().verify(raw, scope=scope, request=request)

        # Allow authenticated SSO Console users calling Playground endpoints directly
        from .sso import get_current_user_optional

        user = get_current_user_optional(request)
        if user is not None:
            request.state.session_user = user
            return None

        return ApiKeyManager.get().verify(None, scope=scope, request=request)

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
    # Transport peer only: never trust X-Forwarded-For here (a proxy peer is 127.0.0.1 too).
    if client_host not in ("127.0.0.1", "::1", "localhost", "testclient"):
        raise HTTPException(status_code=403, detail="Set WIDESEEK_ADMIN_KEY to manage keys from non-local hosts")
