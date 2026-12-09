"""Third-party API Key authentication, rate limiting (RPM/QPS), secret encryption, and usage metering.

Supports standard developer auth conventions out-of-the-box:
- ``Authorization: Bearer wsk_...`` (OpenAI / MCP / REST convention)
- ``x-api-key: wsk_...`` (Exa SDK native header)
- ``?api_key=wsk_...`` (SSE / webhook query parameter)
- Authenticated SSO Console session cookie (for interactive Playground tools)

Key metadata and metering live in SQLite (``api_keys.db``) behind WAL, so concurrent
requests and ``uvicorn --workers N`` processes share one atomic counter instead of
rewriting a JSON file per request.  Usage is settled after a successful response; failed
requests do not consume the total quota.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import secrets
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from cryptography.fernet import Fernet, InvalidToken
from fastapi import HTTPException, Request

from .config import get_settings
from .utils import now_ts

log = logging.getLogger("wideseek.auth")

ALL_SCOPES = ["search", "contents", "drilldown", "answer", "agent", "mcp", "index"]
_RPM_WINDOW_SECONDS = 60.0


def _hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _get_fernet() -> Fernet:
    s = get_settings()
    s.ensure_dirs()
    secret = s.session_secret
    if not secret:
        sec_file = s.data_dir / ".key_vault_secret"
        if sec_file.exists():
            try:
                secret = sec_file.read_text("utf-8").strip()
            except OSError:
                log.error("cannot read key vault secret %s", sec_file, exc_info=True)
        if not secret:
            secret = secrets.token_urlsafe(36)
            try:
                sec_file.write_text(secret, "utf-8")
            except OSError:
                # Config error, not a degradable path: keys encrypted with this
                # process-local secret become undecryptable after a restart.
                log.error(
                    "cannot persist key vault secret to %s; encrypted API keys will be "
                    "unreadable after restart (fix data_dir permissions or set "
                    "WIDESEEK_SESSION_SECRET)",
                    sec_file,
                    exc_info=True,
                )
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def _encrypt_raw_key(raw: str) -> str:
    return _get_fernet().encrypt(raw.encode("utf-8")).decode("ascii")


def _decrypt_raw_key(token: str | None) -> str | None:
    if not token:
        return None
    try:
        return _get_fernet().decrypt(token.encode("ascii")).decode("utf-8")
    except (InvalidToken, Exception):  # noqa: BLE001 - corrupted or rotated secret
        log.warning("cannot decrypt a stored API key (secret rotated or data corrupt)", exc_info=True)
        return None


def _public_rec(rec: dict[str, Any]) -> dict[str, Any]:
    out = {k: v for k, v in rec.items() if k not in ("key_hash", "encrypted_key")}
    rpm = int(out.get("rate_limit_rpm") or 60)
    out.setdefault("qps_limit", max(1, round(rpm / 6)))
    out["can_reveal"] = bool(rec.get("encrypted_key"))
    return out


def _row_to_rec(row: sqlite3.Row) -> dict[str, Any]:
    rec = {k: row[k] for k in row.keys()}  # noqa: SIM118 - sqlite3.Row has no .items()
    raw_scopes = rec.get("scopes")
    try:
        scopes = json.loads(raw_scopes) if raw_scopes else []
    except (TypeError, ValueError):  # noqa: BLE001 - corrupt column falls back to all scopes
        log.debug("invalid scopes JSON for key %s", rec.get("id"), exc_info=True)
        scopes = []
    rec["scopes"] = [s for s in scopes if s in ALL_SCOPES] or list(ALL_SCOPES)
    rec["active"] = bool(rec.get("active"))
    rec["usage_count"] = int(rec.get("usage_count") or 0)
    rec["rate_limit_rpm"] = int(rec.get("rate_limit_rpm") or 60)
    rec["qps_limit"] = int(rec.get("qps_limit") or 10)
    quota = rec.get("quota_total")
    rec["quota_total"] = int(quota) if quota is not None else None
    return rec


class ApiKeyManager:
    """SQLite-backed key store with atomic, cross-process rate limiting and metering."""

    _inst: ApiKeyManager | None = None
    _lock = threading.Lock()

    def __init__(self, store_path: Path | None = None):
        s = get_settings()
        raw_path = Path(store_path) if store_path else (s.data_dir / "api_keys.json")
        self.legacy_path: Path | None = raw_path if raw_path.suffix != ".db" else None
        self.path = raw_path if raw_path.suffix == ".db" else raw_path.with_suffix(".db")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()
        self._migrate_legacy()

    @classmethod
    def get(cls) -> ApiKeyManager:
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = ApiKeyManager()
        return cls._inst

    # ------------------------------------------------------------------ storage
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, timeout=10.0, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout = 10000")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    id TEXT PRIMARY KEY,
                    user_id TEXT,
                    name TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    key_hash TEXT NOT NULL UNIQUE,
                    encrypted_key TEXT,
                    rate_limit_rpm INTEGER NOT NULL DEFAULT 60,
                    qps_limit INTEGER NOT NULL DEFAULT 10,
                    quota_total INTEGER,
                    scopes TEXT NOT NULL DEFAULT '[]',
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    created_at INTEGER NOT NULL,
                    last_used_at INTEGER,
                    active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_key_hits (
                    key_id TEXT NOT NULL,
                    ts REAL NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_api_key_hits ON api_key_hits(key_id, ts)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_api_keys_hash ON api_keys(key_hash)")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS env_key_usage (
                    key_id TEXT PRIMARY KEY,
                    usage_count INTEGER NOT NULL DEFAULT 0,
                    last_used_at INTEGER
                )
                """
            )
        finally:
            conn.close()

    def _migrate_legacy(self) -> None:
        """Import a pre-0.4 ``api_keys.json`` once, then move it aside."""
        legacy = self.legacy_path
        if legacy is None or not legacy.exists():
            return
        conn = self._connect()
        try:
            existing = conn.execute("SELECT COUNT(*) AS n FROM api_keys").fetchone()["n"]
            if existing:
                return
            try:
                items = json.loads(legacy.read_text("utf-8"))
            except (OSError, ValueError):  # noqa: BLE001 - keep the file for a manual retry
                log.warning("cannot import legacy key store %s", legacy, exc_info=True)
                return
            if not isinstance(items, list):
                return
            for rec in items:
                if not isinstance(rec, dict) or not rec.get("id") or not rec.get("key_hash"):
                    continue
                self._insert_rec(conn, rec)
            legacy.rename(legacy.with_name(legacy.name + ".migrated"))
        finally:
            conn.close()

    def _insert_rec(self, conn: sqlite3.Connection, rec: dict[str, Any]) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO api_keys (
                id, user_id, name, prefix, key_hash, encrypted_key, rate_limit_rpm,
                qps_limit, quota_total, scopes, usage_count, created_at, last_used_at, active
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                rec["id"],
                rec.get("user_id"),
                rec.get("name") or f"key-{rec['id']}",
                rec.get("prefix") or "",
                rec["key_hash"],
                rec.get("encrypted_key"),
                max(1, int(rec.get("rate_limit_rpm") or 60)),
                max(1, int(rec.get("qps_limit") or 10)),
                int(rec["quota_total"]) if rec.get("quota_total") else None,
                json.dumps(rec.get("scopes") or ALL_SCOPES),
                int(rec.get("usage_count") or 0),
                int(rec.get("created_at") or now_ts()),
                rec.get("last_used_at"),
                1 if rec.get("active", True) else 0,
            ),
        )

    def _fetch(self, key_id: str) -> dict[str, Any] | None:
        conn = self._connect()
        try:
            row = conn.execute("SELECT * FROM api_keys WHERE id = ?", (key_id,)).fetchone()
            return _row_to_rec(row) if row else None
        finally:
            conn.close()

    # ------------------------------------------------------------------ CRUD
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
            "scopes": [s for s in (scopes or ALL_SCOPES) if s in ALL_SCOPES] or list(ALL_SCOPES),
            "usage_count": 0,
            "created_at": now_ts(),
            "last_used_at": None,
            "active": True,
        }
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            self._insert_rec(conn, rec)
            conn.execute("COMMIT")
        finally:
            conn.close()
        return _public_rec(rec) | {"key": raw}

    def ensure_default_key(self, user_id: str, name: str = "Default") -> dict[str, Any]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT * FROM api_keys WHERE active = 1 AND user_id = ? ORDER BY created_at ASC LIMIT 1",
                (user_id,),
            ).fetchone()
        finally:
            conn.close()
        if row:
            return _public_rec(_row_to_rec(row))
        return self.create_key(name, rate_limit_rpm=60, qps_limit=10, user_id=user_id)

    def list_keys(
        self,
        *,
        user_id: str | None = None,
        include_unowned: bool = True,
        active_only: bool = False,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if active_only:
            clauses.append("active = 1")
        if user_id is not None:
            if include_unowned:
                clauses.append("(user_id = ? OR user_id IS NULL)")
            else:
                clauses.append("user_id = ?")
            params.append(user_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        conn = self._connect()
        try:
            rows = conn.execute(
                f"SELECT * FROM api_keys {where} ORDER BY created_at DESC, id DESC", params
            ).fetchall()
            return [_public_rec(_row_to_rec(r)) for r in rows]
        finally:
            conn.close()

    def reveal_key(self, key_id: str, *, user_id: str | None = None) -> str | None:
        rec = self._fetch(key_id)
        if not rec or not rec.get("active"):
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
        rec = self._fetch(key_id)
        if not rec or not rec.get("active"):
            return None
        if user_id is not None and rec.get("user_id") not in (user_id, None):
            return None
        if name is not None and name.strip():
            rec["name"] = name.strip()[:64]
        if qps_limit is not None:
            rec["qps_limit"] = max(1, int(qps_limit))
            if rate_limit_rpm is None:
                rec["rate_limit_rpm"] = rec["qps_limit"] * 6
        if rate_limit_rpm is not None:
            rec["rate_limit_rpm"] = max(1, int(rate_limit_rpm))
            if qps_limit is None:
                rec["qps_limit"] = max(1, round(rec["rate_limit_rpm"] / 6))
        if quota_total != -1:
            rec["quota_total"] = int(quota_total) if quota_total else None
        if scopes is not None and len(scopes) > 0:
            rec["scopes"] = [s for s in scopes if s in ALL_SCOPES] or list(ALL_SCOPES)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                """
                UPDATE api_keys SET name = ?, rate_limit_rpm = ?, qps_limit = ?,
                    quota_total = ?, scopes = ? WHERE id = ?
                """,
                (
                    rec["name"],
                    rec["rate_limit_rpm"],
                    rec["qps_limit"],
                    rec["quota_total"],
                    json.dumps(rec["scopes"]),
                    key_id,
                ),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()
        return _public_rec(rec)

    def rotate_key(self, key_id: str, *, user_id: str | None = None) -> dict[str, Any] | None:
        rec = self._fetch(key_id)
        if not rec or not rec.get("active"):
            return None
        if user_id is not None and rec.get("user_id") not in (user_id, None):
            return None
        raw = "wsk_" + secrets.token_urlsafe(27)
        rec["prefix"] = f"{raw[:8]}...{raw[-4:]}"
        rec["key_hash"] = _hash_key(raw)
        rec["encrypted_key"] = _encrypt_raw_key(raw)
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute(
                "UPDATE api_keys SET prefix = ?, key_hash = ?, encrypted_key = ? WHERE id = ?",
                (rec["prefix"], rec["key_hash"], rec["encrypted_key"], key_id),
            )
            conn.execute("COMMIT")
        finally:
            conn.close()
        return _public_rec(rec) | {"key": raw}

    def revoke_key(self, id_or_prefix: str, *, user_id: str | None = None) -> bool:
        target = id_or_prefix.strip()
        conn = self._connect()
        try:
            if user_id is None:
                row = conn.execute(
                    "SELECT id FROM api_keys WHERE id = ? OR prefix LIKE ? OR name = ? LIMIT 1",
                    (target, f"{target}%", target),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT id FROM api_keys WHERE (id = ? OR prefix LIKE ? OR name = ?) "
                    "AND (user_id = ? OR user_id IS NULL) LIMIT 1",
                    (target, f"{target}%", target, user_id),
                ).fetchone()
            if not row:
                return False
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("UPDATE api_keys SET active = 0 WHERE id = ?", (row["id"],))
            conn.execute("COMMIT")
            return True
        finally:
            conn.close()

    def delete_key(self, key_id: str, *, user_id: str | None = None) -> bool:
        rec = self._fetch(key_id)
        if not rec:
            return False
        if user_id is not None and rec.get("user_id") not in (user_id, None):
            return False
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            conn.execute("DELETE FROM api_key_hits WHERE key_id = ?", (key_id,))
            conn.execute("DELETE FROM api_keys WHERE id = ?", (key_id,))
            conn.execute("COMMIT")
            return True
        finally:
            conn.close()

    def record_usage(self, key_id: str) -> None:
        """Settle one successful request against the key's quota counter."""
        conn = self._connect()
        try:
            if key_id.startswith("env:"):
                conn.execute("BEGIN IMMEDIATE")
                conn.execute(
                    """
                    INSERT INTO env_key_usage (key_id, usage_count, last_used_at)
                    VALUES (?, 1, ?)
                    ON CONFLICT(key_id) DO UPDATE SET
                        usage_count = usage_count + 1,
                        last_used_at = excluded.last_used_at
                    """,
                    (key_id, now_ts()),
                )
                conn.execute("COMMIT")
                return
            conn.execute(
                "UPDATE api_keys SET usage_count = usage_count + 1, last_used_at = ? WHERE id = ?",
                (now_ts(), key_id),
            )
        finally:
            conn.close()

    # ------------------------------------------------------------------ auth
    @staticmethod
    def _env_key_scopes(s: Any) -> list[str]:
        configured = [x for x in (s.client_api_key_scopes or []) if x in ALL_SCOPES]
        return configured or list(ALL_SCOPES)

    def _verify_env_key(
        self,
        raw_key: str,
        *,
        scope: str | None,
        request: Request | None,
    ) -> dict[str, Any]:
        """Static env keys share scope / RPM / quota controls instead of being unlimited."""
        s = get_settings()
        key_id = "env:" + _hash_key(raw_key)[:16]
        rec = {"id": key_id, "name": "env-static-key", "source": "env", "scopes": self._env_key_scopes(s)}
        if scope and scope not in rec["scopes"]:
            raise HTTPException(status_code=403, detail=f"API key lacks required scope '{scope}'")
        quota = max(0, int(s.client_api_key_quota_total or 0))
        rpm = max(0, int(s.client_api_key_rate_limit_rpm or 0))
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT usage_count FROM env_key_usage WHERE key_id = ?", (key_id,)).fetchone()
            used = int(row["usage_count"]) if row else 0
            if quota and used >= quota:
                conn.execute("ROLLBACK")
                raise HTTPException(status_code=429, detail="API key total quota exceeded")
            if rpm:
                inserted = conn.execute(
                    "INSERT INTO api_key_hits (key_id, ts) VALUES (?, ?)", (key_id, now)
                ).lastrowid
                conn.execute(
                    "DELETE FROM api_key_hits WHERE key_id = ? AND ts <= ?",
                    (key_id, now - _RPM_WINDOW_SECONDS),
                )
                recent = conn.execute(
                    "SELECT COUNT(*) AS n FROM api_key_hits WHERE key_id = ? AND ts > ?",
                    (key_id, now - _RPM_WINDOW_SECONDS),
                ).fetchone()["n"]
                if recent > rpm:
                    conn.execute("DELETE FROM api_key_hits WHERE rowid = ?", (inserted,))
                    conn.execute("ROLLBACK")
                    raise HTTPException(status_code=429, detail=f"Rate limit exceeded ({rpm} requests/min)")
            conn.execute("COMMIT")
        finally:
            conn.close()
        if request is not None:
            request.state.api_key_rec = rec
        return rec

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
        # 1. Static environment keys: same guardrails as managed keys (scope/RPM/quota configurable)
        if raw_key in (s.client_api_keys or []):
            return self._verify_env_key(raw_key, scope=scope, request=request)

        # 2. Managed keys: one immediate transaction guards quota + RPM across processes
        kh = _hash_key(raw_key)
        now = time.time()
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT * FROM api_keys WHERE key_hash = ?", (kh,)).fetchone()
            rec = _row_to_rec(row) if row else None
            if rec and request is not None:
                request.state.attempted_key = _public_rec(rec)
            if not rec or not rec.get("active"):
                conn.execute("ROLLBACK")
                raise HTTPException(status_code=401, detail="Invalid or revoked API key")
            if scope and scope not in (rec.get("scopes") or ALL_SCOPES):
                conn.execute("ROLLBACK")
                raise HTTPException(status_code=403, detail=f"API key lacks required scope '{scope}'")
            quota = rec.get("quota_total")
            if quota is not None and rec.get("usage_count", 0) >= quota:
                conn.execute("ROLLBACK")
                raise HTTPException(status_code=429, detail="API key total quota exceeded")

            rpm = int(rec.get("rate_limit_rpm") or 60)
            cur = conn.execute(
                "INSERT INTO api_key_hits (key_id, ts) VALUES (?, ?)", (rec["id"], now)
            )
            insert_rowid = cur.lastrowid
            conn.execute(
                "DELETE FROM api_key_hits WHERE key_id = ? AND ts <= ?",
                (rec["id"], now - _RPM_WINDOW_SECONDS),
            )
            used = conn.execute(
                "SELECT COUNT(*) AS n FROM api_key_hits WHERE key_id = ? AND ts > ?",
                (rec["id"], now - _RPM_WINDOW_SECONDS),
            ).fetchone()["n"]
            if used > rpm:
                conn.execute("DELETE FROM api_key_hits WHERE rowid = ?", (insert_rowid,))
                conn.execute("ROLLBACK")
                raise HTTPException(status_code=429, detail=f"Rate limit exceeded ({rpm} requests/min)")
            conn.execute("COMMIT")

            pub = _public_rec(rec)
            if request is not None:
                request.state.api_key_rec = pub
            return pub
        finally:
            conn.close()


class UsageMeterMiddleware:
    """Settle quota usage only after the response completed successfully (2xx/3xx)."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        status = {"code": 0}

        async def _send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                status["code"] = int(message["status"])
            await send(message)

        await self.app(scope, receive, _send)
        rec = state.get("api_key_rec") or {}
        key_id = rec.get("id")
        if 200 <= status["code"] < 400 and key_id and key_id != "env":
            try:
                ApiKeyManager.get().record_usage(str(key_id))
            except Exception:  # noqa: BLE001 - metering must never break a response
                log.exception("failed to settle API key usage")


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


def require_scope(scope: str) -> Any:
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
