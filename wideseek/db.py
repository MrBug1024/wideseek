"""Unified SQLite persistence for SSO users, sessions, OIDC PKCE states,
Request History logs, and Exa-style Usage / Rate Limit analytics."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import secrets
import sqlite3
import threading
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import get_settings

log = logging.getLogger("wideseek.db")

ENDPOINT_META: dict[str, dict[str, str]] = {
    "search": {"label": "Search", "color": "#1840ed"},
    "contents": {"label": "Contents", "color": "#0d9488"},
    "agent": {"label": "Agent", "color": "#4f46e5"},
    "answer": {"label": "Answer", "color": "#d97706"},
    "visual": {"label": "Visual Search", "color": "#0891b2"},
    "mcp": {"label": "MCP", "color": "#64748b"},
}


def _sha256(val: str) -> str:
    return hashlib.sha256(val.encode("utf-8")).hexdigest()


def mask_ip_range(ip: str | None) -> str:
    if not ip:
        return "local"
    ip = ip.strip()
    if ip in ("127.0.0.1", "::1", "localhost", "testclient"):
        return "127.0.0.x"
    if "." in ip:
        parts = ip.split(".")
        if len(parts) == 4:
            return f"{parts[0]}.{parts[1]}.{parts[2]}.x"
    if ":" in ip:
        parts = ip.split(":")
        return ":".join(parts[:3]) + "::x"
    return ip


def estimate_cost_usd(
    endpoint_group: str,
    search_type: str | None = None,
    results_count: int = 0,
    status_code: int = 200,
) -> float:
    """Estimate Exa-equivalent API cost in USD for Spend analytics & audit comparison."""
    if status_code >= 400:
        return 0.0
    st = (search_type or "auto").lower()
    if endpoint_group == "search":
        base = 0.015 if st == "deep" else (0.004 if st in ("fast", "neural", "keyword") else 0.005)
        extra = max(0, results_count - 10) * 0.001
        return round(base + extra, 4)
    if endpoint_group == "contents":
        return round(max(1, results_count) * 0.001, 4)
    if endpoint_group == "answer":
        return 0.0050
    if endpoint_group == "agent":
        return 0.0250 if st == "deep" else 0.0150
    if endpoint_group == "visual":
        return 0.0120
    if endpoint_group == "mcp":
        return 0.0040
    return 0.0040


def sanitize_payload(obj: Any, max_chars: int = 24000) -> str:
    """Serialize payload to JSON while scrubbing large base64 data URLs and bounding size."""

    def _scrub(v: Any, depth: int = 0) -> Any:
        if depth > 7:
            return "[truncated depth]"
        if isinstance(v, str):
            if v.startswith("data:image/") and len(v) > 256:
                return f"{v[:48]}...[base64 image {len(v)} chars omitted]"
            if len(v) > 6000:
                return v[:6000] + f"...[{len(v) - 6000} chars truncated]"
            return v
        if isinstance(v, list):
            items = [_scrub(x, depth + 1) for x in v[:40]]
            if len(v) > 40:
                items.append(f"...[{len(v) - 40} more items]")
            return items
        if isinstance(v, dict):
            out = {}
            for k, val in list(v.items())[:60]:
                if k in ("imageBase64", "image_base64") and isinstance(val, str) and len(val) > 128:
                    out[k] = f"[base64 {len(val)} chars omitted]"
                else:
                    out[k] = _scrub(val, depth + 1)
            return out
        return v

    try:
        scrubbed = _scrub(obj)
        txt = json.dumps(scrubbed, ensure_ascii=False)
    except Exception:  # noqa: BLE001 - payload logging must never raise
        log.debug("failed to scrub payload; storing raw preview instead", exc_info=True)
        txt = json.dumps({"raw": str(obj)[: max_chars - 64]}, ensure_ascii=False)
    if len(txt) > max_chars:
        txt = json.dumps(
            {"_truncated": True, "preview": txt[: max_chars - 120] + "..."},
            ensure_ascii=False,
        )
    return txt


class ConsoleDB:
    _inst: ConsoleDB | None = None
    _cls_lock = threading.Lock()

    def __init__(self, db_path: Path | None = None):
        s = get_settings()
        s.ensure_dirs()
        self.db_path = Path(db_path or (s.data_dir / "console.db"))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._init_schema()

    @classmethod
    def get(cls) -> ConsoleDB:
        if cls._inst is None:
            with cls._cls_lock:
                if cls._inst is None:
                    cls._inst = ConsoleDB()
        return cls._inst

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:  # noqa: BLE001 - shutdown path
                log.debug("closing ConsoleDB connection failed", exc_info=True)

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                sub TEXT UNIQUE NOT NULL,
                username TEXT,
                name TEXT,
                email TEXT,
                email_verified INTEGER NOT NULL DEFAULT 0,
                roles_json TEXT NOT NULL DEFAULT '[]',
                auth_provider TEXT NOT NULL DEFAULT 'renhe_sso',
                team_id TEXT NOT NULL,
                team_name TEXT NOT NULL,
                plan TEXT NOT NULL DEFAULT 'Enterprise SSO',
                credits_balance REAL NOT NULL DEFAULT 10.0,
                created_at INTEGER NOT NULL,
                last_login_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                id_token TEXT,
                refresh_token TEXT,
                ip TEXT,
                user_agent TEXT,
                created_at INTEGER NOT NULL,
                expires_at INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);

            CREATE TABLE IF NOT EXISTS oidc_states (
                state TEXT PRIMARY KEY,
                nonce TEXT NOT NULL,
                code_verifier TEXT NOT NULL,
                redirect_uri TEXT NOT NULL,
                next_path TEXT NOT NULL DEFAULT '/home',
                created_at INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS request_logs (
                request_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                day TEXT NOT NULL,
                user_id TEXT,
                member_name TEXT,
                api_key_id TEXT,
                api_key_name TEXT,
                source TEXT NOT NULL,
                endpoint_group TEXT NOT NULL,
                path TEXT NOT NULL,
                method TEXT NOT NULL,
                status_code INTEGER NOT NULL,
                latency_ms INTEGER NOT NULL,
                cost_usd REAL NOT NULL DEFAULT 0.0,
                query_text TEXT,
                search_type TEXT,
                results_count INTEGER NOT NULL DEFAULT 0,
                ip_range TEXT,
                error_text TEXT,
                request_json TEXT,
                response_json TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_req_ts ON request_logs(ts DESC);
            CREATE INDEX IF NOT EXISTS idx_req_day_ep ON request_logs(day, endpoint_group);
            CREATE INDEX IF NOT EXISTS idx_req_key ON request_logs(api_key_id, ts DESC);
            CREATE INDEX IF NOT EXISTS idx_req_user ON request_logs(user_id, ts DESC);
            """
        )
        self._conn.commit()

    # ------------------------------------------------------------------ Users (Primary key = OIDC `sub`)
    def _row_to_user(self, row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        d = dict(row)
        try:
            d["roles"] = json.loads(d.pop("roles_json", "[]") or "[]")
        except Exception:  # noqa: BLE001 - corrupt row should not break login
            log.warning("invalid roles_json for user %s; using empty roles", d.get("id"), exc_info=True)
            d["roles"] = []
        d["email_verified"] = bool(d.get("email_verified"))
        return d

    def upsert_user_by_sub(
        self,
        sub: str,
        *,
        username: str | None = None,
        name: str | None = None,
        email: str | None = None,
        email_verified: bool = False,
        roles: list[str] | None = None,
        auth_provider: str = "renhe_sso",
    ) -> dict[str, Any]:
        """Upsert user strictly by OIDC `sub` claim (never using email as primary key)."""
        sub = sub.strip()
        if not sub:
            raise ValueError("OIDC sub claim is required")
        now = int(time.time())
        display = (name or username or (email.split("@")[0] if email else "") or sub[:12]).strip()
        uname = (username or (email.split("@")[0] if email else display)).strip()
        roles_str = json.dumps(list(dict.fromkeys(roles or [])), ensure_ascii=False)

        with self._lock:
            cur = self._conn.execute("SELECT * FROM users WHERE sub = ?", (sub,))
            existing = cur.fetchone()
            if existing:
                self._conn.execute(
                    """
                    UPDATE users
                    SET username = COALESCE(?, username),
                        name = COALESCE(?, name),
                        email = COALESCE(?, email),
                        email_verified = ?,
                        roles_json = ?,
                        auth_provider = ?,
                        last_login_at = ?
                    WHERE sub = ?
                    """,
                    (
                        uname or None,
                        display or None,
                        email or None,
                        1 if email_verified else 0,
                        roles_str,
                        auth_provider,
                        now,
                        sub,
                    ),
                )
                self._conn.commit()
                row = self._conn.execute("SELECT * FROM users WHERE sub = ?", (sub,)).fetchone()
                return self._row_to_user(row)  # type: ignore[return-value]

            uid = "usr_" + uuid.uuid4().hex[:12]
            team_id = "team_" + uuid.uuid4().hex[:12]
            team_name = f"{display}'s Personal"
            self._conn.execute(
                """
                INSERT INTO users (
                    id, sub, username, name, email, email_verified, roles_json,
                    auth_provider, team_id, team_name, plan, credits_balance,
                    created_at, last_login_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    uid,
                    sub,
                    uname,
                    display,
                    email,
                    1 if email_verified else 0,
                    roles_str,
                    auth_provider,
                    team_id,
                    team_name,
                    "Enterprise SSO" if auth_provider == "renhe_sso" else "Local Dev",
                    10.0,
                    now,
                    now,
                ),
            )
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone()
            return self._row_to_user(row)  # type: ignore[return-value]

    def get_user(self, user_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return self._row_to_user(row)

    def list_members(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM users ORDER BY last_login_at DESC").fetchall()
            return [self._row_to_user(r) for r in rows if r is not None]  # type: ignore[misc]

    def update_user_team(self, user_id: str, *, team_name: str) -> dict[str, Any] | None:
        clean = team_name.strip()[:64]
        if not clean:
            return self.get_user(user_id)
        with self._lock:
            self._conn.execute("UPDATE users SET team_name = ? WHERE id = ?", (clean, user_id))
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return self._row_to_user(row)

    # ------------------------------------------------------------------ OIDC Authorization States (PKCE + Nonce)
    def save_oidc_state(
        self,
        *,
        state: str,
        nonce: str,
        code_verifier: str,
        redirect_uri: str,
        next_path: str = "/home",
    ) -> None:
        now = int(time.time())
        cutoff = now - 900
        with self._lock:
            self._conn.execute("DELETE FROM oidc_states WHERE created_at < ?", (cutoff,))
            self._conn.execute(
                """
                INSERT OR REPLACE INTO oidc_states (state, nonce, code_verifier, redirect_uri, next_path, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (state, nonce, code_verifier, redirect_uri, next_path or "/home", now),
            )
            self._conn.commit()

    def consume_oidc_state(self, state: str, max_age: int = 900) -> dict[str, Any] | None:
        if not state:
            return None
        now = int(time.time())
        with self._lock:
            row = self._conn.execute("SELECT * FROM oidc_states WHERE state = ?", (state,)).fetchone()
            self._conn.execute("DELETE FROM oidc_states WHERE state = ? OR created_at < ?", (state, now - max_age))
            self._conn.commit()
            if not row:
                return None
            d = dict(row)
            if now - int(d["created_at"]) > max_age:
                return None
            return d

    # ------------------------------------------------------------------ Server Sessions
    def create_session(
        self,
        user_id: str,
        *,
        id_token: str | None = None,
        refresh_token: str | None = None,
        ip: str | None = None,
        user_agent: str | None = None,
        ttl_seconds: int = 3600 * 24 * 7,
    ) -> str:
        raw = "wss_" + secrets.token_urlsafe(32)
        th = _sha256(raw)
        now = int(time.time())
        exp = now + max(300, int(ttl_seconds))
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            self._conn.execute(
                """
                INSERT INTO sessions (token_hash, user_id, id_token, refresh_token, ip, user_agent, created_at, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (th, user_id, id_token, refresh_token, ip, (user_agent or "")[:240], now, exp),
            )
            self._conn.commit()
        return raw

    def get_session_and_user(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        th = _sha256(raw_token.strip())
        now = int(time.time())
        with self._lock:
            s_row = self._conn.execute(
                "SELECT * FROM sessions WHERE token_hash = ? AND expires_at > ?",
                (th, now),
            ).fetchone()
            if not s_row:
                return None
            u_row = self._conn.execute("SELECT * FROM users WHERE id = ?", (s_row["user_id"],)).fetchone()
            if not u_row:
                return None
            return {"session": dict(s_row), "user": self._row_to_user(u_row)}

    def delete_session(self, raw_token: str | None) -> dict[str, Any] | None:
        if not raw_token:
            return None
        th = _sha256(raw_token.strip())
        with self._lock:
            s_row = self._conn.execute("SELECT * FROM sessions WHERE token_hash = ?", (th,)).fetchone()
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (th,))
            self._conn.commit()
            return dict(s_row) if s_row else None

    # ------------------------------------------------------------------ Request History & Usage Telemetry
    def record_request(
        self,
        *,
        request_id: str | None = None,
        ts: float | None = None,
        user_id: str | None = None,
        member_name: str | None = None,
        api_key_id: str | None = None,
        api_key_name: str | None = None,
        source: str = "api",
        endpoint_group: str = "search",
        path: str = "/v1/search",
        method: str = "POST",
        status_code: int = 200,
        latency_ms: int = 0,
        cost_usd: float | None = None,
        query_text: str | None = None,
        search_type: str | None = None,
        results_count: int = 0,
        client_ip: str | None = None,
        error_text: str | None = None,
        request_payload: Any = None,
        response_payload: Any = None,
    ) -> str:
        rid = request_id or ("req_" + uuid.uuid4().hex[:16])
        now_f = float(ts if ts is not None else time.time())
        day_str = dt.datetime.fromtimestamp(now_f).strftime("%Y-%m-%d")
        eff_cost = (
            float(cost_usd)
            if cost_usd is not None
            else estimate_cost_usd(endpoint_group, search_type, results_count, status_code)
        )
        req_str = sanitize_payload(request_payload, max_chars=16000) if request_payload is not None else None
        resp_str = sanitize_payload(response_payload, max_chars=32000) if response_payload is not None else None
        q_clean = (query_text or "").strip()[:320] or None

        with self._lock:
            if self._conn.execute("SELECT 1 FROM request_logs WHERE request_id = ?", (rid,)).fetchone():
                rid = "req_" + uuid.uuid4().hex[:16]
            if user_id and not member_name:
                urow = self._conn.execute("SELECT name, username FROM users WHERE id = ?", (user_id,)).fetchone()
                if urow:
                    member_name = urow["name"] or urow["username"]
            self._conn.execute(
                """
                INSERT OR REPLACE INTO request_logs (
                    request_id, ts, day, user_id, member_name, api_key_id, api_key_name,
                    source, endpoint_group, path, method, status_code, latency_ms, cost_usd,
                    query_text, search_type, results_count, ip_range, error_text,
                    request_json, response_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    now_f,
                    day_str,
                    user_id,
                    member_name,
                    api_key_id,
                    api_key_name,
                    source,
                    endpoint_group,
                    path,
                    method.upper(),
                    int(status_code),
                    max(0, int(latency_ms)),
                    eff_cost,
                    q_clean,
                    (search_type or "auto").lower(),
                    max(0, int(results_count)),
                    mask_ip_range(client_ip),
                    (error_text or "")[:400] or None,
                    req_str,
                    resp_str,
                ),
            )
            self._conn.commit()
        return rid

    def query_requests(
        self,
        *,
        window: str = "30d",
        start_ts: float | None = None,
        end_ts: float | None = None,
        endpoint: str | None = None,
        source: str | None = None,
        status: str | None = None,
        search_type: str | None = None,
        api_key_id: str | None = None,
        member_id: str | None = None,
        q: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> dict[str, Any]:
        now = time.time()
        win_map = {
            "1h": 3600,
            "6h": 6 * 3600,
            "24h": 24 * 3600,
            "7d": 7 * 86400,
            "30d": 30 * 86400,
            "90d": 90 * 86400,
        }
        clauses: list[str] = []
        params: list[Any] = []

        if start_ts is not None:
            clauses.append("ts >= ?")
            params.append(float(start_ts))
        elif window in win_map:
            clauses.append("ts >= ?")
            params.append(now - win_map[window])
        if end_ts is not None:
            clauses.append("ts <= ?")
            params.append(float(end_ts))

        if endpoint and endpoint not in ("all", ""):
            clauses.append("endpoint_group = ?")
            params.append(endpoint.lower())
        if source and source not in ("all", ""):
            clauses.append("source = ?")
            params.append(source.lower())
        if status and status not in ("all", ""):
            if status == "2xx":
                clauses.append("status_code >= 200 AND status_code < 300")
            elif status == "4xx":
                clauses.append("status_code >= 400 AND status_code < 500")
            elif status == "5xx":
                clauses.append("status_code >= 500")
            elif status == "error":
                clauses.append("status_code >= 400")
            elif status.isdigit():
                clauses.append("status_code = ?")
                params.append(int(status))
        if search_type and search_type not in ("all", ""):
            clauses.append("search_type = ?")
            params.append(search_type.lower())
        if api_key_id and api_key_id not in ("all", ""):
            clauses.append("api_key_id = ?")
            params.append(api_key_id)
        if member_id and member_id not in ("all", ""):
            clauses.append("user_id = ?")
            params.append(member_id)
        if q and q.strip():
            clauses.append("(query_text LIKE ? OR request_id LIKE ? OR path LIKE ?)")
            pat = f"%{q.strip()}%"
            params.extend([pat, pat, pat])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        lim = max(1, min(int(limit), 500))
        off = max(0, int(offset))

        with self._lock:
            total = self._conn.execute(
                f"SELECT COUNT(*) AS cnt FROM request_logs {where_sql}",
                params,
            ).fetchone()["cnt"]
            rows = self._conn.execute(
                f"""
                SELECT request_id, ts, day, user_id, member_name, api_key_id, api_key_name,
                       source, endpoint_group, path, method, status_code, latency_ms, cost_usd,
                       query_text, search_type, results_count, ip_range, error_text
                FROM request_logs
                {where_sql}
                ORDER BY ts DESC
                LIMIT ? OFFSET ?
                """,
                [*params, lim, off],
            ).fetchall()

        return {"total": int(total), "items": [dict(r) for r in rows]}

    def get_request_detail(self, request_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM request_logs WHERE request_id = ?",
                (request_id,),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        for src_k, dst_k in (("request_json", "request_payload"), ("response_json", "response_payload")):
            raw = d.pop(src_k, None)
            if raw:
                try:
                    d[dst_k] = json.loads(raw)
                except Exception:  # noqa: BLE001 - keep the raw string for diagnostics
                    log.debug("invalid %s JSON for request %s", dst_k, request_id, exc_info=True)
                    d[dst_k] = raw
            else:
                d[dst_k] = None
        return d

    def query_usage(
        self,
        *,
        start_date: str | None = None,
        end_date: str | None = None,
        endpoint: str | None = None,
        api_key_id: str | None = None,
        member_id: str | None = None,
        default_qps_limit: int = 10,
    ) -> dict[str, Any]:
        today = dt.date.today()
        try:
            end_d = dt.date.fromisoformat(end_date) if end_date else today
        except ValueError:
            log.warning("invalid end_date %r; using today", end_date)
            end_d = today
        try:
            start_d = dt.date.fromisoformat(start_date) if start_date else (end_d - dt.timedelta(days=29))
        except ValueError:
            log.warning("invalid start_date %r; using 30-day window", start_date)
        if start_d > end_d:
            start_d, end_d = end_d, start_d

        start_str = start_d.isoformat()
        end_str = end_d.isoformat()

        clauses = ["day >= ?", "day <= ?"]
        params: list[Any] = [start_str, end_str]
        if endpoint and endpoint not in ("all", ""):
            clauses.append("endpoint_group = ?")
            params.append(endpoint.lower())
        if api_key_id and api_key_id not in ("all", ""):
            clauses.append("api_key_id = ?")
            params.append(api_key_id)
        if member_id and member_id not in ("all", ""):
            clauses.append("user_id = ?")
            params.append(member_id)

        where_sql = "WHERE " + " AND ".join(clauses)

        with self._lock:
            rows = self._conn.execute(
                f"""
                SELECT ts, day, user_id, member_name, api_key_id, api_key_name,
                       endpoint_group, status_code, cost_usd, latency_ms
                FROM request_logs
                {where_sql}
                ORDER BY ts ASC
                """,
                params,
            ).fetchall()

        # Build continuous daily buckets
        num_days = max(1, (end_d - start_d).days + 1)
        day_map: dict[str, dict[str, Any]] = {}
        for i in range(num_days):
            cur_d = start_d + dt.timedelta(days=i)
            ds = cur_d.isoformat()
            day_map[ds] = {
                "date": ds,
                "label": cur_d.strftime("%b ") + str(cur_d.day),
                "total_requests": 0,
                "total_spend": 0.0,
                "by_endpoint": {k: 0 for k in ENDPOINT_META},
                "by_endpoint_spend": {k: 0.0 for k in ENDPOINT_META},
                "errors_429": 0,
                "errors_other": 0,
                "ok_count": 0,
            }

        total_reqs = 0
        total_spend = 0.0
        ok_total = 0
        err_429_total = 0
        err_other_total = 0

        ep_agg: dict[str, dict[str, float]] = defaultdict(lambda: {"volume": 0, "spend": 0.0})
        key_agg: dict[str, dict[str, Any]] = {}
        mem_agg: dict[str, dict[str, Any]] = {}

        # Per-second QPS peak & 24-bucket sparkline tracking (matching Exa Rate Limits table)
        start_epoch = dt.datetime.combine(start_d, dt.time.min).timestamp()
        end_epoch = dt.datetime.combine(end_d, dt.time.max).timestamp()
        span_sec = max(1.0, end_epoch - start_epoch)

        rl_sec_counts: dict[str, dict[int, int]] = {
            "search_answer": defaultdict(int),
            "agent": defaultdict(int),
            "contents": defaultdict(int),
        }
        rl_spark: dict[str, list[int]] = {
            "search_answer": [0] * 24,
            "agent": [0] * 24,
            "contents": [0] * 24,
        }

        for r in rows:
            ds = r["day"]
            ep = r["endpoint_group"] if r["endpoint_group"] in ENDPOINT_META else "search"
            sc = int(r["status_code"])
            cost = float(r["cost_usd"] or 0.0)
            ts_val = float(r["ts"])

            total_reqs += 1
            total_spend += cost
            if 200 <= sc < 400:
                ok_total += 1
            elif sc == 429:
                err_429_total += 1
            else:
                err_other_total += 1

            bucket = day_map.get(ds)
            if bucket is not None:
                bucket["total_requests"] += 1
                bucket["total_spend"] = round(bucket["total_spend"] + cost, 4)
                bucket["by_endpoint"][ep] += 1
                bucket["by_endpoint_spend"][ep] = round(bucket["by_endpoint_spend"][ep] + cost, 4)
                if 200 <= sc < 400:
                    bucket["ok_count"] += 1
                elif sc == 429:
                    bucket["errors_429"] += 1
                else:
                    bucket["errors_other"] += 1

            ep_agg[ep]["volume"] += 1
            ep_agg[ep]["spend"] += cost

            kid = r["api_key_id"] or "session"
            kname = r["api_key_name"] or ("Playground Session" if kid == "session" else kid)
            if kid not in key_agg:
                key_agg[kid] = {"key": kid, "label": kname, "volume": 0, "spend": 0.0}
            key_agg[kid]["volume"] += 1
            key_agg[kid]["spend"] = round(key_agg[kid]["spend"] + cost, 4)

            mid = r["user_id"] or "anonymous"
            mname = r["member_name"] or ("Anonymous / External API" if mid == "anonymous" else mid)
            if mid not in mem_agg:
                mem_agg[mid] = {"key": mid, "label": mname, "volume": 0, "spend": 0.0}
            mem_agg[mid]["volume"] += 1
            mem_agg[mid]["spend"] = round(mem_agg[mid]["spend"] + cost, 4)

            rl_cat = "agent" if ep == "agent" else ("contents" if ep == "contents" else "search_answer")
            sec_i = int(ts_val)
            rl_sec_counts[rl_cat][sec_i] += 1
            b_idx = min(23, max(0, int(((ts_val - start_epoch) / span_sec) * 24)))
            rl_spark[rl_cat][b_idx] += 1

        by_endpoint: list[dict[str, Any]] = [
            {
                "key": k,
                "label": meta["label"],
                "color": meta["color"],
                "volume": int(ep_agg[k]["volume"]),
                "spend": round(float(ep_agg[k]["spend"]), 4),
            }
            for k, meta in ENDPOINT_META.items()
            if ep_agg[k]["volume"] > 0 or k in ("search", "contents")
        ]
        by_endpoint.sort(key=lambda x: (-x["volume"], x["label"]))

        by_api_key = sorted(key_agg.values(), key=lambda x: -x["volume"])
        by_member = sorted(mem_agg.values(), key=lambda x: -x["volume"])

        def _peak(cat: str) -> int:
            d = rl_sec_counts[cat]
            return max(d.values()) if d else 0

        sa_limit = max(1, int(default_qps_limit))
        ag_limit = 50
        ct_limit = 110
        sa_peak = _peak("search_answer")
        ag_peak = _peak("agent")
        ct_peak = _peak("contents")

        rate_limits = [
            {
                "key": "search",
                "endpoint": "Search & Answer",
                "limit_label": f"{sa_limit} QPS",
                "limit_value": sa_limit,
                "peak": sa_peak,
                "peak_pct": round((sa_peak / sa_limit) * 100),
                "trend": rl_spark["search_answer"],
            },
            {
                "key": "agent",
                "endpoint": "Agent",
                "limit_label": f"{ag_limit} concurrent runs",
                "limit_value": ag_limit,
                "peak": ag_peak,
                "peak_pct": round((ag_peak / ag_limit) * 100),
                "trend": rl_spark["agent"],
            },
            {
                "key": "contents",
                "endpoint": "Contents",
                "limit_label": f"{ct_limit} QPS",
                "limit_value": ct_limit,
                "peak": ct_peak,
                "peak_pct": round((ct_peak / ct_limit) * 100),
                "trend": rl_spark["contents"],
            },
        ]

        success_rate = round((ok_total / total_reqs) * 100, 1) if total_reqs > 0 else 100.0

        return {
            "start_date": start_str,
            "end_date": end_str,
            "totals": {
                "requests": total_reqs,
                "spend_usd": round(total_spend, 4),
                "success_count": ok_total,
                "rate_limited_429": err_429_total,
                "other_errors": err_other_total,
                "success_rate": success_rate,
            },
            "daily_series": list(day_map.values()),
            "breakdown": {
                "by_endpoint": by_endpoint,
                "by_api_key": by_api_key,
                "by_member": by_member,
            },
            "rate_limits": rate_limits,
        }
