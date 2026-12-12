"""SSO Authentication routes (/auth/*), Exa-style Console Management APIs (/api/console/*),
and zero-buffering ASGI request telemetry middleware."""
from __future__ import annotations

import csv
import io
import json
import logging
import time
import uuid
from typing import Any
from urllib.parse import urlencode

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from ..auth import ALL_SCOPES, ApiKeyManager, verify_admin
from ..config import get_settings
from ..db import ConsoleDB
from ..sso import (
    OIDCClient,
    get_current_session,
    get_current_user_optional,
    is_loopback_request,
    require_user,
    sanitize_next_path,
    save_oidc_config_to_env,
)

log = logging.getLogger("wideseek.console")
router = APIRouter()

# Map tracked API paths -> (endpoint_group, default_search_type)
TRACKED_PATHS: dict[str, tuple[str, str]] = {
    "/search": ("search", "auto"),
    "/v1/search": ("search", "auto"),
    "/search/image": ("visual", "visual"),
    "/v1/search/image": ("visual", "visual"),
    "/find_similar": ("search", "similar"),
    "/v1/find_similar": ("search", "similar"),
    "/findSimilar": ("search", "similar"),
    "/v1/findSimilar": ("search", "similar"),
    "/discover": ("search", "discover"),
    "/contents": ("contents", "contents"),
    "/v1/contents": ("contents", "contents"),
    "/drilldown": ("contents", "drilldown"),
    "/v1/drilldown": ("contents", "drilldown"),
    "/answer": ("answer", "answer"),
    "/v1/answer": ("answer", "answer"),
    "/agent/chat": ("agent", "agent"),
    "/v1/agent/chat": ("agent", "agent"),
    "/v1/chat/completions": ("agent", "chat_completions"),
    "/mcp": ("mcp", "mcp"),
}


def _parse_sse_capture(raw_text: str) -> tuple[dict[str, Any], int, str | None]:
    """Reconstruct a concise JSON summary from captured SSE `data: ...` frames."""
    answer_parts: list[str] = []
    results: list[Any] = []
    steps: list[Any] = []
    model_name: str | None = None
    err_msg: str | None = None

    for block in raw_text.split("\n\n"):
        for line in block.splitlines():
            if not line.startswith("data: "):
                continue
            payload = line[6:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                ev = json.loads(payload)
            except Exception:
                log.debug("skipping malformed SSE frame", exc_info=True)
            if not isinstance(ev, dict):
                continue
            # Custom WideSeek SSE events (/agent/chat, /answer)
            ev_type = ev.get("type")
            if ev_type == "token":
                answer_parts.append(str(ev.get("text") or ""))
            elif ev_type in ("sources", "results"):
                results = ev.get("results") or results
                model_name = ev.get("model") or model_name
            elif ev_type == "step_start":
                for c in ev.get("calls") or []:
                    steps.append({"tool": c.get("name"), "args": c.get("args")})
            elif ev_type == "error":
                err_msg = str(ev.get("message") or "stream error")
            elif ev_type == "done":
                model_name = ev.get("model") or model_name
            # OpenAI /v1/chat/completions SSE chunks
            elif ev.get("object") == "chat.completion.chunk":
                model_name = ev.get("model") or model_name
                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    delta = choices[0].get("delta") or {}
                    if delta.get("content"):
                        answer_parts.append(str(delta["content"]))

    summary = {
        "streamed": True,
        "model": model_name,
        "answer": "".join(answer_parts)[:8000],
        "steps": steps[:12],
        "resultsCount": len(results),
        "results": results[:10],
    }
    if err_msg:
        summary["error"] = err_msg
    return summary, len(results), err_msg


class TelemetryASGIMiddleware:
    """Zero-buffering pure ASGI middleware recording every API/Playground/MCP call to SQLite."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        path = scope.get("path") or ""
        if path not in TRACKED_PATHS:
            await self.app(scope, receive, send)
            return

        method = (scope.get("method") or "POST").upper()
        if method == "OPTIONS":
            await self.app(scope, receive, send)
            return

        t0 = time.perf_counter()
        ts_epoch = time.time()
        req_chunks: list[bytes] = []
        req_len = 0
        resp_chunks: list[bytes] = []
        resp_len = 0
        status_code = 500
        content_type = ""

        async def wrapped_receive() -> dict[str, Any]:
            nonlocal req_len
            msg = await receive()
            if msg.get("type") == "http.request":
                body = msg.get("body") or b""
                if body and req_len < 49152:
                    take = body[: 49152 - req_len]
                    req_chunks.append(take)
                    req_len += len(take)
            return msg

        async def wrapped_send(msg: dict[str, Any]) -> None:
            nonlocal status_code, content_type, resp_len
            mtype = msg.get("type")
            if mtype == "http.response.start":
                status_code = int(msg.get("status") or 200)
                for hk, hv in msg.get("headers") or []:
                    if hk.lower() == b"content-type":
                        content_type = hv.decode("latin-1", errors="ignore").lower()
                        break
            elif mtype == "http.response.body":
                body = msg.get("body") or b""
                if body and resp_len < 65536:
                    take = body[: 65536 - resp_len]
                    resp_chunks.append(take)
                    resp_len += len(take)
            await send(msg)

        try:
            await self.app(scope, wrapped_receive, wrapped_send)
        finally:
            try:
                self._finalize_log(
                    scope=scope,
                    path=path,
                    method=method,
                    ts_epoch=ts_epoch,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                    status_code=status_code,
                    content_type=content_type,
                    req_bytes=b"".join(req_chunks),
                    resp_bytes=b"".join(resp_chunks),
                )
            except Exception as e:
                log.debug("Telemetry record skipped: %s", e)

    def _finalize_log(
        self,
        *,
        scope: dict[str, Any],
        path: str,
        method: str,
        ts_epoch: float,
        latency_ms: int,
        status_code: int,
        content_type: str,
        req_bytes: bytes,
        resp_bytes: bytes,
    ) -> None:
        ep_group, default_stype = TRACKED_PATHS[path]
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1", errors="ignore")
            for k, v in (scope.get("headers") or [])
        }
        state_dict: dict[str, Any] = scope.get("state") or {}
        key_rec = state_dict.get("api_key_rec") or state_dict.get("attempted_key")
        sess_user = state_dict.get("session_user")

        # Determine source (playground vs mcp vs api)
        explicit_src = (headers.get("x-wideseek-source") or "").strip().lower()
        if ep_group == "mcp":
            source = "mcp"
        elif explicit_src in ("playground", "api", "mcp"):
            source = explicit_src
        elif sess_user is not None and key_rec is None:
            source = "playground"
        else:
            source = "api"

        # Resolve user & key metadata
        api_key_id = key_rec.get("id") if isinstance(key_rec, dict) else None
        api_key_name = key_rec.get("name") if isinstance(key_rec, dict) else None
        # Match authentication precedence. An operator key has no personal owner,
        # even when the browser also supplies a console session cookie.
        if isinstance(key_rec, dict):
            user_id = key_rec.get("user_id")
            member_name = None
        else:
            owner = sess_user if isinstance(sess_user, dict) else get_current_user_optional(Request(scope))
            user_id = owner.get("id") if owner else None
            member_name = owner.get("name") if owner else None

        # Parse request payload
        req_payload: Any = None
        query_text: str | None = None
        search_type = default_stype

        if method == "GET":
            qs = (scope.get("query_string") or b"").decode("utf-8", errors="ignore")
            req_payload = {"query_string": qs}
            query_text = qs
        elif req_bytes:
            try:
                req_payload = json.loads(req_bytes.decode("utf-8", errors="ignore"))
            except Exception:
                req_payload = {"raw": req_bytes.decode("utf-8", errors="ignore")[:1000]}

        if isinstance(req_payload, dict):
            if ep_group == "mcp":
                m_method = req_payload.get("method") or "rpc"
                if m_method in ("ping", "initialize", "notifications/initialized", "tools/list"):
                    # Skip noisy MCP handshake pings unless tools/call
                    if m_method != "tools/call" and status_code < 400:
                        return
                params = req_payload.get("params") or {}
                t_name = params.get("name") or m_method
                t_args = params.get("arguments") or {}
                query_text = f"{t_name}: {t_args.get('query') or t_args.get('url') or ''}".strip(": ")
                search_type = str(t_args.get("mode") or t_name)[:24]
            elif ep_group == "contents":
                urls = req_payload.get("urls")
                if isinstance(urls, list) and urls:
                    query_text = urls[0] + (f" (+{len(urls) - 1} URLs)" if len(urls) > 1 else "")
                else:
                    query_text = req_payload.get("url")
            elif ep_group == "agent":
                msgs = req_payload.get("messages") or []
                if isinstance(msgs, list) and msgs:
                    last_u = next((m for m in reversed(msgs) if isinstance(m, dict) and m.get("role") == "user"), msgs[-1])
                    if isinstance(last_u, dict):
                        query_text = str(last_u.get("content") or "Multimodal Visual Turn")
                search_type = str(req_payload.get("mode") or default_stype)
            else:
                query_text = (
                    req_payload.get("query")
                    or req_payload.get("url")
                    or req_payload.get("imageUrl")
                    or ("Photo Visual Deep Search" if req_payload.get("imageBase64") else None)
                )
                search_type = str(req_payload.get("type") or req_payload.get("mode") or default_stype)

        # Parse response payload
        resp_payload: Any = None
        results_count = 0
        request_id: str | None = None
        error_text: str | None = None

        raw_resp_str = resp_bytes.decode("utf-8", errors="ignore") if resp_bytes else ""
        if "text/event-stream" in content_type:
            resp_payload, results_count, error_text = _parse_sse_capture(raw_resp_str)
        elif raw_resp_str:
            try:
                resp_payload = json.loads(raw_resp_str)
                if isinstance(resp_payload, dict):
                    rid = resp_payload.get("requestId") or resp_payload.get("request_id") or resp_payload.get("id")
                    if isinstance(rid, str) and rid.strip():
                        request_id = rid.strip()
                    res_list = resp_payload.get("results")
                    if isinstance(res_list, list):
                        results_count = len(res_list)
                    elif resp_payload.get("page"):
                        results_count = 1 + len(resp_payload.get("subpages") or [])
                    if status_code >= 400:
                        error_text = str(resp_payload.get("detail") or resp_payload.get("error") or status_code)
            except Exception:
                resp_payload = {"raw": raw_resp_str[:4000]}
                if status_code >= 400:
                    error_text = raw_resp_str[:240]

        if not request_id:
            request_id = "req_" + uuid.uuid4().hex[:16]

        client_tuple = scope.get("client")
        client_ip = (
            (headers.get("x-forwarded-for") or "").split(",")[0].strip()
            or (client_tuple[0] if client_tuple else None)
        )

        ConsoleDB.get().record_request(
            request_id=request_id,
            ts=ts_epoch,
            user_id=user_id,
            member_name=member_name,
            api_key_id=api_key_id,
            api_key_name=api_key_name,
            source=source,
            endpoint_group=ep_group,
            path=path,
            method=method,
            status_code=status_code,
            latency_ms=latency_ms,
            query_text=query_text,
            search_type=search_type,
            results_count=results_count,
            client_ip=client_ip,
            error_text=error_text,
            request_payload=req_payload,
            response_payload=resp_payload,
        )


# ------------------------------------------------------------------ Schemas
class DevLoginIn(BaseModel):
    name: str = "Developer"
    email: str = "dev@localhost"


class SSOSetupIn(BaseModel):
    client_id: str = Field(..., alias="clientId")
    client_secret: str | None = Field(None, alias="clientSecret")
    issuer: str | None = None
    redirect_uri: str | None = Field(None, alias="redirectUri")
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class ConsoleKeyCreateIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    name: str
    qps_limit: int | None = Field(10, alias="qpsLimit")
    rate_limit_rpm: int | None = Field(None, alias="rateLimitRpm")
    quota_total: int | None = Field(None, alias="quotaTotal")
    scopes: list[str] | None = None


class ConsoleKeyUpdateIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="ignore")
    name: str | None = None
    qps_limit: int | None = Field(None, alias="qpsLimit")
    rate_limit_rpm: int | None = Field(None, alias="rateLimitRpm")
    quota_total: int | None = Field(-1, alias="quotaTotal")
    scopes: list[str] | None = None


class TeamUpdateIn(BaseModel):
    team_name: str = Field(..., alias="teamName")
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


def _cookie_is_secure(request: Request, trust_forwarded_proto: bool) -> bool:
    """Decide the Secure flag from the transport scheme, not from a spoofable header.

    ``request.url.scheme`` is what uvicorn sees on the wire unless the operator opts
    into ``--proxy-headers --forwarded-allow-ips=<proxy>``; in that mode Starlette
    already rewrites it, so no extra trust is needed. Only when explicitly configured
    do we read X-Forwarded-Proto (e.g. a proxy that does not set the scheme).
    """
    if request.url.scheme == "https":
        return True
    if not trust_forwarded_proto:
        return False
    forwarded = (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    return forwarded == "https"


def _set_session_cookie(response: Response, request: Request, raw_session: str) -> None:
    s = get_settings()
    response.set_cookie(
        key=s.session_cookie_name,
        value=raw_session,
        max_age=s.session_ttl_seconds,
        httponly=True,
        samesite="lax",
        secure=_cookie_is_secure(request, s.trust_forwarded_proto),
        path="/",
    )


# ------------------------------------------------------------------ /auth/* (Renhe OIDC SSO)
@router.get("/auth/config")
async def auth_config(request: Request):
    s = get_settings()
    oidc = OIDCClient.get()
    loopback = is_loopback_request(request)
    return {
        "sso_configured": s.sso_configured,
        "issuer": s.oidc_issuer,
        "client_id": s.oidc_client_id or "",
        "has_client_secret": bool(s.oidc_client_secret),
        "scopes": s.oidc_scopes,
        "callback_url": oidc.resolve_redirect_uri(request),
        "post_logout_url": oidc.resolve_post_logout_uri(request),
        "portal_url": "https://sso.rhdata.cn/portal/",
        "docs_url": "https://sso.rhdata.cn/docs/",
        "register_url": f"{s.oidc_issuer}/account",
        "is_loopback": loopback,
        "dev_login_available": bool(s.dev_login_enabled and loopback),
    }


@router.get("/auth/login")
async def auth_login(request: Request, next: str = "/home"):
    s = get_settings()
    safe_next = sanitize_next_path(next)
    if not s.sso_configured:
        return RedirectResponse(url=f"/login?{urlencode({'setup': '1', 'next': safe_next})}", status_code=302)
    auth_url = await OIDCClient.get().build_authorize_url(request, next_path=safe_next)
    return RedirectResponse(url=auth_url, status_code=302)


@router.get("/auth/callback")
async def auth_callback(
    request: Request,
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
    error_description: str | None = None,
):
    if error:
        msg = error_description or error
        return RedirectResponse(url=f"/login?{urlencode({'error': msg})}", status_code=302)
    if not code or not state:
        return RedirectResponse(
            url=f"/login?{urlencode({'error': 'Missing OIDC authorization code or state parameter'})}",
            status_code=302,
        )

    try:
        verified = await OIDCClient.get().exchange_and_verify(code=code, state=state)
    except HTTPException as e:
        return RedirectResponse(url=f"/login?{urlencode({'error': str(e.detail)})}", status_code=302)
    except Exception as e:
        log.exception("SSO callback error")
        return RedirectResponse(url=f"/login?{urlencode({'error': f'SSO login error: {e}'})}", status_code=302)

    db = ConsoleDB.get()
    user = db.upsert_user_by_sub(
        verified["sub"],
        username=verified["username"],
        name=verified["name"],
        email=verified["email"],
        email_verified=verified["email_verified"],
        roles=verified["roles"],
        auth_provider="renhe_sso",
    )
    ApiKeyManager.get().ensure_default_key(user["id"], name="Default")

    s = get_settings()
    raw_sess = db.create_session(
        user["id"],
        id_token=verified.get("id_token"),
        refresh_token=verified.get("refresh_token"),
        ip=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
        ttl_seconds=s.session_ttl_seconds,
    )
    resp = RedirectResponse(url=sanitize_next_path(verified.get("next_path")), status_code=302)
    _set_session_cookie(resp, request, raw_sess)
    return resp


@router.post("/auth/dev-login")
async def auth_dev_login(body: DevLoginIn, request: Request):
    s = get_settings()
    if not s.dev_login_enabled:
        raise HTTPException(
            403, "Developer login is disabled (set WIDESEEK_DEV_LOGIN_ENABLED=true for local development)"
        )
    if not is_loopback_request(request):
        raise HTTPException(403, "Developer login is restricted to local loopback peers (127.0.0.1 / localhost)")

    db = ConsoleDB.get()
    clean_email = (body.email or "dev@localhost").strip()
    clean_name = (body.name or "Developer").strip()
    sub = f"local-dev:{clean_email.lower()}"
    user = db.upsert_user_by_sub(
        sub,
        username=clean_email.split("@")[0],
        name=clean_name,
        email=clean_email,
        email_verified=True,
        roles=["admin", "developer"],
        auth_provider="local_dev",
    )
    default_key = ApiKeyManager.get().ensure_default_key(user["id"], name="Default")
    raw_sess = db.create_session(
        user["id"],
        ip=request.client.host if request.client else "127.0.0.1",
        user_agent=request.headers.get("user-agent"),
        ttl_seconds=s.session_ttl_seconds,
    )
    resp = JSONResponse({"authenticated": True, "user": user, "default_key": default_key})
    _set_session_cookie(resp, request, raw_sess)
    return resp


@router.post("/auth/sso-setup")
async def auth_sso_setup(body: SSOSetupIn, request: Request):
    if not is_loopback_request(request):
        verify_admin(request)
    cid = body.client_id.strip()
    if not cid:
        raise HTTPException(400, "Client ID is required")
    save_oidc_config_to_env(
        client_id=cid,
        client_secret=body.client_secret,
        issuer=body.issuer,
        redirect_uri=body.redirect_uri,
    )
    s = get_settings()
    return {
        "ok": True,
        "sso_configured": s.sso_configured,
        "issuer": s.oidc_issuer,
        "client_id": s.oidc_client_id,
        "callback_url": OIDCClient.get().resolve_redirect_uri(request),
    }


@router.get("/auth/me")
async def auth_me(request: Request):
    s = get_settings()
    user = get_current_user_optional(request)
    if not user:
        return {"authenticated": False, "sso_configured": s.sso_configured}
    default_key = ApiKeyManager.get().ensure_default_key(user["id"], name="Default")
    return {
        "authenticated": True,
        "sso_configured": s.sso_configured,
        "user": user,
        "default_key": default_key,
    }


@router.post("/auth/logout")
async def auth_logout_post(request: Request):
    s = get_settings()
    raw = request.cookies.get(s.session_cookie_name)
    rec = get_current_session(request)
    deleted = ConsoleDB.get().delete_session(raw)
    id_token_hint = (deleted or {}).get("id_token")
    auth_provider = ((rec or {}).get("user") or {}).get("auth_provider")

    if auth_provider == "renhe_sso" and s.sso_configured:
        logout_url = await OIDCClient.get().build_logout_url(request, id_token_hint=id_token_hint)
    else:
        logout_url = "/"

    resp = JSONResponse({"ok": True, "logout_url": logout_url})
    resp.delete_cookie(s.session_cookie_name, path="/")
    return resp


@router.get("/auth/logout")
async def auth_logout_get(request: Request):
    s = get_settings()
    raw = request.cookies.get(s.session_cookie_name)
    rec = get_current_session(request)
    deleted = ConsoleDB.get().delete_session(raw)
    id_token_hint = (deleted or {}).get("id_token")
    auth_provider = ((rec or {}).get("user") or {}).get("auth_provider")

    if auth_provider == "renhe_sso" and s.sso_configured:
        logout_url = await OIDCClient.get().build_logout_url(request, id_token_hint=id_token_hint)
    else:
        logout_url = "/"

    resp = RedirectResponse(url=logout_url, status_code=302)
    resp.delete_cookie(s.session_cookie_name, path="/")
    return resp


# ------------------------------------------------------------------ /api/console/* (Authenticated Dashboard)
@router.get("/api/console/overview")
async def console_overview(user: dict[str, Any] = Depends(require_user)):
    km = ApiKeyManager.get()
    default_key = km.ensure_default_key(user["id"], name="Default")
    keys = km.list_keys(user_id=user["id"], active_only=True)
    db = ConsoleDB.get()
    usage = db.query_usage(owner_id=user["id"])
    recent = db.query_requests(owner_id=user["id"], window="30d", limit=5)
    return {
        "user": user,
        "default_key": default_key,
        "keys_count": len(keys),
        "usage_totals": usage["totals"],
        "recent_requests": recent["items"],
    }


@router.get("/api/console/keys")
async def console_list_keys(user: dict[str, Any] = Depends(require_user)):
    km = ApiKeyManager.get()
    km.ensure_default_key(user["id"], name="Default")
    keys = km.list_keys(user_id=user["id"], active_only=True)
    max_qps = max((int(k.get("qps_limit") or 10) for k in keys), default=10)
    return {
        "team": {
            "id": user["team_id"],
            "name": user["team_name"],
            "rate_limit_qps": max_qps,
        },
        "scopes_available": ALL_SCOPES,
        "keys": keys,
    }


@router.post("/api/console/keys")
async def console_create_key(body: ConsoleKeyCreateIn, user: dict[str, Any] = Depends(require_user)):
    qps = max(1, int(body.qps_limit or 10))
    rpm = int(body.rate_limit_rpm) if body.rate_limit_rpm else (qps * 6)
    return ApiKeyManager.get().create_key(
        body.name,
        rate_limit_rpm=rpm,
        qps_limit=qps,
        quota_total=body.quota_total,
        scopes=body.scopes,
        user_id=user["id"],
    )


@router.get("/api/console/keys/{key_id}/reveal")
async def console_reveal_key(key_id: str, user: dict[str, Any] = Depends(require_user)):
    raw = ApiKeyManager.get().reveal_key(key_id, user_id=user["id"])
    if not raw:
        raise HTTPException(404, "Secret key cannot be revealed (legacy unencrypted key — rotate to generate a new secret)")
    return {"id": key_id, "key": raw}


@router.patch("/api/console/keys/{key_id}")
async def console_update_key(key_id: str, body: ConsoleKeyUpdateIn, user: dict[str, Any] = Depends(require_user)):
    updated = ApiKeyManager.get().update_key(
        key_id,
        user_id=user["id"],
        name=body.name,
        rate_limit_rpm=body.rate_limit_rpm,
        qps_limit=body.qps_limit,
        quota_total=body.quota_total,
        scopes=body.scopes,
    )
    if not updated:
        raise HTTPException(404, "API key not found")
    return updated


@router.post("/api/console/keys/{key_id}/rotate")
async def console_rotate_key(key_id: str, user: dict[str, Any] = Depends(require_user)):
    rotated = ApiKeyManager.get().rotate_key(key_id, user_id=user["id"])
    if not rotated:
        raise HTTPException(404, "API key not found")
    return rotated


@router.delete("/api/console/keys/{key_id}")
async def console_delete_key(key_id: str, user: dict[str, Any] = Depends(require_user)):
    ok = ApiKeyManager.get().delete_key(key_id, user_id=user["id"])
    if not ok:
        raise HTTPException(404, "API key not found")
    return {"deleted": True, "id": key_id}


@router.get("/api/console/requests")
async def console_list_requests(
    window: str = "30d",
    endpoint: str = "all",
    source: str = "all",
    status: str = "all",
    search_type: str = "all",
    api_key_id: str = "all",
    q: str | None = None,
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    user: dict[str, Any] = Depends(require_user),
):
    db = ConsoleDB.get()
    res = db.query_requests(
        owner_id=user["id"],
        window=window,
        endpoint=endpoint,
        source=source,
        status=status,
        search_type=search_type,
        api_key_id=api_key_id,
        q=q,
        limit=limit,
        offset=offset,
    )
    keys = ApiKeyManager.get().list_keys(user_id=user["id"], active_only=False)
    return {**res, "api_keys": [{"id": k["id"], "name": k["name"], "prefix": k["prefix"]} for k in keys]}


@router.get("/api/console/requests/{request_id}")
async def console_request_detail(request_id: str, user: dict[str, Any] = Depends(require_user)):
    detail = ConsoleDB.get().get_request_detail(request_id, owner_id=user["id"])
    if not detail:
        raise HTTPException(404, "Request log not found")
    return detail


@router.get("/api/console/usage")
async def console_usage(
    start_date: str | None = None,
    end_date: str | None = None,
    endpoint: str = "all",
    api_key_id: str = "all",
    member_id: str = "all",
    user: dict[str, Any] = Depends(require_user),
):
    db = ConsoleDB.get()
    keys = ApiKeyManager.get().list_keys(user_id=user["id"], active_only=False)
    max_qps = max((int(k.get("qps_limit") or 10) for k in keys if k.get("active")), default=10)
    data = db.query_usage(
        owner_id=user["id"],
        start_date=start_date,
        end_date=end_date,
        endpoint=endpoint,
        api_key_id=api_key_id,
        member_id=member_id,
        default_qps_limit=max_qps,
    )
    return {
        **data,
        "filters": {
            "api_keys": [{"id": k["id"], "name": k["name"]} for k in keys],
            "members": [{"id": user["id"], "name": user["name"] or user["username"]}],
        },
    }


@router.get("/api/console/usage/export")
async def console_usage_export_csv(
    kind: str = "volume",
    start_date: str | None = None,
    end_date: str | None = None,
    endpoint: str = "all",
    api_key_id: str = "all",
    member_id: str = "all",
    user: dict[str, Any] = Depends(require_user),
):
    db = ConsoleDB.get()
    keys = ApiKeyManager.get().list_keys(user_id=user["id"], active_only=False)
    max_qps = max((int(k.get("qps_limit") or 10) for k in keys if k.get("active")), default=10)
    data = db.query_usage(
        owner_id=user["id"],
        start_date=start_date,
        end_date=end_date,
        endpoint=endpoint,
        api_key_id=api_key_id,
        member_id=member_id,
        default_qps_limit=max_qps,
    )
    buf = io.StringIO()
    writer = csv.writer(buf)

    if kind == "rate_limits":
        writer.writerow(["Endpoint", "Limit", "Peak", "Peak_vs_Limit_Pct"])
        for r in data["rate_limits"]:
            writer.writerow([r["endpoint"], r["limit_label"], r["peak"], f"{r['peak_pct']}%"])
    elif kind == "errors":
        writer.writerow(["Date", "Success_Count", "Rate_Limited_429", "Other_Errors"])
        for d in data["daily_series"]:
            writer.writerow([d["date"], d["ok_count"], d["errors_429"], d["errors_other"]])
    elif kind == "spend":
        writer.writerow(["Date", "Total_Spend_USD", "Search_USD", "Contents_USD", "Agent_USD", "Answer_USD", "Visual_USD"])
        for d in data["daily_series"]:
            sp = d["by_endpoint_spend"]
            writer.writerow([d["date"], d["total_spend"], sp["search"], sp["contents"], sp["agent"], sp["answer"], sp["visual"]])
    else:
        writer.writerow(["Date", "Total_Requests", "Search", "Contents", "Agent", "Answer", "Visual", "MCP"])
        for d in data["daily_series"]:
            ep = d["by_endpoint"]
            writer.writerow([d["date"], d["total_requests"], ep["search"], ep["contents"], ep["agent"], ep["answer"], ep["visual"], ep["mcp"]])

    fname = f"wideseek-{kind}-{data['start_date']}-to-{data['end_date']}.csv"
    return Response(
        content=buf.getvalue(),
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@router.get("/api/console/team")
async def console_team_info(request: Request, user: dict[str, Any] = Depends(require_user)):
    s = get_settings()
    db = ConsoleDB.get()
    members = db.list_members(team_id=user["team_id"])
    return {
        "team": {
            "id": user["team_id"],
            "name": user["team_name"],
            "plan": user["plan"],
            "credits_balance": user["credits_balance"],
        },
        "sso": {
            "configured": s.sso_configured,
            "issuer": s.oidc_issuer,
            "client_id": s.oidc_client_id or "",
            "callback_url": OIDCClient.get().resolve_redirect_uri(request),
            "portal_url": "https://sso.rhdata.cn/portal/",
            "docs_url": "https://sso.rhdata.cn/docs/",
        },
        "members": members,
    }


@router.patch("/api/console/team")
async def console_team_update(body: TeamUpdateIn, user: dict[str, Any] = Depends(require_user)):
    updated = ConsoleDB.get().update_user_team(user["id"], team_name=body.team_name)
    return {"user": updated}
