"""Renhe Internal OIDC SSO Integration (Keycloak 26 — https://sso.rhdata.cn/docs/).

Implements:
- OIDC Discovery & JWKS caching (`/.well-known/openid-configuration`, `/protocol/openid-connect/certs`)
- Authorization Code Flow + PKCE (`S256`) + `state` + `nonce` (compatible with both Confidential & Public clients)
- Cryptographic RS256/ES256 ID Token & Access Token verification (handling Keycloak `azp` & `resource_access` roles)
- Primary identity strictly anchored on OIDC `sub` (never `email`)
- OIDC End-Session logout with `id_token_hint` and `post_logout_redirect_uri`
"""
from __future__ import annotations

import base64
import hashlib
import logging
import os
import secrets
import threading
import time
from typing import Any
from urllib.parse import urlencode

import jwt
from fastapi import HTTPException, Request

from .config import PROJECT_ROOT, get_settings, reset_settings
from .db import ConsoleDB
from .http import get_client

log = logging.getLogger("wideseek.sso")

ALLOWED_ALGS = ["RS256", "RS384", "RS512", "ES256", "ES384"]


def _b64url_sha256(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def request_origin(request: Request) -> str:
    proto = (request.headers.get("x-forwarded-proto") or request.url.scheme or "http").split(",")[0].strip()
    host = (
        request.headers.get("x-forwarded-host")
        or request.headers.get("host")
        or request.url.netloc
        or "127.0.0.1:8000"
    ).split(",")[0].strip()
    return f"{proto}://{host}"


def is_loopback_request(request: Request) -> bool:
    """True only when the transport peer is itself loopback.

    ``X-Forwarded-For`` is deliberately ignored: behind a reverse proxy the peer is the proxy
    (usually 127.0.0.1), so honouring a client-controlled header would let any proxied caller
    reach loopback-only endpoints (admin takeover via /auth/dev-login). If loopback-only routes
    must be reached through a proxy, run uvicorn with ``--proxy-headers --forwarded-allow-ips=<proxy-ip>``
    so that uvicorn rewrites ``request.client`` from trusted headers; do not trust XFF here.
    """
    client_host = (request.client.host if request.client else "") or ""
    return client_host in ("127.0.0.1", "::1", "localhost", "testclient")


def sanitize_next_path(next_path: str | None) -> str:
    if not next_path:
        return "/home"
    p = next_path.strip()
    if not p.startswith("/") or p.startswith("//") or "://" in p:
        return "/home"
    return p


class OIDCClient:
    _inst: OIDCClient | None = None
    _lock = threading.Lock()

    def __init__(self) -> None:
        self._meta_cache: dict[str, Any] | None = None
        self._meta_ts: float = 0.0
        self._jwks_cache: dict[str, Any] = {}
        self._jwks_ts: float = 0.0

    @classmethod
    def get(cls) -> OIDCClient:
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = OIDCClient()
        return cls._inst

    def _fallback_endpoints(self, issuer: str) -> dict[str, Any]:
        base = issuer.rstrip("/")
        return {
            "issuer": base,
            "authorization_endpoint": f"{base}/protocol/openid-connect/auth",
            "token_endpoint": f"{base}/protocol/openid-connect/token",
            "userinfo_endpoint": f"{base}/protocol/openid-connect/userinfo",
            "jwks_uri": f"{base}/protocol/openid-connect/certs",
            "end_session_endpoint": f"{base}/protocol/openid-connect/logout",
        }

    async def discover(self, force: bool = False) -> dict[str, Any]:
        s = get_settings()
        issuer = (s.oidc_issuer or "").strip().rstrip("/")
        if not issuer:
            raise HTTPException(
                status_code=503,
                detail="OIDC SSO is not configured; set WIDESEEK_OIDC_ISSUER to your Keycloak-compatible realm URL",
            )
        now = time.time()
        if not force and self._meta_cache and (now - self._meta_ts) < 3600 and self._meta_cache.get("issuer") == issuer:
            return self._meta_cache

        fallback = self._fallback_endpoints(issuer)
        try:
            http = await get_client()
            resp = await http.get(f"{issuer}/.well-known/openid-configuration", timeout=8.0)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("authorization_endpoint"):
                    merged = {**fallback, **data}
                    self._meta_cache = merged
                    self._meta_ts = now
                    return merged
        except Exception as e:
            log.warning("OIDC discovery fallback used for %s: %s", issuer, e)

        self._meta_cache = fallback
        self._meta_ts = now
        return fallback

    async def get_signing_key(self, token: str) -> Any:
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as e:
            raise HTTPException(401, f"Malformed JWT header: {e}") from e

        kid = header.get("kid")
        now = time.time()
        if kid and kid in self._jwks_cache and (now - self._jwks_ts) < 900:
            return self._jwks_cache[kid]

        meta = await self.discover()
        jwks_uri = meta["jwks_uri"]
        try:
            http = await get_client()
            resp = await http.get(jwks_uri, timeout=8.0)
            resp.raise_for_status()
            jwks_data = resp.json()
        except Exception as e:
            raise HTTPException(502, f"Failed to fetch SSO JWKS keys from {jwks_uri}: {e}") from e

        keys_by_kid: dict[str, Any] = {}
        first_key = None
        for kdict in jwks_data.get("keys") or []:
            if not isinstance(kdict, dict):
                continue
            try:
                py_jwk = jwt.PyJWK.from_dict(kdict)
                if first_key is None:
                    first_key = py_jwk.key
                if kdict.get("kid"):
                    keys_by_kid[kdict["kid"]] = py_jwk.key
            except Exception:
                log.warning("skipping an invalid SSO signing key", exc_info=True)

        if not keys_by_kid and first_key is None:
            raise HTTPException(502, "No valid signing keys found in SSO JWKS document")

        self._jwks_cache = keys_by_kid
        self._jwks_ts = now
        if kid and kid in keys_by_kid:
            return keys_by_kid[kid]
        if first_key is not None and not kid:
            return first_key
        raise HTTPException(401, f"Unknown JWT signing key id (kid={kid})")

    def resolve_redirect_uri(self, request: Request) -> str:
        s = get_settings()
        if s.oidc_redirect_uri:
            return s.oidc_redirect_uri.strip()
        return f"{request_origin(request)}/auth/callback"

    def resolve_post_logout_uri(self, request: Request) -> str:
        s = get_settings()
        if s.oidc_post_logout_redirect_uri:
            return s.oidc_post_logout_redirect_uri.strip()
        return f"{request_origin(request)}/"

    async def build_authorize_url(self, request: Request, next_path: str | None = None) -> str:
        s = get_settings()
        if not s.sso_configured or not s.oidc_client_id:
            raise HTTPException(412, "OIDC_CLIENT_ID is not configured yet")

        meta = await self.discover()
        state = secrets.token_urlsafe(32)
        nonce = secrets.token_urlsafe(24)
        code_verifier = secrets.token_urlsafe(48)
        code_challenge = _b64url_sha256(code_verifier)
        redirect_uri = self.resolve_redirect_uri(request)

        ConsoleDB.get().save_oidc_state(
            state=state,
            nonce=nonce,
            code_verifier=code_verifier,
            redirect_uri=redirect_uri,
            next_path=sanitize_next_path(next_path),
        )

        params = {
            "client_id": s.oidc_client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": s.oidc_scopes or "openid profile email",
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        return f"{meta['authorization_endpoint']}?{urlencode(params)}"

    async def exchange_and_verify(self, *, code: str, state: str) -> dict[str, Any]:
        s = get_settings()
        if not s.sso_configured or not s.oidc_client_id:
            raise HTTPException(412, "OIDC_CLIENT_ID is not configured")

        st_rec = ConsoleDB.get().consume_oidc_state(state)
        if not st_rec:
            raise HTTPException(400, "Invalid or expired SSO login state. Please initiate sign-in again.")

        meta = await self.discover()
        form: dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": st_rec["redirect_uri"],
            "client_id": s.oidc_client_id,
            "code_verifier": st_rec["code_verifier"],
        }
        if s.oidc_client_secret:
            form["client_secret"] = s.oidc_client_secret

        http = await get_client()
        try:
            tok_resp = await http.post(
                meta["token_endpoint"],
                data=form,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=12.0,
            )
        except Exception as e:
            raise HTTPException(502, f"SSO token endpoint unreachable: {e}") from e

        if tok_resp.status_code != 200:
            err_detail = tok_resp.text[:300]
            try:
                ej = tok_resp.json()
                err_detail = ej.get("error_description") or ej.get("error") or err_detail
            except Exception:
                log.debug("SSO error body was not JSON", exc_info=True)
            raise HTTPException(401, f"SSO token exchange failed: {err_detail}")

        tokens = tok_resp.json()
        id_token = tokens.get("id_token")
        access_token = tokens.get("access_token")
        refresh_token = tokens.get("refresh_token")
        if not id_token:
            raise HTTPException(401, "SSO response did not include an OIDC id_token (ensure 'openid' scope)")

        # 1. Cryptographically verify ID Token via JWKS, issuer, audience == client_id, exp, and nonce
        pub_key = await self.get_signing_key(id_token)
        expected_issuer = (meta.get("issuer") or s.oidc_issuer).rstrip("/")
        try:
            id_claims = jwt.decode(
                id_token,
                key=pub_key,
                algorithms=ALLOWED_ALGS,
                audience=s.oidc_client_id,
                issuer=expected_issuer,
                leeway=60,
            )
        except jwt.PyJWTError as e:
            raise HTTPException(401, f"ID Token signature/claim verification failed: {e}") from e

        if id_claims.get("nonce") and id_claims.get("nonce") != st_rec["nonce"]:
            raise HTTPException(401, "ID Token nonce mismatch")

        # 2. Extract roles from Access Token (per sso.rhdata.cn/docs/, Keycloak puts client_id in `azp`, not `aud`)
        roles: list[str] = []
        if access_token:
            try:
                at_key = await self.get_signing_key(access_token)
                at_claims = jwt.decode(
                    access_token,
                    key=at_key,
                    algorithms=ALLOWED_ALGS,
                    issuer=expected_issuer,
                    options={"verify_aud": False},
                    leeway=60,
                )
                azp = at_claims.get("azp")
                if azp and azp != s.oidc_client_id:
                    raise HTTPException(401, f"Access Token authorized party mismatch (azp={azp})")
                res_acc = at_claims.get("resource_access") or {}
                client_roles = (res_acc.get(s.oidc_client_id) or {}).get("roles") or []
                if isinstance(client_roles, list):
                    roles.extend(str(r) for r in client_roles)
            except HTTPException:
                raise
            except Exception as e:
                log.debug("Access token role inspection skipped: %s", e)

        # 3. Enrich claims from /userinfo if profile/email fields weren't embedded in id_token
        claims = dict(id_claims)
        if access_token and (not claims.get("email") or not claims.get("name")):
            try:
                ui_resp = await http.get(
                    meta["userinfo_endpoint"],
                    headers={"Authorization": f"Bearer {access_token}"},
                    timeout=6.0,
                )
                if ui_resp.status_code == 200:
                    ui_data = ui_resp.json()
                    if isinstance(ui_data, dict) and ui_data.get("sub") == claims.get("sub"):
                        for k in ("email", "email_verified", "preferred_username", "name", "given_name", "family_name"):
                            if not claims.get(k) and ui_data.get(k) is not None:
                                claims[k] = ui_data[k]
            except Exception as e:
                log.debug("UserInfo enrichment skipped: %s", e)

        sub = (claims.get("sub") or "").strip()
        if not sub:
            raise HTTPException(401, "Verified ID Token is missing required 'sub' claim")

        full_name = claims.get("name") or " ".join(
            x for x in (claims.get("given_name"), claims.get("family_name")) if x
        ).strip()

        return {
            "sub": sub,
            "username": claims.get("preferred_username") or None,
            "name": full_name or claims.get("preferred_username") or None,
            "email": claims.get("email") or None,
            "email_verified": bool(claims.get("email_verified")),
            "roles": roles,
            "id_token": id_token,
            "refresh_token": refresh_token,
            "next_path": st_rec.get("next_path") or "/home",
        }

    async def build_logout_url(self, request: Request, *, id_token_hint: str | None = None) -> str:
        s = get_settings()
        post_logout = self.resolve_post_logout_uri(request)
        if not s.sso_configured or not s.oidc_client_id:
            return post_logout
        meta = await self.discover()
        end_ep = meta.get("end_session_endpoint")
        if not end_ep:
            return post_logout
        params: dict[str, str] = {"post_logout_redirect_uri": post_logout}
        if id_token_hint:
            params["id_token_hint"] = id_token_hint
        else:
            params["client_id"] = s.oidc_client_id
        return f"{end_ep}?{urlencode(params)}"


def get_current_session(request: Request) -> dict[str, Any] | None:
    s = get_settings()
    raw = request.cookies.get(s.session_cookie_name)
    if not raw:
        auth = request.headers.get("authorization") or ""
        if auth.lower().startswith("bearer wss_"):
            raw = auth[7:].strip()
    if not raw:
        return None
    return ConsoleDB.get().get_session_and_user(raw)


def get_current_user_optional(request: Request) -> dict[str, Any] | None:
    rec = get_current_session(request)
    return rec["user"] if rec else None


def require_user(request: Request) -> dict[str, Any]:
    user = get_current_user_optional(request)
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required. Please sign in via Renhe SSO.")
    return user


def save_oidc_config_to_env(
    *,
    client_id: str,
    client_secret: str | None = None,
    issuer: str | None = None,
    redirect_uri: str | None = None,
) -> None:
    """Persist OIDC credentials into project `.env` and hot-reload Settings (restricted to loopback/admin)."""
    env_path = PROJECT_ROOT / ".env"
    issuer_value = (issuer or get_settings().oidc_issuer or "").strip().rstrip("/")
    if not issuer_value:
        raise ValueError("OIDC issuer is required (pass issuer= or set WIDESEEK_OIDC_ISSUER)")
    updates: dict[str, str] = {
        "OIDC_ISSUER": issuer_value,
        "OIDC_CLIENT_ID": client_id.strip(),
    }
    if client_secret is not None:
        updates["OIDC_CLIENT_SECRET"] = client_secret.strip()
    if redirect_uri is not None and redirect_uri.strip():
        updates["OIDC_REDIRECT_URI"] = redirect_uri.strip()

    lines: list[str] = []
    if env_path.exists():
        lines = env_path.read_text("utf-8").splitlines()

    seen: set[str] = set()
    new_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            new_lines.append(line)
            continue
        k = stripped.split("=", 1)[0].strip()
        if k in updates:
            val = updates[k]
            if val:
                new_lines.append(f"{k}={val}")
            seen.add(k)
        else:
            new_lines.append(line)

    missing = [k for k, v in updates.items() if k not in seen and v]
    if missing:
        if new_lines and new_lines[-1].strip():
            new_lines.append("")
        new_lines.append("# OIDC SSO configuration (Keycloak-compatible)")
        for k in missing:
            new_lines.append(f"{k}={updates[k]}")

    env_path.write_text("\n".join(new_lines) + "\n", "utf-8")
    for k, v in updates.items():
        if v:
            os.environ[k] = v
        else:
            os.environ.pop(k, None)
    reset_settings()
