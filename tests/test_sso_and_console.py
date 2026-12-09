"""End-to-end tests for Renhe OIDC SSO (Keycloak 26 PKCE + JWKS RS256),
Exa-style API Keys management, Request History telemetry, and Usage analytics."""
from __future__ import annotations

import base64
import time
from urllib.parse import parse_qs, urlparse

import jwt
from cryptography.hazmat.primitives.asymmetric import rsa
from httpx import ASGITransport, AsyncClient

from wideseek.api.app import app
from wideseek.config import reset_settings
from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse


def _generate_rsa_jwk(kid: str = "renhe-rs256-k1"):
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_nums = priv.public_key().public_numbers()

    def _b64_uint(val: int) -> str:
        length = (val.bit_length() + 7) // 8
        return base64.urlsafe_b64encode(val.to_bytes(length, "big")).rstrip(b"=").decode("ascii")

    jwk_dict = {
        "kty": "RSA",
        "use": "sig",
        "alg": "RS256",
        "kid": kid,
        "n": _b64_uint(pub_nums.n),
        "e": _b64_uint(pub_nums.e),
    }
    return priv, jwk_dict


async def test_renhe_oidc_sso_pkce_jwks_login_and_logout(monkeypatch, respx_mock):
    issuer = "https://sso.rhdata.cn/realms/main"
    client_id = "wideseek-portal-client"
    monkeypatch.setenv("OIDC_ISSUER", issuer)
    monkeypatch.setenv("OIDC_CLIENT_ID", client_id)
    monkeypatch.setenv("OIDC_CLIENT_SECRET", "portal-secret-xyz")
    reset_settings()

    priv_key, jwk_pub = _generate_rsa_jwk()

    respx_mock.get(f"{issuer}/.well-known/openid-configuration").respond(
        200,
        json={
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/protocol/openid-connect/auth",
            "token_endpoint": f"{issuer}/protocol/openid-connect/token",
            "userinfo_endpoint": f"{issuer}/protocol/openid-connect/userinfo",
            "jwks_uri": f"{issuer}/protocol/openid-connect/certs",
            "end_session_endpoint": f"{issuer}/protocol/openid-connect/logout",
        },
    )
    respx_mock.get(f"{issuer}/protocol/openid-connect/certs").respond(200, json={"keys": [jwk_pub]})

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as ac:
        # 1. Start OIDC Authorization Code + PKCE S256 login
        r_login = await ac.get("/auth/login?next=/usage", follow_redirects=False)
        assert r_login.status_code == 302
        loc = r_login.headers["location"]
        assert loc.startswith(f"{issuer}/protocol/openid-connect/auth?")
        q = parse_qs(urlparse(loc).query)
        assert q["client_id"] == [client_id]
        assert q["response_type"] == ["code"]
        assert q["code_challenge_method"] == ["S256"]
        assert len(q["code_challenge"][0]) >= 40
        state = q["state"][0]
        nonce = q["nonce"][0]

        # 2. Mock Keycloak token endpoint returning RS256 ID Token + Access Token (with `azp` & roles)
        now = int(time.time())
        id_token = jwt.encode(
            {
                "iss": issuer,
                "sub": "kc-sub-uuid-001",
                "aud": client_id,
                "exp": now + 300,
                "iat": now,
                "nonce": nonce,
                "preferred_username": "mengtao",
                "name": "Mengtao Yang",
                "email": "mengtao@rhdata.cn",
                "email_verified": True,
            },
            priv_key,
            algorithm="RS256",
            headers={"kid": jwk_pub["kid"]},
        )
        # Note: per sso.rhdata.cn/docs/, Keycloak Access Token `aud` is "account" while client_id is in `azp`
        access_token = jwt.encode(
            {
                "iss": issuer,
                "sub": "kc-sub-uuid-001",
                "aud": "account",
                "azp": client_id,
                "exp": now + 300,
                "iat": now,
                "resource_access": {client_id: {"roles": ["developer", "search-admin"]}},
            },
            priv_key,
            algorithm="RS256",
            headers={"kid": jwk_pub["kid"]},
        )

        respx_mock.post(f"{issuer}/protocol/openid-connect/token").respond(
            200,
            json={
                "access_token": access_token,
                "id_token": id_token,
                "refresh_token": "rt-mock-123",
                "token_type": "Bearer",
                "expires_in": 300,
            },
        )

        # 3. Complete OIDC callback
        r_cb = await ac.get(f"/auth/callback?code=authz-code-999&state={state}", follow_redirects=False)
        assert r_cb.status_code == 302
        assert r_cb.headers["location"] == "/usage"
        assert "wideseek_session" in r_cb.cookies
        ac.cookies.update(r_cb.cookies)

        # 4. Verify authenticated session & primary identity anchored on `sub`
        r_me = await ac.get("/auth/me")
        assert r_me.status_code == 200
        me = r_me.json()
        assert me["authenticated"] is True
        assert me["user"]["sub"] == "kc-sub-uuid-001"
        assert me["user"]["email"] == "mengtao@rhdata.cn"
        assert "search-admin" in me["user"]["roles"]
        assert me["default_key"]["prefix"].startswith("wsk_")

        # 5. Verify OIDC End-Session logout includes `id_token_hint` & `post_logout_redirect_uri`
        r_out = await ac.post("/auth/logout")
        assert r_out.status_code == 200
        logout_url = r_out.json()["logout_url"]
        assert logout_url.startswith(f"{issuer}/protocol/openid-connect/logout?")
        lq = parse_qs(urlparse(logout_url).query)
        assert lq["id_token_hint"] == [id_token]
        assert lq["post_logout_redirect_uri"] == ["http://127.0.0.1:8000/"]


async def test_console_keys_telemetry_requests_and_usage(monkeypatch):
    monkeypatch.setenv("WIDESEEK_AUTH_REQUIRED", "true")
    # Dev login is opt-in since W-02; this test drives the loopback dev-login flow on purpose.
    monkeypatch.setenv("WIDESEEK_DEV_LOGIN_ENABLED", "true")
    reset_settings()

    async def fake_search(self, req):
        return SearchResponse(
            request_id="req_test_search_01",
            query=req.query,
            results=[
                {"title": "vLLM Docs", "url": "https://docs.vllm.ai", "snippet": "PagedAttention", "score": 0.96},
                {"title": "SGLang Repo", "url": "https://github.com/sgl-project/sglang", "snippet": "RadixAttention", "score": 0.94},
            ],
            search_type=req.mode,
            latency_ms=42,
            providers_used=["searxng:google"],
            total_candidates=10,
            deduped_count=3,
        )

    monkeypatch.setattr(Orchestrator, "search", fake_search)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as ac:
        # 1. Sign in via loopback dev login
        r_dev = await ac.post("/auth/dev-login", json={"name": "Alice", "email": "alice@rhdata.cn"})
        assert r_dev.status_code == 200
        ac.cookies.update(r_dev.cookies)

        # 2. Playground calls succeed with session cookie even when WIDESEEK_AUTH_REQUIRED=true
        r_pg = await ac.post(
            "/v1/search",
            headers={"X-WideSeek-Source": "playground"},
            json={"query": "vLLM vs SGLang", "type": "auto", "numResults": 5},
        )
        assert r_pg.status_code == 200

        # 3. Create, reveal, edit, rotate, and rate-limit an API key
        r_create = await ac.post("/api/console/keys", json={"name": "prod-bot", "qpsLimit": 5, "quotaTotal": 1})
        assert r_create.status_code == 200
        k_obj = r_create.json()
        kid = k_obj["id"]
        raw_k1 = k_obj["key"]

        r_rev = await ac.get(f"/api/console/keys/{kid}/reveal")
        assert r_rev.status_code == 200 and r_rev.json()["key"] == raw_k1

        r_edit = await ac.patch(f"/api/console/keys/{kid}", json={"name": "prod-bot-v2", "qpsLimit": 12})
        assert r_edit.status_code == 200 and r_edit.json()["name"] == "prod-bot-v2" and r_edit.json()["qps_limit"] == 12

        r_rot = await ac.post(f"/api/console/keys/{kid}/rotate")
        assert r_rot.status_code == 200
        raw_k2 = r_rot.json()["key"]
        assert raw_k2 != raw_k1

        # External API call #1 succeeds; call #2 hits quota=1 -> 429 Rate limited
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://127.0.0.1:8000") as ext:
            r_ok = await ext.post("/v1/search", headers={"x-api-key": raw_k2}, json={"query": "first api query", "type": "deep"})
            r_429 = await ext.post("/v1/search", headers={"x-api-key": raw_k2}, json={"query": "second quota exceeded", "type": "auto"})
            assert r_ok.status_code == 200
            assert r_429.status_code == 429

        # 4. Verify Request History & Detail Drawer API
        r_hist = await ac.get("/api/console/requests?window=24h")
        assert r_hist.status_code == 200
        items = r_hist.json()["items"]
        assert len(items) >= 3
        statuses = {it["status_code"] for it in items}
        assert 200 in statuses and 429 in statuses

        first_rid = items[0]["request_id"]
        r_det = await ac.get(f"/api/console/requests/{first_rid}")
        assert r_det.status_code == 200
        assert r_det.json()["request_payload"] is not None

        # 5. Verify Usage Analytics & CSV Export
        r_usg = await ac.get("/api/console/usage")
        assert r_usg.status_code == 200
        usg = r_usg.json()
        assert usg["totals"]["requests"] >= 3
        assert usg["totals"]["rate_limited_429"] >= 1
        assert any(ep["key"] == "search" and ep["volume"] >= 3 for ep in usg["breakdown"]["by_endpoint"])

        r_csv = await ac.get("/api/console/usage/export?kind=volume")
        assert r_csv.status_code == 200 and "Total_Requests" in r_csv.text

        # 6. Verify SPA HTML entry routes & confirm FastAPI Swagger/OpenAPI is strictly disabled
        for spa_path in (
            "/",
            "/login",
            "/docs",
            "/docs/search",
            "/docs/mcp",
            "/home",
            "/playground/search",
            "/usage",
            "/request-history",
            "/api-keys",
        ):
            r_html = await ac.get(spa_path)
            assert r_html.status_code == 200 and "text/html" in r_html.headers["content-type"]
            assert "swagger-ui" not in r_html.text.lower()

        # W-20: the OpenAPI schema is public (SDK contract); ReDoc lives under /api/*,
        # so the bare /redoc path stays absent.
        r_schema = await ac.get("/openapi.json")
        assert r_schema.status_code == 200
        assert r_schema.json()["info"]["title"] == "WideSeek"
        r_redoc = await ac.get("/redoc")
        assert r_redoc.status_code == 404
