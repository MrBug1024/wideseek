"""Shared test fixtures: isolated settings/cache dirs so tests never touch real .env or data."""
from __future__ import annotations

import pytest
from pydantic_settings import SettingsConfigDict

import wideseek.config as cfg_mod
from wideseek.config import Settings, reset_settings


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    # Prevent unit tests from reading the developer's live .env file
    monkeypatch.setattr(
        Settings,
        "model_config",
        SettingsConfigDict(env_prefix="WIDESEEK_", env_file=None, extra="ignore"),
    )
    monkeypatch.setenv("WIDESEEK_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("WIDESEEK_CACHE_DIR", str(tmp_path / "data" / "cache"))
    monkeypatch.setenv("WIDESEEK_QDRANT_PATH", str(tmp_path / "data" / "qdrant"))
    for k in (
        "WIDESEEK_API_KEY",
        "WIDESEEK_BASE_URL",
        "WIDESEEK_MODEL_CATALOG_URL",
        "WIDESEEK_LLM_API_KEY",
        "WIDESEEK_LLM_BASE_URL",
        "WIDESEEK_LLM_MODEL",
        "WIDESEEK_EMBEDDING_MODEL",
        "WIDESEEK_RERANKER_MODEL",
        "WIDESEEK_QDRANT_URL",
        "WIDESEEK_AUTH_REQUIRED",
        "WIDESEEK_DEV_LOGIN_ENABLED",
        "WIDESEEK_RESPECT_ROBOTS",
        "WIDESEEK_ADMIN_KEY",
        "WIDESEEK_CLIENT_API_KEYS",
        "WIDESEEK_CORS_ALLOW_ORIGINS",
        "WIDESEEK_CORS_ALLOW_ALL",
        "OIDC_ISSUER",
        "OIDC_CLIENT_ID",
        "OIDC_CLIENT_SECRET",
        "OIDC_REDIRECT_URI",
        "WIDESEEK_OIDC_ISSUER",
        "WIDESEEK_OIDC_CLIENT_ID",
        "WIDESEEK_OIDC_CLIENT_SECRET",
    ):
        monkeypatch.delenv(k, raising=False)
    reset_settings()
    # Legacy API tests exercise the keyless loopback flow; the secure default (auth required,
    # dev login off) is asserted explicitly in tests/test_security_defaults.py.
    monkeypatch.setenv("WIDESEEK_AUTH_REQUIRED", "false")
    # Unit tests use mocked transports: do not fan out real robots.txt probes. The wiring itself
    # (config -> fetch paths) is asserted in tests/test_robots_wiring.py.
    monkeypatch.setenv("WIDESEEK_RESPECT_ROBOTS", "false")
    s = cfg_mod.get_settings()
    s.ensure_dirs()
    yield s
    reset_settings()


@pytest.fixture(autouse=True)
def no_http_cache(monkeypatch):
    """Tests must not read/write the real disk cache."""
    import wideseek.cache as cache_mod

    monkeypatch.setattr(cache_mod, "cache_get", lambda key: None)
    monkeypatch.setattr(cache_mod, "cache_set", lambda key, value, ttl: None)
    yield


@pytest.fixture(autouse=True)
def public_dns(monkeypatch):
    """Mocked hosts (respx) usually do not resolve; default every hostname to a public IP.

    SSRF tests override ``resolve_host_ips`` themselves to simulate private answers.
    """
    import wideseek.net_guard as net_guard

    async def _fake_resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _fake_resolve)
    yield
