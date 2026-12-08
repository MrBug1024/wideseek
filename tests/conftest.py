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
        "WIDESEEK_ADMIN_KEY",
        "WIDESEEK_CLIENT_API_KEYS",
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
