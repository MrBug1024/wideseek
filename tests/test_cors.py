"""W-12: CORS must never combine wildcard origins with credentials."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from wideseek.api.app import create_app
from wideseek.config import Settings, reset_settings


def _preflight(client: TestClient, origin: str):
    return client.options(
        "/v1/search",
        headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
    )


def test_default_sends_no_cors_headers():
    r = _preflight(TestClient(create_app()), "https://evil.example")
    assert "access-control-allow-origin" not in r.headers


def test_whitelisted_origins_get_credentials(monkeypatch):
    monkeypatch.setenv(
        "WIDESEEK_CORS_ALLOW_ORIGINS",
        "https://app.example.com, https://admin.example.com",
    )
    reset_settings()
    client = TestClient(create_app())

    allowed = _preflight(client, "https://app.example.com")
    assert allowed.headers["access-control-allow-origin"] == "https://app.example.com"
    assert allowed.headers["access-control-allow-credentials"] == "true"

    denied = _preflight(client, "https://evil.example")
    assert "access-control-allow-origin" not in denied.headers


def test_wildcard_mode_never_grants_credentials(monkeypatch):
    monkeypatch.setenv("WIDESEEK_CORS_ALLOW_ALL", "true")
    reset_settings()
    r = _preflight(TestClient(create_app()), "https://anything.example")
    assert r.headers["access-control-allow-origin"] == "*"
    assert r.headers.get("access-control-allow-credentials") in (None, "false")


def test_wildcard_and_whitelist_are_mutually_exclusive(monkeypatch):
    monkeypatch.setenv("WIDESEEK_CORS_ALLOW_ALL", "true")
    monkeypatch.setenv("WIDESEEK_CORS_ALLOW_ORIGINS", "https://app.example.com")
    reset_settings()
    with pytest.raises(ValidationError):
        Settings()
