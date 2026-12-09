"""W-17: no vendor-specific defaults should leak into a fork."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi import HTTPException

import wideseek.sso as sso_mod
from wideseek.api.console import DevLoginIn
from wideseek.config import Settings, reset_settings
from wideseek.sso import OIDCClient, save_oidc_config_to_env


def _empty_oidc_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("WIDESEEK_OIDC_ISSUER", "OIDC_ISSUER"):
        monkeypatch.setenv(name, "")
    reset_settings()


def test_oidc_issuer_defaults_to_empty(monkeypatch):
    monkeypatch.delenv("WIDESEEK_OIDC_ISSUER", raising=False)
    monkeypatch.delenv("OIDC_ISSUER", raising=False)
    settings = Settings(_env_file=None)
    assert settings.oidc_issuer == ""
    assert settings.sso_configured is False


@pytest.mark.asyncio
async def test_discover_without_issuer_reports_config_error(monkeypatch):
    _empty_oidc_env(monkeypatch)
    with pytest.raises(HTTPException) as exc:
        await OIDCClient().discover()
    assert exc.value.status_code == 503
    assert "WIDESEEK_OIDC_ISSUER" in str(exc.value.detail)


def test_save_oidc_config_requires_issuer(monkeypatch, tmp_path):
    _empty_oidc_env(monkeypatch)
    monkeypatch.setattr(sso_mod, "PROJECT_ROOT", tmp_path)
    with pytest.raises(ValueError):
        save_oidc_config_to_env(client_id="cid")


def test_dev_login_default_email_is_neutral():
    assert DevLoginIn().email == "dev@localhost"


def test_env_example_has_no_vendor_domain():
    env_example = Path(__file__).resolve().parents[1] / ".env.example"
    assert "rhdata.cn" not in env_example.read_text("utf-8")
