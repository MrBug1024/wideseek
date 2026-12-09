"""W-18: the session cookie Secure flag must not trust a client-controlled header."""

from __future__ import annotations

from starlette.requests import Request
from starlette.responses import Response

from wideseek.api.console import _cookie_is_secure, _set_session_cookie
from wideseek.config import get_settings, reset_settings


def _request(scheme: str = "http", headers: dict[str, str] | None = None) -> Request:
    raw = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in (headers or {}).items()]
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": scheme,
        "path": "/",
        "raw_path": b"/",
        "query_string": b"",
        "headers": raw,
        "server": ("127.0.0.1", 8000),
        "client": ("127.0.0.1", 12345),
        "root_path": "",
    }
    return Request(scope)


def test_spoofed_forwarded_proto_does_not_mark_cookie_secure() -> None:
    req = _request(headers={"x-forwarded-proto": "https"})
    assert get_settings().trust_forwarded_proto is False
    assert _cookie_is_secure(req, trust_forwarded_proto=False) is False


def test_forwarded_proto_is_honoured_only_when_opted_in(monkeypatch) -> None:
    monkeypatch.setenv("WIDESEEK_TRUST_FORWARDED_PROTO", "true")
    reset_settings()
    req = _request(headers={"x-forwarded-proto": "https, http"})
    assert _cookie_is_secure(req, trust_forwarded_proto=get_settings().trust_forwarded_proto) is True


def test_real_tls_scheme_wins_over_header(monkeypatch) -> None:
    monkeypatch.setenv("WIDESEEK_TRUST_FORWARDED_PROTO", "true")
    reset_settings()
    req = _request(scheme="https", headers={"x-forwarded-proto": "http"})
    assert _cookie_is_secure(req, trust_forwarded_proto=True) is True


def test_set_cookie_header_secure_flag(monkeypatch) -> None:
    spoofed = _request(headers={"x-forwarded-proto": "https"})
    resp = Response()
    _set_session_cookie(resp, spoofed, "raw-session")
    assert "Secure" not in resp.headers["set-cookie"]

    monkeypatch.setenv("WIDESEEK_TRUST_FORWARDED_PROTO", "true")
    reset_settings()
    resp2 = Response()
    _set_session_cookie(resp2, spoofed, "raw-session")
    assert "Secure" in resp2.headers["set-cookie"]
