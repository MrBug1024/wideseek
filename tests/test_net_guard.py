"""SSRF guard (W-01) regression tests: static checks, DNS answers, redirect hops, gateways."""
from __future__ import annotations

import ipaddress

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

import wideseek.net_guard as net_guard
from wideseek.api.app import app
from wideseek.config import get_settings
from wideseek.extraction.fetcher import fetch_one
from wideseek.indexing.discovery import rss_urls, sitemap_urls
from wideseek.net_guard import BlockedURLError, check_url_static, ensure_public_url, safe_get

PRIVATE_URLS = [
    "http://127.0.0.1/",
    "http://127.0.0.1:8020/stats",
    "http://10.0.0.1/",
    "http://172.16.0.1/",
    "http://192.168.1.1/",
    "http://169.254.169.254/latest/meta-data/",
    "http://0.0.0.0/",
    "http://[::1]/",
    "http://[fe80::1]/",
    "http://[::ffff:127.0.0.1]/",
    "http://localhost/",
    "http://localhost.localdomain/",
    "http://metadata.google.internal/computeMetadata/v1/",
    "http://service.localhost/",
    "http://printer.local/",
    "file:///etc/passwd",
    "ftp://example.com/",
    "gopher://127.0.0.1:6379/_INFO",
    "data:text/html,<h1>x</h1>",
    "http://user@example.com/",
    "http://user:secret@example.com/",
    "http://example.com@127.0.0.1/",
    "https://example.com:8080/",
    "https://example.com:0/",
    "http:///no-host",
    "",
]

PUBLIC_URLS = [
    "https://example.com/",
    "http://example.com:80/path?q=1#frag",
    "https://example.com:443/",
    "https://example.com./trailing-dot",
]


@pytest.mark.parametrize("url", PRIVATE_URLS)
def test_static_check_rejects_internal_or_unsupported_urls(url):
    with pytest.raises(BlockedURLError):
        check_url_static(url)


@pytest.mark.parametrize("url", PUBLIC_URLS)
def test_static_check_allows_public_urls(url):
    assert check_url_static(url) == url.strip()


async def test_loopback_is_rejected_by_ensure_public_url():
    with pytest.raises(BlockedURLError):
        await ensure_public_url("http://127.0.0.1/")


async def test_hostname_resolving_to_private_address_is_rejected(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        return ["10.1.2.3"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    with pytest.raises(BlockedURLError):
        await ensure_public_url("https://search.corp.example/")


async def test_hostname_resolving_to_cloud_metadata_is_rejected(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        return ["169.254.169.254"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    with pytest.raises(BlockedURLError):
        await ensure_public_url("http://metadata-proxy.example/latest/meta-data/")


async def test_mixed_dns_answers_are_rejected_when_any_is_private(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        return ["93.184.216.34", "127.0.0.1"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    with pytest.raises(BlockedURLError):
        await ensure_public_url("https://rebind.example/")


async def test_unresolvable_host_is_rejected(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        raise OSError("Name or service not known")

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    with pytest.raises(BlockedURLError):
        await ensure_public_url("https://does-not-exist.example/")


async def test_public_hostname_passes():
    assert await ensure_public_url("https://example.com/a") == "https://example.com/a"


async def test_intranet_opt_out_allows_private_targets(monkeypatch):
    monkeypatch.setattr(get_settings(), "fetch_allow_private_hosts", True)
    assert await ensure_public_url("http://127.0.0.1:8080/admin") == "http://127.0.0.1:8080/admin"


async def test_fake_ip_dns_range_is_blocked_by_default(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        return ["198.18.5.179"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    with pytest.raises(BlockedURLError):
        await ensure_public_url("https://example.com/")


async def test_fake_ip_dns_range_allowed_when_configured(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        return ["198.18.5.179"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    monkeypatch.setattr(get_settings(), "fetch_trusted_resolver_cidrs", ["198.18.0.0/15"])
    assert await ensure_public_url("https://example.com/") == "https://example.com/"


def test_trusted_resolver_ranges_never_cover_private_peers():
    networks = (ipaddress.ip_network("198.18.0.0/15"),)
    assert net_guard.is_trusted_resolver_ip("198.18.5.179", networks)
    assert not net_guard.is_trusted_resolver_ip("10.0.0.1", networks)
    assert not net_guard.is_trusted_resolver_ip("127.0.0.1", networks)


def _mock_client(handler) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


async def test_safe_get_follows_public_relative_redirect():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        if str(request.url) == "https://public.example/a":
            return httpx.Response(301, headers={"location": "/b"})
        return httpx.Response(200, text="ok")

    client = _mock_client(handler)
    try:
        resp = await safe_get(client, "https://public.example/a", timeout=5.0)
    finally:
        await client.aclose()
    assert resp.status_code == 200
    assert str(resp.url) == "https://public.example/b"
    assert len(seen) == 2


async def test_safe_get_blocks_redirect_to_loopback():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(302, headers={"location": "http://127.0.0.1/stats"})

    client = _mock_client(handler)
    try:
        with pytest.raises(BlockedURLError):
            await safe_get(client, "https://public.example/", timeout=5.0)
    finally:
        await client.aclose()
    assert calls == ["https://public.example/"]  # the internal hop was never requested


async def test_safe_get_blocks_redirect_to_private_ip():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"location": "http://10.0.0.7:9200/_cluster/health"})

    client = _mock_client(handler)
    try:
        with pytest.raises(BlockedURLError):
            await safe_get(client, "https://public.example/", timeout=5.0)
    finally:
        await client.aclose()


async def test_safe_get_stops_redirect_loops():
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(302, headers={"location": "/next"})

    client = _mock_client(handler)
    try:
        with pytest.raises(BlockedURLError):
            await safe_get(client, "https://public.example/", timeout=5.0)
    finally:
        await client.aclose()
    assert len(calls) == net_guard.MAX_REDIRECTS + 1


class _FakeStream:
    def get_extra_info(self, name, default=None):
        return ("10.0.0.7", 443) if name == "server_addr" else default


async def test_safe_get_rejects_connection_whose_peer_is_private():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="ok", extensions={"network_stream": _FakeStream()})

    client = _mock_client(handler)
    try:
        with pytest.raises(BlockedURLError):
            await safe_get(client, "https://public.example/", timeout=5.0)
    finally:
        await client.aclose()


async def test_fetch_one_blocks_loopback_before_any_request():
    page = await fetch_one("http://127.0.0.1:8020/stats")
    assert not page.ok
    assert page.error and page.error.startswith("blocked:")


async def test_fetch_one_blocks_hostname_resolving_to_metadata(monkeypatch):
    async def _resolve(host: str, port: int) -> list[str]:
        return ["169.254.169.254"]

    monkeypatch.setattr(net_guard, "resolve_host_ips", _resolve)
    page = await fetch_one("http://metadata.example/latest/meta-data/")
    assert not page.ok
    assert page.error and page.error.startswith("blocked:")


async def test_drilldown_endpoint_rejects_private_url():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/drilldown", json={"url": "http://169.254.169.254/latest/meta-data/"})
    assert r.status_code == 400
    assert "blocked" in r.json()["detail"]


async def test_contents_endpoint_reports_blocked_url():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/contents", json={"urls": ["http://127.0.0.1:8020/stats"], "text": True})
    assert r.status_code == 200
    body = r.json()
    assert [s["status"] for s in body["statuses"]] == ["error"]
    assert body["statuses"][0]["id"] == "http://127.0.0.1:8020/stats"
    assert "blocked" in body["statuses"][0]["error"]
    assert "blocked" in body["results"][0]["error"]


async def test_sitemap_and_rss_gateways_reject_private_targets():
    with pytest.raises(BlockedURLError):
        await sitemap_urls("http://127.0.0.1:8020")
    with pytest.raises(BlockedURLError):
        await rss_urls("http://169.254.169.254/feed.xml")
