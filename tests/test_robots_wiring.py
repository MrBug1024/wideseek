"""W-07: ``respect_robots`` must be wired from settings into every fetch path.

The audit found every API call site forcing ``respect_robots=False`` while the config default
was ``True``, so robots.txt was never consulted. These tests pin the wiring:

* ``fetch_one`` / ``fetch_many`` honour the setting when the caller does not override it;
* the rendered-DOM fallback checks robots before launching a browser;
* the orchestrator enrichment path no longer forces ``False``;
* a parsed robots.txt is enforced and cached per origin.
"""
from __future__ import annotations

import pytest

from wideseek.config import get_settings, reset_settings
from wideseek.extraction import fetcher


@pytest.fixture
def robots_on(monkeypatch):
    monkeypatch.setenv("WIDESEEK_RESPECT_ROBOTS", "true")
    reset_settings()
    fetcher._roster.clear()
    yield
    fetcher._roster.clear()
    reset_settings()


class _Resp:
    status_code = 200
    url = "https://example.com/x"
    headers = {"content-type": "text/html; charset=utf-8"}
    content = b"<html><body>hello</body></html>"

    @property
    def text(self) -> str:
        return self.content.decode()


async def test_fetch_one_disallows_under_config(monkeypatch, robots_on):
    async def deny(url: str, ua: str) -> bool:
        return False

    async def no_network(*args, **kwargs):
        raise AssertionError("network must not be touched when robots.txt disallows")

    monkeypatch.setattr(fetcher, "_allowed_by_robots", deny)
    monkeypatch.setattr(fetcher, "safe_get", no_network)
    page = await fetcher.fetch_one("https://example.com/private")
    assert page.error == "robots_disallow"


async def test_fetch_one_allows_when_disabled(monkeypatch):
    called: list[str] = []

    async def deny(url: str, ua: str) -> bool:
        called.append(url)
        return False

    async def fake_safe_get(*args, **kwargs):
        return _Resp()

    monkeypatch.setattr(fetcher, "_allowed_by_robots", deny)
    monkeypatch.setattr(fetcher, "safe_get", fake_safe_get)
    page = await fetcher.fetch_one("https://example.com/x")
    assert page.ok
    assert called == []


async def test_fetch_many_default_uses_config(monkeypatch, robots_on):
    async def deny(url: str, ua: str) -> bool:
        return False

    monkeypatch.setattr(fetcher, "_allowed_by_robots", deny)
    pages = await fetcher.fetch_many(["https://example.com/a", "https://example.com/b"])
    assert [p.error for p in pages] == ["robots_disallow", "robots_disallow"]


async def test_rendered_dom_checks_robots(monkeypatch, robots_on):
    async def deny(url: str, ua: str) -> bool:
        return False

    monkeypatch.setattr(fetcher, "_allowed_by_robots", deny)
    monkeypatch.setattr(fetcher, "_find_local_browser", lambda: "must-not-launch")
    assert await fetcher.fetch_rendered_dom("https://example.com/spa") is None


async def test_enrich_no_longer_forces_false(monkeypatch, robots_on):
    from wideseek.retrieval import orchestrator

    seen: dict = {}

    async def fake_fetch_many(urls, **kwargs):
        seen.update(kwargs)
        return []

    monkeypatch.setattr(orchestrator, "fetch_many", fake_fetch_many)
    repo = orchestrator.Orchestrator.__new__(orchestrator.Orchestrator)
    await orchestrator.Orchestrator._enrich(repo, [])
    assert seen.get("respect_robots") is None


async def test_parsed_robots_are_enforced_and_cached(monkeypatch, robots_on):
    calls: list[str] = []

    async def fake_safe_get(client, url, **kwargs):
        calls.append(url)
        r = _Resp()
        r.content = b"User-agent: *\nDisallow: /private\n"
        return r

    async def fake_client():
        return object()

    monkeypatch.setattr(fetcher, "safe_get", fake_safe_get)
    monkeypatch.setattr(fetcher, "get_client", fake_client)
    ua = get_settings().fetch_user_agent
    assert await fetcher._allowed_by_robots("https://example.com/private/page", ua) is False
    assert await fetcher._allowed_by_robots("https://example.com/public", ua) is True
    # second call served from the per-origin cache
    assert calls == ["https://example.com/robots.txt"]
