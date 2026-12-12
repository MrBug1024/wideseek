"""Async page fetcher with concurrency limits, size limits and optional robots.txt respect."""
from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from urllib import robotparser
from urllib.parse import urljoin, urlsplit
from weakref import WeakValueDictionary

from ..cache import cache_get, cache_set
from ..config import get_settings
from ..http import get_client
from ..net_guard import BlockedURLError, ensure_public_url, safe_get
from ..utils import sha1_hex

log = logging.getLogger("wideseek.fetcher")
_roster: dict[str, tuple[float, robotparser.RobotFileParser]] = {}
_roster_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
_RobotTTL = 3600 * 6


@dataclass
class FetchedPage:
    url: str
    final_url: str = ""
    status: int = 0
    content_type: str = ""
    body: bytes = b""
    elapsed: float = 0.0
    error: str | None = None
    headers: dict = field(default_factory=dict)
    from_cache: bool = False

    @property
    def ok(self) -> bool:
        return self.error is None and 200 <= self.status < 300 and bool(self.body)

    def text(self) -> str:
        if not self.body:
            return ""
        ctype = self.content_type.lower()
        m = re.search(r"charset=([\w\-]+)", ctype)
        enc = (m.group(1) if m else "") or "utf-8"
        try:
            return self.body.decode(enc, errors="ignore")
        except LookupError:
            return self.body.decode("utf-8", errors="ignore")

    @property
    def is_pdf(self) -> bool:
        return self.body[:5] == b"%PDF-" or "pdf" in self.content_type.lower()

    @property
    def is_html(self) -> bool:
        ct = self.content_type.lower()
        return any(x in ct for x in ("text/html", "application/xhtml", "text/plain", "application/xml", "text/xml")) or (not ct and self.body[:1] == b"<")


async def _allowed_by_robots(url: str, ua: str) -> bool:
    s = get_settings()
    if not s.respect_robots:
        return True
    parts = urlsplit(url)
    origin = f"{parts.scheme}://{parts.netloc}"
    now = time.time()
    cached = _roster.get(origin)
    if cached and now - cached[0] < _RobotTTL:
        rp = cached[1]
    else:
        # Coalesce requests to one origin while unrelated hosts use their own deadline.
        async with _roster_locks.setdefault(origin, asyncio.Lock()):
            cached = _roster.get(origin)
            if cached and now - cached[0] < _RobotTTL:
                rp = cached[1]
            else:
                rp = robotparser.RobotFileParser()
                try:
                    client = await get_client()
                    r = await safe_get(
                        client, urljoin(origin, "/robots.txt"), timeout=4.0, headers={"User-Agent": ua}, first_hop_validated=True
                    )
                    if r.status_code == 200:
                        rp.parse(r.text.splitlines())
                    else:
                        rp.parse([])
                except Exception:
                    rp.parse([])
                _roster[origin] = (now, rp)
    try:
        return rp.can_fetch(ua, url)
    except Exception:
        return True


async def fetch_many(urls: list[str], *, concurrency: int | None = None, timeout: float | None = None, respect_robots: bool | None = None) -> list[FetchedPage]:
    sem = asyncio.Semaphore(concurrency or get_settings().fetch_concurrency)
    tasks = [fetch_one(u, sem=sem, timeout=timeout, respect_robots=respect_robots) for u in urls]
    return await asyncio.gather(*tasks)


async def fetch_one(url: str, *, sem: asyncio.Semaphore | None = None, timeout: float | None = None, respect_robots: bool | None = None, use_cache: bool = True, follow_redirects: bool = True) -> FetchedPage:
    s = get_settings()
    # SSRF guard: validate before the cache is consulted so a stale/poisoned entry can never
    # be the only thing standing between a caller and an internal page.
    try:
        await ensure_public_url(url)
    except BlockedURLError as e:
        log.info("blocked fetch %s: %s", url, e)
        return FetchedPage(url=url, error=f"blocked: {e}"[:200])
    key = ("page:" if follow_redirects else "single-hop:") + sha1_hex(url)
    if use_cache:
        hit = cache_get(key)
        if hit is not None:
            fp = FetchedPage(**hit)
            fp.from_cache = True
            return fp
    if respect_robots is None:
        respect_robots = s.respect_robots
    if respect_robots:
        ok = await _allowed_by_robots(url, s.fetch_user_agent)
        if not ok:
            log.debug("robots.txt disallows %s", url)
            return FetchedPage(url=url, error="robots_disallow")
    client = await get_client()
    t0 = time.time()
    fp = FetchedPage(url=url)
    try:
        if sem:
            async with sem:
                r = await safe_get(client, url, timeout=timeout or s.fetch_timeout, first_hop_validated=True, follow_redirects=follow_redirects)
        else:
            r = await safe_get(client, url, timeout=timeout or s.fetch_timeout, first_hop_validated=True, follow_redirects=follow_redirects)
        fp.status = r.status_code
        fp.final_url = str(r.url)
        fp.headers = dict(r.headers)
        fp.content_type = r.headers.get("content-type", "")
        body = r.content
        if len(body) > s.fetch_max_bytes:
            body = body[: s.fetch_max_bytes]
        fp.body = body
    except BlockedURLError as e:
        fp.error = f"blocked: {e}"[:200]
    except Exception as e:  # noqa: BLE001
        fp.error = f"{type(e).__name__}: {e}"[:200]
    fp.elapsed = time.time() - t0
    if fp.ok and use_cache:
        cache_set(key, fp.__dict__, s.cache_ttl_page)
    return fp


_SPA_HINT_RE = re.compile(
    r'(<div\s+id=["\'](?:root|app|__next|__nuxt)["\']|__NEXT_DATA__|__NUXT__|window\.__INITIAL_STATE__|enable javascript)',
    re.I,
)
_CHALLENGE_GUARD_RE = re.compile(
    r"(captcha|turnstile|cf-challenge|challenge-platform|verify you are human|are you a robot|recaptcha|hcaptcha|geetest|aliyun_waf|wappass\.baidu|__ac_nonce|acrawler|_\$jsvmprt|sec_verify|slider-verify)",
    re.I,
)


def _find_local_browser() -> str | None:
    import os
    import shutil

    for candidate in (
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("msedge"),
    ):
        if candidate and os.path.exists(candidate):
            return candidate
    return None


def looks_like_spa_shell(html: str) -> bool:
    """Return True if HTML is a benign client-rendered JS SPA shell (and NOT an anti-bot/CAPTCHA page)."""
    if not html or _CHALLENGE_GUARD_RE.search(html):
        return False
    return bool(_SPA_HINT_RE.search(html))


async def fetch_rendered_dom(url: str, *, timeout: float = 12.0) -> FetchedPage | None:
    """Render a public JS-SPA webpage using local headless Chrome/Edge (--dump-dom).

    Strictly limited to normal public JS-rendered pages; never solves or bypasses challenges/CAPTCHAs.
    """
    try:
        await ensure_public_url(url)
    except BlockedURLError as e:
        log.info("blocked headless render %s: %s", url, e)
        return None
    s = get_settings()
    if s.respect_robots and not await _allowed_by_robots(url, s.fetch_user_agent):
        log.debug("robots.txt disallows headless render %s", url)
        return None
    browser = _find_local_browser()
    if not browser:
        return None
    t0 = time.time()
    try:
        proc = await asyncio.create_subprocess_exec(
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--disable-extensions",
            "--disable-background-networking",
            "--virtual-time-budget=3500",
            "--dump-dom",
            url,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except TimeoutError:
            proc.kill()
            return None
        if not stdout or len(stdout) < 300:
            return None
        html_preview = stdout[:12000].decode("utf-8", errors="ignore")
        if _CHALLENGE_GUARD_RE.search(html_preview):
            return None
        return FetchedPage(
            url=url,
            final_url=url,
            status=200,
            content_type="text/html; charset=utf-8",
            body=stdout[: get_settings().fetch_max_bytes],
            elapsed=time.time() - t0,
        )
    except Exception as e:  # noqa: BLE001
        log.debug("headless SPA render skipped for %s: %s", url, e)
        return None
