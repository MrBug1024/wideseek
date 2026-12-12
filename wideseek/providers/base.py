"""Provider interface: anything that can turn a parsed query into ranked SearchHits."""
from __future__ import annotations

import abc
import logging
import re
import time

from ..models import ParsedQuery, SearchHit
from ..utils import detect_lang, parse_date

log = logging.getLogger("wideseek.providers")


def _is_english_letter(ch: str) -> bool:
    return ch.isascii() and ch.isalpha()


def to_iso_date(s: str | None):
    if not s:
        return None
    # strip RFC 2822 style like 'Mon, 02 Dec 2026 01:00:00 GMT'
    try:
        from email.utils import parsedate_to_datetime

        dt = parsedate_to_datetime(s)
        return dt.date()
    except Exception:
        log.debug("RFC 2822 date parse failed; falling back", exc_info=True)
    return parse_date(s)


class SearchProvider(abc.ABC):
    """Base class of all search sources.

    A provider is *cheap to call* (one or two HTTP requests), returns a ranked
    list of :class:`SearchHit` and never raises on network errors (it returns []).
    """

    name: str = "base"
    vertical: str = "web"  # web | academic | code | social | neural
    #: minimum seconds between two calls (politeness for free APIs)
    min_interval: float = 0.0
    _last_call: float = 0.0

    def throttle(self) -> None:
        if self.min_interval and self._last_call:
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                time.sleep(wait)
        self._last_call = time.monotonic()

    async def throttle_async(self) -> None:
        import asyncio

        if self.min_interval and self._last_call:
            wait = self.min_interval - (time.monotonic() - self._last_call)
            if wait > 0:
                await asyncio.sleep(wait)
        self._last_call = time.monotonic()

    @abc.abstractmethod
    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        ...

    async def search_page(self, pq: ParsedQuery, limit: int, pageno: int) -> list[SearchHit]:
        """Unpaged sources reuse their ranked list. Paged sources override this method."""
        return await self.search(pq, limit)

    def manual_search_link(self, pq: ParsedQuery) -> dict[str, str] | None:
        """Optional interactive search page for an explicitly requested publisher."""
        return None

    async def health(self) -> bool:
        return True

    def describe(self) -> dict:
        return {"name": self.name, "vertical": self.vertical}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def mk_hit(
        *,
        url: str,
        provider: str,
        rank: int,
        title: str = "",
        snippet: str = "",
        score: float = 0.0,
        published: str | None = None,
        category: str | None = None,
        author: str | None = None,
        extra: dict | None = None,
    ) -> SearchHit:
        from ..models import guess_category

        title = re.sub(r"\s+", " ", title or "").strip()
        snippet = re.sub(r"\s+", " ", snippet or "").strip()
        if not category:
            category = guess_category(url, title, snippet)
        return SearchHit(
            url=url,
            title=title,
            snippet=snippet,
            source=provider,
            score=score,
            rank=rank,
            published_date=to_iso_date(published),
            category=category,
            lang=detect_lang(title + " " + snippet) if (title or snippet) else None,
            author=author,
            extra=extra or {},
        )
