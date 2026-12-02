"""Provider registry: 100% zero-cost global + domestic multi-source routing."""
from __future__ import annotations

import re

from ..config import get_settings
from ..models import ParsedQuery
from .arxiv import ArxivProvider
from .base import SearchProvider
from .github import GithubProvider
from .global_free import (
    HuggingFaceProvider,
    PubMedProvider,
    SeznamProvider,
    V2exProvider,
    WikimediaImagesProvider,
)
from .hackernews import HackerNewsProvider
from .images import So360ImageProvider
from .neural import NeuralProvider
from .scholar import OpenAlexProvider, SemanticScholarProvider
from .searxng import SearxngProvider
from .tech import CsdnProvider, GoogleNewsProvider, StackExchangeProvider
from .toutiao import ToutiaoProvider
from .wikipedia import WikipediaProvider


class Registry:
    _inst: Registry | None = None

    def __init__(self):
        self._providers: dict[str, SearchProvider] = {}

    @classmethod
    def get(cls) -> Registry:
        if cls._inst is None:
            cls._inst = Registry()
        return cls._inst

    def _build(self, name: str) -> SearchProvider | None:
        s = get_settings()
        if not s.providers.get(name, False):
            return None
        if name in self._providers:
            return self._providers[name]
        p: SearchProvider | None = None
        if name == "searxng":
            p = SearxngProvider(s.searxng_url, s.searxng_categories, s.searxng_timeout, s.searxng_page_size)
        elif name == "toutiao":
            p = ToutiaoProvider(s.provider_timeout)
        elif name == "seznam":
            p = SeznamProvider(s.provider_timeout)
        elif name == "so360_images":
            p = So360ImageProvider(s.provider_timeout)
        elif name == "wikimedia_images":
            p = WikimediaImagesProvider(s.provider_timeout)
        elif name == "wikipedia":
            p = WikipediaProvider(min(s.provider_timeout, 6.0))
        elif name == "stackoverflow":
            p = StackExchangeProvider(s.provider_timeout)
        elif name == "csdn":
            p = CsdnProvider(s.provider_timeout)
        elif name == "v2ex":
            p = V2exProvider(s.provider_timeout)
        elif name == "huggingface":
            p = HuggingFaceProvider(s.provider_timeout)
        elif name == "pubmed":
            p = PubMedProvider(s.provider_timeout)
        elif name == "google_news":
            p = GoogleNewsProvider(s.provider_timeout)
        elif name == "arxiv":
            p = ArxivProvider()
        elif name == "github":
            p = GithubProvider(s.github_token)
        elif name == "hackernews":
            p = HackerNewsProvider()
        elif name == "semantic_scholar":
            p = SemanticScholarProvider(s.semantic_scholar_api_key)
        elif name == "openalex":
            p = OpenAlexProvider(getattr(s, "contact_email", None))
        elif name == "neural":
            p = NeuralProvider()
        if p is not None:
            self._providers[name] = p
        return p

    def all(self) -> list[SearchProvider]:
        s = get_settings()
        out = []
        for name in s.providers:
            p = self._build(name)
            if p:
                out.append(p)
        return out

    def for_query(self, pq: ParsedQuery) -> list[SearchProvider]:
        """Broad unrestricted global + domestic multi-source routing."""
        s = get_settings()
        out: list[SearchProvider] = []
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", pq.search_query))

        # Always-on broad web + global/domestic index + news + local neural index
        always = {"searxng", "neural", "google_news"}
        if has_cjk:
            always.add("toutiao")
        else:
            always.add("seznam")

        vertical_map = {
            "academic": ["arxiv", "semantic_scholar", "openalex"],
            "code": ["github", "stackoverflow", "csdn", "huggingface"],
            "docs": ["csdn", "stackoverflow"],
            "social": ["hackernews", "v2ex"],
            "news": ["google_news"],
            "images": ["so360_images", "wikimedia_images"],
            "medical": ["pubmed"],
            "dataset": ["huggingface"],
            "encyclopedia": ["wikipedia"],
        }
        wanted = set(always)
        for v in pq.verticals:
            wanted.update(vertical_map.get(v, []))
        if pq.category == "image":
            wanted.update({"so360_images", "wikimedia_images"})
        elif pq.category == "dataset":
            wanted.add("huggingface")
        elif pq.category == "medical":
            wanted.add("pubmed")
        elif pq.category == "encyclopedia":
            wanted.add("wikipedia")
        elif pq.category in ("general", None) and len(pq.search_query) <= 50:
            if pq.intent not in ("jobs", "images"):
                wanted.add("wikipedia")
        if not pq.want_repos and "code" in pq.verticals:
            wanted.discard("github")
        if "hackernews" in wanted and has_cjk:
            if pq.intent in ("people", "company", "jobs", "images", "legal", "government", "travel"):
                wanted.discard("hackernews")

        for name in s.providers:
            if name in wanted:
                p = self._build(name)
                if p:
                    out.append(p)
        return out

    def describe(self) -> list[dict]:
        return [p.describe() for p in self.all()]
