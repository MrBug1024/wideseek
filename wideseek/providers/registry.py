"""Provider registry: 100% zero-cost global + domestic multi-source routing."""
from __future__ import annotations

import re

from ..config import get_settings
from ..models import ParsedQuery
from .arxiv import ArxivProvider
from .base import SearchProvider
from .deep_sources import (
    ArchiveOrgProvider,
    CrossRefProvider,
    GithubIssuesProvider,
    JuejinProvider,
    PackageRegistryProvider,
)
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
from .wechat import WechatArticlesProvider
from .wikipedia import WikipediaProvider

# These publisher indexes supplement the web only for an explicit source scope.
_PUBLISHER_INDEXES = {WechatArticlesProvider.name: WechatArticlesProvider}
PUBLISHER_SCOPE_HELP = ", ".join(f"{p.label}: {p.publisher}" for p in _PUBLISHER_INDEXES.values())

# Domain-to-provider map for fast scoped routing when include_domains is set
_DOMAIN_PROVIDER_MAP: list[tuple[str, str]] = [
    ("github.com", "github"),
    ("arxiv.org", "arxiv"),
    ("semanticscholar.org", "semantic_scholar"),
    ("openalex.org", "openalex"),
    ("doi.org", "crossref"),
    ("huggingface.co", "huggingface"),
    ("pubmed.ncbi.nlm.nih.gov", "pubmed"),
    ("ncbi.nlm.nih.gov", "pubmed"),
    ("stackoverflow.com", "stackoverflow"),
    ("stackexchange.com", "stackoverflow"),
    ("wikipedia.org", "wikipedia"),
    ("juejin.cn", "juejin"),
    ("csdn.net", "csdn"),
    ("v2ex.com", "v2ex"),
    ("pypi.org", "packages"),
    ("npmjs.com", "packages"),
    ("crates.io", "packages"),
    ("archive.org", "archive_org"),
    ("news.ycombinator.com", "hackernews"),
    ("commons.wikimedia.org", "wikimedia_images"),
]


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
        elif name in _PUBLISHER_INDEXES:
            if not s.providers.get("searxng") or not s.searxng_enabled:
                return None
            p = _PUBLISHER_INDEXES[name](s.searxng_url, min(s.provider_timeout, s.searxng_timeout))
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
        elif name == "juejin":
            p = JuejinProvider(min(s.provider_timeout, 4.5))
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
            p = ArxivProvider(min(s.provider_timeout + 1.5, 6.5))
        elif name == "github":
            p = GithubProvider(s.github_token, min(s.provider_timeout, 5.0))
        elif name == "github_issues":
            p = GithubIssuesProvider(s.github_token, min(s.provider_timeout, 4.8))
        elif name == "packages":
            p = PackageRegistryProvider(min(s.provider_timeout, 4.2))
        elif name == "crossref":
            p = CrossRefProvider(getattr(s, "contact_email", None), min(s.provider_timeout, 4.8))
        elif name == "archive_org":
            p = ArchiveOrgProvider(min(s.provider_timeout, 4.8))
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
        """Smart intent-driven multi-source routing: broad coverage across RELEVANT sources,
        zero blind shotgunning of unrelated verticals."""
        s = get_settings()
        out: list[SearchProvider] = []
        from ..lexicon import topic_scores

        profile = dict(topic_scores(pq.search_query))
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", pq.search_query or ""))

        # 1. Domain-scoped fast path: only dispatch providers that can serve the requested domains
        if pq.include_domains:
            wanted_domains = {"searxng", "neural"}
            wanted_domains.update(name for name, index in _PUBLISHER_INDEXES.items() if index.in_scope(pq))
            doms = [d.lower().removeprefix("www.") for d in pq.include_domains]
            for d in doms:
                direct = {name for suffix, name in _DOMAIN_PROVIDER_MAP
                          if (d == suffix or d.endswith("." + suffix)) and s.providers.get(name)}
                wanted_domains.update(direct)
                if not direct:
                    if has_cjk:
                        wanted_domains.add("toutiao")
                    if SeznamProvider.query_for(pq):
                        wanted_domains.add(SeznamProvider.name)
            for name in s.providers:
                if name in wanted_domains:
                    p = self._build(name)
                    if p:
                        out.append(p)
            return out

        # General web indexes are complementary even for a strongly inferred
        # topic. An academic work or public profile can live on any web host.
        wanted = {"searxng", "neural"}
        if has_cjk:
            wanted.add("toutiao")
        if s.providers.get(SeznamProvider.name) and SeznamProvider.query_for(pq):
            wanted.add(SeznamProvider.name)

        # 3. Targeted news routing: ONLY when news/freshness/event signals are present
        wants_news = (
            pq.intent in ("news", "finance")
            or pq.category in ("news", "finance")
            or "news" in (pq.verticals or [])
            or pq.start_date is not None
        )
        if wants_news and pq.category not in ("research paper", "documentation", "image"):
            wanted.add("google_news")

        # 4. Intent-driven vertical expansion (including deep vertical registries)
        verticals = set(pq.verticals or [])
        if "academic" in verticals or pq.category in ("research paper", "patent"):
            wanted.update({"arxiv", "semantic_scholar", "openalex", "crossref"})

        if "code" in verticals or pq.category == "github":
            if pq.want_repos or pq.category == "github" or pq.intent == "code":
                wanted.add("github")
            wanted.add("stackoverflow")
            wanted.update({"packages", "github_issues"})
            if profile.get("provider:huggingface", 0) > max((v for k, v in profile.items() if not k.startswith("provider:")), default=0):
                wanted.add("huggingface")
            if has_cjk and pq.category != "github":
                wanted.update({"juejin", "csdn"})

        if "docs" in verticals or pq.category == "documentation":
            wanted.add("stackoverflow")
            if pq.want_repos:
                wanted.add("github")
            if has_cjk:
                wanted.add("juejin")

        if pq.category == "pdf":
            wanted.add("archive_org")

        if "social" in verticals or pq.category == "social":
            if not has_cjk or pq.intent not in ("people", "company", "jobs", "images", "legal", "government", "travel"):
                wanted.add("hackernews")
            if has_cjk:
                wanted.add("v2ex")

        if "images" in verticals or pq.category == "image":
            wanted.update({"so360_images", "wikimedia_images"})

        if "medical" in verticals or pq.category == "medical":
            wanted.add("pubmed")

        if "dataset" in verticals or pq.category == "dataset":
            wanted.update({"huggingface", "arxiv"})

        if "encyclopedia" in verticals or pq.category == "encyclopedia":
            wanted.add("wikipedia")
        elif (
            pq.category in ("general", None)
            and pq.intent in ("web", "people", "company", "education")
            and len(pq.search_query or "") <= 42
            and not has_cjk
        ):
            wanted.add("wikipedia")

        if not pq.want_repos and "code" in verticals and pq.category != "github":
            wanted.discard("github")

        for name in s.providers:
            if name in wanted:
                p = self._build(name)
                if p:
                    out.append(p)
        return out

    def scoped_or_technical_fallback(self, pq: ParsedQuery) -> SearchProvider | None:
        """Complement a failed mixed-script lookup without delaying healthy first-pass results."""
        if re.search(r"[\u4e00-\u9fff]", pq.search_query) and SeznamProvider.query_for(pq):
            return self._build(SeznamProvider.name)
        return None

    def describe(self) -> list[dict]:
        return [p.describe() for p in self.all()]
