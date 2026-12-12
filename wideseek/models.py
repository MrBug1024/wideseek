"""Query and result models shared across providers, retrieval and indexing."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import urlsplit

from .media import merge_media
from .taxonomy import CATEGORIES as CATEGORIES
from .taxonomy import CATEGORY_ALIASES as CATEGORY_ALIASES
from .taxonomy import CATEGORY_META as CATEGORY_META
from .taxonomy import normalize_category as normalize_category
from .utils import normalize_url


# These routes identify typed resources in external protocols. A matching host alone
# does not identify the type of a resource and is never evidence of its quality.
def guess_category(url: str, title: str = "", snippet: str = "", is_pdf: bool = False) -> str:
    from .lexicon import infer_topic, topic_scores

    parts = urlsplit(normalize_url(url))
    host, path = (parts.hostname or "").lower(), parts.path.lower()
    segments = path.strip("/").split("/")
    if is_pdf or path.endswith(".pdf"):
        return "pdf"
    if host == "arxiv.org" and re.fullmatch(r"/(?:abs|pdf|html)/[\w.\-/]+", path):
        return "research paper"
    if host == "github.com" and len(segments) >= 2:
        return "github"
    if host == "linkedin.com" or host.endswith(".linkedin.com"):
        route = {"in": "people", "pub": "people", "jobs": "jobs", "company": "company"}.get(segments[0])
        if route and len(segments) >= 2:
            return route
    if host == "x.com" and len(segments) >= 3 and segments[1] == "status" and segments[2].isdigit():
        return "social"
    if host == "clinicaltrials.gov" and re.fullmatch(r"/study/nct\d+", path):
        return "medical"
    if host == "sec.gov" and path.startswith("/ixviewer/"):
        return "finance"
    if host == "patents.google.com" and path.startswith("/patent/"):
        return "patent"
    # A document can have a different subject from its publisher or directory.
    topic = infer_topic(f"{title} {snippet[:400]}") if title or snippet else None
    if topic:
        return topic
    labels = host.split(".")
    if "edu" in labels[-2:]:
        return "education"
    if "gov" in labels[-2:]:
        return "government"
    # Weak fallback for sparse records: the nearest section, then the subdomain.
    # Ignore query parameters and anchor fragments, which the caller controls.
    for component in segments[-2:-1] + labels[:-2]:
        for word in re.findall(r"[^\W_]+", component):
            section = infer_topic(word)
            if section:
                return section
            # Singular section names can be sparse in the reference corpus. Use
            # inflection only when both forms independently support the same label.
            if word.isascii() and word.isalpha():
                plural = infer_topic(word + "s")
                scores = topic_scores(word) if plural else ()
                if scores and scores[0][0] == plural:
                    return scores[0][0]
    return "general"


def source_engine(source: str) -> str:
    """Independent index behind a ranked list, including SearXNG transports and query variants."""
    return source.partition("@")[0].removeprefix("searxng:")


@dataclass
class SearchHit:
    url: str
    title: str = ""
    snippet: str = ""
    source: str = ""  # provider id, e.g. "searxng:bing", "arxiv", "neural"
    score: float = 0.0
    rank: int = 0
    published_date: date | None = None
    category: str | None = None
    lang: str | None = None
    author: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    highlights: list[str] | None = None
    media: dict[str, list[dict[str, Any]]] | None = None  # images / videos / audios / files
    links: dict[str, list[dict[str, Any]]] | None = None  # citations (external) / subpages (internal)
    outline: list[dict[str, Any]] | None = None           # heading hierarchy
    subpages: list[dict[str, Any]] | None = None          # crawled subpage contents when requested
    # filled by fusion
    sources: list[str] = field(default_factory=list)
    fused_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0
    from_cache: bool = False
    indexed: bool = False

    @property
    def norm_url(self) -> str:
        return normalize_url(self.url)

    def merge(self, other: SearchHit) -> None:
        """Merge duplicate hits (same normalised URL) coming from different providers."""
        if not self.title and other.title:
            self.title = other.title
        if other.snippet and other.snippet != self.snippet and self.norm_url == other.norm_url:
            excerpts = dict.fromkeys([self.snippet, *(self.extra.get("_provider_excerpts") or ()), other.snippet])
            self.extra["_provider_excerpts"] = [line[:1200] for line in excerpts if line][:8]
        if len(other.snippet) > len(self.snippet):
            self.snippet = other.snippet
        if not self.published_date and other.published_date:
            self.published_date = other.published_date
        if not self.author and other.author:
            self.author = other.author
        if not self.lang and other.lang:
            self.lang = other.lang
        if (not self.category or self.category == "general") and other.category:
            self.category = other.category
        # Keep the body and its provenance together. A successful read of this exact
        # page takes priority over provider text for the same result.
        other_origin = other.extra.get("_read_url")
        prefer_read = other_origin == self.url and self.extra.get("_read_url") != self.url
        if other.text and (not self.text or prefer_read):
            self.text = other.text
            if other_origin:
                self.extra["_read_url"] = other_origin
            else:
                self.extra.pop("_read_url", None)
        if other.media and self.norm_url == other.norm_url:
            self.media = merge_media(self.media or {}, other.media)
        if not self.links and other.links:
            self.links = other.links
        if not self.outline and other.outline:
            self.outline = other.outline
        if self.score < other.score:
            self.score = other.score
        self.extra.update({k: v for k, v in other.extra.items() if k != "_read_url" and k not in self.extra})


@dataclass
class ParsedQuery:
    original: str
    search_query: str
    neural_queries: list[str] = field(default_factory=list)
    category: str | None = None
    explicit_category: bool = False  # True when caller explicitly filtered by category
    lang: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    include_domains: list[str] = field(default_factory=list)
    exclude_domains: list[str] = field(default_factory=list)
    verticals: list[str] = field(default_factory=list)
    intent: str = "web"  # web | academic | code | news | qa | company | people | jobs | finance | legal | medical | images
    core_entities: list[str] = field(default_factory=list)
    is_site_query: bool = False
    want_repos: bool = False
    used_llm: bool = False
    # First-pass input to the web index, before model rewrites or keyword extraction.
    # Follow-up searches supply their own search_query and leave this unset.
    literal_web_query: str | None = None
