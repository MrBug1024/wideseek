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
from .wikipedia import WikipediaProvider

_NEWS_SIGNAL_RE = re.compile(
    r"(最新|新闻|头条|资讯|发布|上市|财报|融资|评测|实测|宣布|事件|动态|热点|今日|今天|本周|刚刚|昨天|曝光|回应|"
    r"\b(news|latest|breaking|announced|announce|release|released|launch|launched|update|today|yesterday|this week|2025|2026)\b)",
    re.I,
)
_AI_ML_SIGNAL_RE = re.compile(
    r"(大模型|语言模型|多模态|模型权重|微调|量化|数据集|推理引擎|推理框架|向量|嵌入|扩散模型|"
    r"\b(llm|model|models|weights|checkpoint|transformer|diffusion|lora|gguf|vllm|sglang|qwen|llama|deepseek|"
    r"mistral|gemma|huggingface|hf|embedding|rerank|dataset|benchmark|bert|clip|whisper|pytorch)\b)",
    re.I,
)
_ZH_DEBUG_TUTORIAL_RE = re.compile(r"(报错|异常|错误|解决|教程|入门|配置|安装|怎么用|使用方法|踩坑|实战|示例)")
_NON_WIKI_QUERY_RE = re.compile(
    r"(报错|异常|怎么解决|如何安装|配置|招聘|求职|薪资|价格|多少钱|照片|头像|最新消息|评测|"
    r"有限公司|有限责任公司|股份有限公司|工商|企查查|天眼查|爱企查|法定代表人|注册资本|统一社会信用代码|"
    r"\b(error|exception|traceback|install|fix|debug|hiring|job|salary|price|photo|tutorial|vs|co\.?\s*ltd)\b|https?://)",
    re.I,
)
_PINYIN_CN_CORP_RE = re.compile(
    r"\b(?:co\.?\s*ltd|limited)\b.*\b(?:guiyang|guizhou|beijing|shanghai|shenzhen|guangzhou|hangzhou|chengdu|chongqing)\b|"
    r"\b(?:guiyang|guizhou|beijing|shanghai|shenzhen|guangzhou|hangzhou|chengdu|chongqing)\b.*\b(?:co\.?\s*ltd|commercial management|office commercial)\b",
    re.I,
)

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
        q_full = f"{pq.original or ''} {pq.search_query or ''}"
        has_cjk = bool(re.search(r"[\u4e00-\u9fff]", pq.search_query or ""))

        # 1. Domain-scoped fast path: only dispatch providers that can serve the requested domains
        if pq.include_domains:
            wanted_domains = {"searxng", "neural"}
            doms = [d.lower().removeprefix("www.") for d in pq.include_domains]
            matched_direct = False
            for d in doms:
                for suffix, pname in _DOMAIN_PROVIDER_MAP:
                    if d == suffix or d.endswith("." + suffix):
                        wanted_domains.add(pname)
                        matched_direct = True
            # Include toutiao only for CJK queries on non-English-only specialty domains
            if has_cjk and not matched_direct:
                wanted_domains.add("toutiao")
            for name in s.providers:
                if name in wanted_domains:
                    p = self._build(name)
                    if p:
                        out.append(p)
            return out

        # 2. Smart open-web backbone (never blindly hit unrelated regional/news engines)
        wanted: set[str] = {"searxng", "neural"}
        is_pure_specialty = pq.intent in ("academic", "medical", "dataset") or pq.category in (
            "research paper",
            "medical",
            "dataset",
        )
        if has_cjk:
            # Domestic Chinese web index for CJK queries (skip on pure academic/medical/dataset/official-docs)
            if not is_pure_specialty and pq.category != "documentation":
                wanted.add("toutiao")
        else:
            # Global English web complement (skip on pure academic/medical/image-only or transliterated Chinese SME names)
            if not is_pure_specialty and pq.category != "image" and not _PINYIN_CN_CORP_RE.search(q_full):
                wanted.add("seznam")

        # 3. Targeted news routing: ONLY when news/freshness/event signals are present
        wants_news = (
            pq.intent in ("news", "finance")
            or pq.category in ("news", "finance")
            or "news" in (pq.verticals or [])
            or pq.start_date is not None
            or bool(_NEWS_SIGNAL_RE.search(q_full))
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
            if re.search(r"(error|exception|bug|issue|fix|traceback|pep|rfc|报错|异常|踩坑|不兼容|失败)", q_full, re.I):
                wanted.add("github_issues")
            if pq.want_repos or re.search(r"\b(pip|pypi|npm|crate|crates|cargo|sdk|package|library|install)\b|安装|包|库", q_full, re.I):
                wanted.add("packages")
            if _AI_ML_SIGNAL_RE.search(q_full):
                wanted.add("huggingface")
            if has_cjk and pq.category != "github":
                wanted.add("juejin")
                if _ZH_DEBUG_TUTORIAL_RE.search(q_full):
                    wanted.add("csdn")

        if "docs" in verticals or pq.category == "documentation":
            wanted.add("stackoverflow")
            if re.search(r"\b(pep|rfc|issue|bug|error)\b", q_full, re.I):
                wanted.add("github_issues")
            if pq.want_repos or _AI_ML_SIGNAL_RE.search(q_full):
                wanted.add("github")
            if has_cjk:
                wanted.add("juejin")
                if _ZH_DEBUG_TUTORIAL_RE.search(q_full):
                    wanted.add("csdn")

        if pq.category == "pdf" or re.search(r"(白皮书|历史档案|\b(?:whitepaper|archive\.org|wayback)\b)", q_full, re.I):
            wanted.add("archive_org")

        if "social" in verticals or pq.category == "social":
            if not has_cjk or pq.intent not in ("people", "company", "jobs", "images", "legal", "government", "travel"):
                wanted.add("hackernews")
            if has_cjk or re.search(r"\b(v2ex|zhihu|chinese)\b", q_full, re.I):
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
            and not _NON_WIKI_QUERY_RE.search(q_full)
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

    def describe(self) -> list[dict]:
        return [p.describe() for p in self.all()]
