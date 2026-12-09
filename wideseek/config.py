"""WideSeek configuration (pydantic-settings).

Every setting can be overridden with an environment variable prefixed with
``WIDESEEK_`` (e.g. ``WIDESEEK_API_KEY``, ``WIDESEEK_BASE_URL``,
``WIDESEEK_MODEL_CATALOG_URL``) or via a ``.env`` file in the project root.
All AI capabilities (LLM, optional remote embeddings, optional remote rerank)
are served by remote OpenAI-compatible APIs — zero AI models run locally.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("wideseek.config")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WIDESEEK_",
        env_file=(str(PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ------------------------------------------------------------------ paths
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    cache_dir: Path = PROJECT_ROOT / "data" / "cache"
    qdrant_path: Path = PROJECT_ROOT / "data" / "qdrant"
    searxng_dir: Path = PROJECT_ROOT / "third_party" / "searxng"
    searxng_settings: Path = PROJECT_ROOT / "config" / "searxng" / "settings.yml"
    searxng_settings_local: Path = PROJECT_ROOT / "config" / "searxng" / "settings.local.yml"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.cache_dir, self.qdrant_path):
            p.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ server & third-party access
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "INFO"
    # Secure by default: API/MCP calls need a valid wsk_... key or an authenticated console session.
    # Turn off explicitly for local development: `wideseek serve --no-require-auth` (or WIDESEEK_AUTH_REQUIRED=false).
    auth_required: bool = True
    client_api_keys: Annotated[list[str], NoDecode] = Field(default_factory=list)  # comma-separated env
    # Static keys are server-to-server credentials: they now share the managed-key guardrails
    # (scope whitelist, sliding-window RPM and optional total quota) instead of bypassing them.
    client_api_key_scopes: Annotated[list[str], NoDecode] = Field(default_factory=list)  # empty = every scope
    client_api_key_rate_limit_rpm: int = 600  # per static key, 60s window; 0 = unlimited
    client_api_key_quota_total: int = 0  # total requests per static key; 0 = unlimited
    admin_key: str | None = None  # optional admin token for /admin/keys management endpoints

    # ------------------------------------------------------------------ CORS
    # Explicit browser origins allowed to call the API with credentials (cookies).
    # Empty = no cross-origin middleware at all (same-origin UI only).
    cors_allow_origins: Annotated[list[str], NoDecode] = Field(default_factory=list)
    # Anonymous wildcard mode: any origin may call the public API, but credentials
    # (cookies/Authorization from the browser) are NOT shared - never combine with
    # cors_allow_origins.
    cors_allow_all: bool = False

    # ------------------------------------------------------------------ OIDC SSO (Keycloak-compatible)
    # Empty issuer = SSO disabled; nothing is sent to a vendor domain by default.
    oidc_issuer: str = Field(
        default="",
        validation_alias=AliasChoices("WIDESEEK_OIDC_ISSUER", "OIDC_ISSUER", "oidc_issuer"),
    )
    oidc_client_id: str | None = Field(
        default=None,
        validation_alias=AliasChoices("WIDESEEK_OIDC_CLIENT_ID", "OIDC_CLIENT_ID", "oidc_client_id"),
    )
    oidc_client_secret: str | None = Field(
        default=None,
        validation_alias=AliasChoices("WIDESEEK_OIDC_CLIENT_SECRET", "OIDC_CLIENT_SECRET", "oidc_client_secret"),
    )
    oidc_redirect_uri: str | None = Field(
        default=None,
        validation_alias=AliasChoices("WIDESEEK_OIDC_REDIRECT_URI", "OIDC_REDIRECT_URI", "oidc_redirect_uri"),
    )
    oidc_post_logout_redirect_uri: str | None = Field(
        default=None,
        validation_alias=AliasChoices(
            "WIDESEEK_OIDC_POST_LOGOUT_REDIRECT_URI",
            "OIDC_POST_LOGOUT_REDIRECT_URI",
            "oidc_post_logout_redirect_uri",
        ),
    )
    oidc_scopes: str = Field(
        default="openid profile email",
        validation_alias=AliasChoices("WIDESEEK_OIDC_SCOPES", "OIDC_SCOPES", "oidc_scopes"),
    )
    session_secret: str | None = None
    session_cookie_name: str = "wideseek_session"
    session_ttl_seconds: int = 3600 * 24 * 7
    # Trust X-Forwarded-Proto for the cookie Secure flag. Off by default: the header is
    # client-controlled unless a reverse proxy strips/overwrites it. Prefer running
    # uvicorn with ``--proxy-headers --forwarded-allow-ips=<proxy-ip>`` instead.
    trust_forwarded_proto: bool = False
    # Off by default: dev login mints an admin session for any email and must be opt-in.
    dev_login_enabled: bool = False

    # ------------------------------------------------------------------ metasearch (SearXNG)
    searxng_enabled: bool = True
    searxng_url: str = "http://127.0.0.1:8888"
    searxng_timeout: float = 5.0
    searxng_categories: list[str] = Field(default_factory=lambda: ["general"])
    searxng_page_size: int = 40

    # ------------------------------------------------------------------ zero-cost global & domestic providers
    providers: dict[str, bool] = Field(
        default_factory=lambda: {
            "searxng": True,
            "toutiao": True,
            "seznam": True,
            "so360_images": True,
            "wikimedia_images": True,
            "wikipedia": True,
            "google_news": True,
            "stackoverflow": True,
            "juejin": True,
            "csdn": True,
            "v2ex": True,
            "huggingface": True,
            "pubmed": True,
            "arxiv": True,
            "github": True,
            "github_issues": True,
            "packages": True,
            "crossref": True,
            "archive_org": True,
            "hackernews": True,
            "semantic_scholar": True,
            "openalex": True,
            "neural": True,
        }
    )
    github_token: str | None = None
    semantic_scholar_api_key: str | None = None
    contact_email: str | None = None
    provider_timeout: float = 5.0
    vertical_results_per_provider: int = 8

    # ------------------------------------------------------------------ Qdrant vector/BM25 store
    qdrant_url: str | None = None
    qdrant_api_key: str | None = None

    # ------------------------------------------------------------------ Remote AI Server (OpenAI-compatible)
    # Unified remote server credentials (synced with llm_base_url / llm_api_key for compatibility)
    base_url: str | None = None
    api_key: str | None = None
    model_catalog_url: str | None = None

    # Chat / reasoning LLM settings
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_model: str | None = None  # None or "auto" -> auto-discovered from model_catalog_url
    fast_llm_model: str | None = None  # optional lightweight flash model for QU/rerank/hop2 JSON micro-tasks
    llm_timeout: float = 60.0
    llm_temperature: float = 0.2
    llm_enable_thinking: bool = False
    llm_query_understanding: bool = True
    # Query faithfulness guard: how many UNANCHORED queries the Agent may run per turn.
    # 0 (default) = hard guarantee that every query sent to a search engine targets the user's
    # own question. Raise it only if you want the planner to explore adjacent concepts.
    query_guard_allow_exploration: int = 0
    llm_rerank: bool = True
    answer_with_citations: bool = True
    answer_max_context_docs: int = 8

    # Optional remote embedding / rerank endpoints (None = BM25 sparse index + lexical/LLM rerank)
    embedding_model: str | None = None
    embedding_base_url: str | None = None
    embedding_api_key: str | None = None
    embedding_batch_size: int = 32
    reranker_model: str | None = None
    reranker_base_url: str | None = None
    reranker_api_key: str | None = None
    reranker_enabled: bool = True
    rerank_candidates: int = 16

    # ------------------------------------------------------------------ retrieval & fusion
    num_results_default: int = 10
    max_results: int = 50
    rrf_k: int = 60
    source_weights: dict[str, float] = Field(
        default_factory=lambda: {
            # global & domestic free direct providers
            "toutiao": 1.15,
            "seznam": 1.10,
            "so360_images": 1.15,
            "wikimedia_images": 1.0,
            "wikipedia": 1.05,
            "google_news": 1.05,
            "stackoverflow": 1.0,
            "huggingface": 1.0,
            "pubmed": 1.05,
            "juejin": 0.98,
            "github_issues": 0.96,
            "packages": 0.98,
            "crossref": 1.0,
            "archive_org": 0.90,
            "csdn": 0.85,
            "v2ex": 0.80,
            # web engines (SearXNG); "<engine>@en" lists inherit the base weight
            "searxng:google": 1.30,
            "searxng:duckduckgo": 1.22,
            "searxng:brave.news": 1.15,
            "searxng:naver": 0.85,
            "searxng:sogou": 1.0,
            "searxng:360search": 0.95,
            "searxng:bing": 0.9,
            "searxng:youtube": 0.95,
            "searxng:brave.videos": 0.9,
            "searxng:baidu": 0.9,
            "searxng:quark": 0.85,
            "searxng:mojeek": 0.85,
            "searxng:wikipedia": 1.0,
            "searxng:brave": 1.0,
            # SearXNG vertical engines
            "searxng:bing news": 0.9,
            "searxng:arxiv": 1.0,
            "searxng:semantic scholar": 0.9,
            "searxng:openalex": 0.9,
            "searxng:crossref": 0.7,
            "searxng:pubmed": 0.9,
            "searxng:github": 0.85,
            "searxng:stackoverflow": 0.65,
            "searxng:askubuntu": 0.5,
            "searxng:superuser": 0.5,
            "searxng:mdn": 0.5,
            "searxng:pypi": 0.45,
            "searxng:npm": 0.4,
            "searxng:docker hub": 0.4,
            "searxng:gentoo": 0.3,
            "searxng:arch linux wiki": 0.4,
            "searxng:hackernews": 0.7,
            "searxng:bilibili": 0.6,
            # direct providers
            "arxiv": 1.0,
            "github": 0.9,
            "hackernews": 0.8,
            "semantic_scholar": 1.0,
            "openalex": 0.9,
            "neural": 1.05,
        }
    )
    multi_source_boost: float = 0.014

    # ------------------------------------------------------------------ live crawl / enrichment
    livecrawl_default: str = "fallback"  # never | fallback | preferred
    enrich_top_k: int = 6
    # Deadline for enrichment fetches; stragglers are cancelled and pages that finished are kept.
    # The effective budget is min(fetch_timeout, enrich_time_budget), so keep this <= fetch_timeout.
    enrich_time_budget: float = 3.0
    fetch_timeout: float = 4.0
    fetch_max_bytes: int = 3_000_000
    fetch_concurrency: int = 12
    fetch_user_agent: str = (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0 Safari/537.36 WideSeekBot/0.3 (+https://github.com/wideseek)"
    )
    # Honour robots.txt on every fetch path (API search, contents, drilldown, rendered DOM,
    # indexing). Parsed files are cached per origin for 6h; an unreachable robots.txt allows
    # the fetch. Set WIDESEEK_RESPECT_ROBOTS=false for owned/authorised crawl targets.
    respect_robots: bool = True
    # SSRF guard (net_guard): only public destinations on allowlisted ports are fetched.
    # Set fetch_allow_private_hosts=true for intranet deployments that must index internal hosts.
    fetch_allow_private_hosts: bool = False
    fetch_allowed_ports: Annotated[list[int], NoDecode] = Field(default_factory=lambda: [80, 443])
    # Transparent proxies with fake-IP DNS (Clash/Mihomo TUN etc.) resolve every public host
    # into a reserved range such as 198.18.0.0/15. List those ranges here so the SSRF guard
    # treats them as proxy-mapped public traffic; loopback/private peers are still rejected.
    fetch_trusted_resolver_cidrs: Annotated[list[str], NoDecode] = Field(default_factory=list)
    text_max_chars_default: int = 3000
    highlight_max_chars: int = 300
    cache_ttl_search: int = 3600 * 12
    cache_ttl_page: int = 3600 * 24 * 7
    index_on_search: bool = True
    index_on_search_top_k: int = 4

    # ------------------------------------------------------------------ indexing
    chunk_size: int = 600
    chunk_overlap: int = 100
    page_embed_chars: int = 1500
    min_text_chars: int = 200
    dedup_similarity: float = 0.9
    index_threads: int = 2

    # ------------------------------------------------------------------ eval
    eval_dir: Path = PROJECT_ROOT / "wideseek" / "eval" / "golden"

    @field_validator(
        "searxng_categories",
        "client_api_keys",
        "client_api_key_scopes",
        "cors_allow_origins",
        "fetch_allowed_ports",
        "fetch_trusted_resolver_cidrs",
        mode="before",
    )
    @classmethod
    def _split(cls, v):
        if isinstance(v, str):
            return [x.strip() for x in v.split(",") if x.strip()]
        return v

    @model_validator(mode="after")
    def _validate_cors(self) -> Settings:
        if self.cors_allow_all and self.cors_allow_origins:
            raise ValueError(
                "cors_allow_all and cors_allow_origins are mutually exclusive: "
                "a wildcard origin cannot be combined with credentialed origins"
            )
        return self

    @model_validator(mode="after")
    def _sync_ai_endpoints(self) -> Settings:
        # Normalize empty strings to None
        for attr in (
            "base_url",
            "api_key",
            "model_catalog_url",
            "llm_base_url",
            "llm_api_key",
            "llm_model",
            "fast_llm_model",
            "embedding_model",
            "embedding_base_url",
            "embedding_api_key",
            "reranker_model",
            "reranker_base_url",
            "reranker_api_key",
            "qdrant_url",
            "qdrant_api_key",
            "oidc_client_id",
            "oidc_client_secret",
            "oidc_redirect_uri",
            "oidc_post_logout_redirect_uri",
            "session_secret",
        ):
            val = getattr(self, attr)
            if isinstance(val, str):
                val = val.strip() or None
                setattr(self, attr, val)

        # Derive base_url from model_catalog_url if needed
        if not self.base_url and not self.llm_base_url and self.model_catalog_url:
            cat = self.model_catalog_url.rstrip("/")
            if cat.endswith("/models"):
                self.base_url = cat[: -len("/models")]

        # Sync unified base_url <-> llm_base_url
        eff_base = (self.llm_base_url or self.base_url or "").rstrip("/") or None
        self.base_url = eff_base
        self.llm_base_url = eff_base

        # Sync unified api_key <-> llm_api_key
        eff_key = self.llm_api_key or self.api_key
        self.api_key = eff_key
        self.llm_api_key = eff_key

        # Auto-derive model_catalog_url when base_url is configured
        if not self.model_catalog_url and eff_base:
            self.model_catalog_url = f"{eff_base}/models"

        # Propagate base_url / api_key to optional remote embedding & reranker endpoints
        if not self.embedding_base_url:
            self.embedding_base_url = eff_base
        if not self.embedding_api_key:
            self.embedding_api_key = eff_key
        if not self.reranker_base_url:
            self.reranker_base_url = eff_base
        if not self.reranker_api_key:
            self.reranker_api_key = eff_key
        if self.oidc_issuer:
            self.oidc_issuer = self.oidc_issuer.strip().rstrip("/")
        return self

    @property
    def sso_configured(self) -> bool:
        return bool(self.oidc_issuer and self.oidc_client_id)

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_base_url and (self.llm_model or self.llm_api_key or self.model_catalog_url))

    @property
    def remote_embedding_configured(self) -> bool:
        return bool(self.embedding_base_url and self.embedding_model)

    @property
    def remote_reranker_configured(self) -> bool:
        return bool(self.reranker_base_url and self.reranker_model)


_settings: Settings | None = None


def get_settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
        _settings.ensure_dirs()
    return _settings


def reset_settings() -> None:
    """Reset cached settings and dependent singletons (for tests and dynamic reconfiguration)."""
    global _settings
    _settings = None
    for mod_name, cls_name in (
        ("wideseek.db", "ConsoleDB"),
        ("wideseek.sso", "OIDCClient"),
        ("wideseek.auth", "ApiKeyManager"),
        ("wideseek.llm.client", "LLMClient"),
        ("wideseek.indexing.embedder", "RemoteEmbedder"),
        ("wideseek.indexing.store", "VectorStore"),
        ("wideseek.indexing.classifier", "CategoryClassifier"),
        ("wideseek.indexing.pipeline", "IndexingPipeline"),
        ("wideseek.providers.registry", "Registry"),
        ("wideseek.retrieval.orchestrator", "Orchestrator"),
    ):
        try:
            import sys

            mod = sys.modules.get(mod_name)
            if mod is not None:
                cls = getattr(mod, cls_name, None)
                if cls is not None and hasattr(cls, "_inst"):
                    inst = getattr(cls, "_inst", None)
                    if inst is not None and hasattr(inst, "close"):
                        inst.close()
                    cls._inst = None
        except Exception:
            log.debug("closing a singleton during settings reset failed", exc_info=True)
    try:
        import sys

        cache_mod = sys.modules.get("wideseek.cache")
        if cache_mod is not None and getattr(cache_mod, "_cache", None) is not None:
            cache_mod._cache.close()
            cache_mod.__dict__["_cache"] = None
    except Exception:
        log.debug("closing the disk cache during settings reset failed", exc_info=True)
