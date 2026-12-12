"""API schemas (pydantic). Field aliases accept Exa-style camelCase, OpenAI-style chat schemas, and snake_case."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..models import normalize_category


class ContentOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    max_characters: int | None = Field(None, alias="maxCharacters")


class HighlightsOptions(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    max_characters: int | None = Field(None, alias="maxCharacters")
    query: str | None = None
    num_sentences: int | None = Field(None, alias="numSentences")


class ContentsSpec(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    text: ContentOptions | bool | None = None
    highlights: HighlightsOptions | bool | None = None
    summary: bool | None = None
    media: bool | None = None
    links: bool | None = None
    subpages: int | None = None
    subpage_target: str | list[str] | None = Field(None, alias="subpageTarget")
    livecrawl: str | None = None  # never | fallback | preferred


class SearchRequestIn(BaseModel):
    """Exa-compatible search request (camelCase) with WideSeek extensions (snake_case)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    query: str
    num_results: int | None = Field(None, ge=1, le=100, alias="numResults")
    category: str | None = None
    include_domains: list[str] | None = Field(None, alias="includeDomains")
    exclude_domains: list[str] | None = Field(None, alias="excludeDomains")
    start_published_date: str | None = Field(None, alias="startPublishedDate")
    end_published_date: str | None = Field(None, alias="endPublishedDate")
    include_text: bool | None = Field(None, alias="includeText")
    include_media: bool = Field(True, alias="includeMedia")
    include_links: bool = Field(True, alias="includeLinks")
    subpages: int | None = None
    subpage_target: str | list[str] | None = Field(None, alias="subpageTarget")
    contents: ContentsSpec | None = None
    type: str | None = None  # neural | keyword | fast | auto | deep
    mode: str | None = None
    livecrawl: str | None = None
    use_autoprompt: bool | None = Field(None, alias="useAutoprompt")
    use_llm: bool | None = None
    rerank: bool = True
    dedup_canonical: bool = Field(True, alias="dedupCanonical")
    strict_filter: bool = Field(True, alias="strictFilter")
    language: str | None = None
    pageno: int = Field(1, alias="page")
    debug: bool = False

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        if isinstance(v, str):
            return normalize_category(v)
        return v

    @field_validator("mode", "type", mode="before")
    @classmethod
    def _mode_whitelist(cls, v):
        if v is None:
            return v
        if not isinstance(v, str) or v.lower() not in ("neural", "keyword", "fast", "auto", "deep"):
            raise ValueError("mode must be one of: neural, keyword, fast, auto, deep")
        return v

    @field_validator("pageno")
    @classmethod
    def _page_positive(cls, v):
        if v < 1:
            raise ValueError("page must be >= 1")
        return v

    def to_internal(self):
        from ..retrieval.orchestrator import SearchRequest

        text_max = None
        want_text = bool(self.include_text)
        want_hl = True
        hl_max = hl_query = None
        hl_items = 3
        want_media = self.include_media
        want_links = self.include_links
        subpages_n = self.subpages or 0
        raw_target = self.subpage_target
        if self.contents:
            if isinstance(self.contents.text, ContentOptions):
                want_text = True
                text_max = self.contents.text.max_characters
            elif isinstance(self.contents.text, bool):
                want_text = self.contents.text
            if isinstance(self.contents.highlights, HighlightsOptions):
                want_hl = True
                hl_max = self.contents.highlights.max_characters
                hl_query = self.contents.highlights.query
                if self.contents.highlights.num_sentences is not None:
                    hl_items = self.contents.highlights.num_sentences
            elif isinstance(self.contents.highlights, bool):
                want_hl = self.contents.highlights
            if self.contents.media is not None:
                want_media = self.contents.media
            if self.contents.links is not None:
                want_links = self.contents.links
            if self.contents.subpages:
                subpages_n = self.contents.subpages
            if self.contents.subpage_target:
                raw_target = self.contents.subpage_target
        target_str = " ".join(raw_target) if isinstance(raw_target, list) else raw_target
        mode = (self.mode or self.type or "auto").lower()
        return SearchRequest(
            query=self.query,
            num_results=self.num_results or 10,
            category=self.category,
            include_domains=self.include_domains,
            exclude_domains=self.exclude_domains,
            start_published_date=self.start_published_date,
            end_published_date=self.end_published_date,
            include_text=want_text,
            text_max_chars=text_max,
            highlights=want_hl,
            highlight_max_chars=hl_max,
            highlight_query=hl_query,
            highlight_items=hl_items,
            include_media=want_media,
            include_links=want_links,
            subpages=subpages_n,
            subpage_target=target_str,
            livecrawl=self.livecrawl or (self.contents.livecrawl if self.contents else None),
            mode=mode,
            rerank=self.rerank,
            dedup_canonical=self.dedup_canonical,
            strict_filter=self.strict_filter,
            use_llm=self.use_llm if self.use_llm is not None else self.use_autoprompt,
            language=self.language,
            pageno=self.pageno,
            debug=self.debug,
        )


class SearchResponseOut(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    request_id: str = Field("", alias="requestId")
    resolved_query: dict | None = Field(None, alias="resolvedQuery")
    query: str
    results: list[dict]
    search_type: str = Field("neural", alias="searchType")
    latency_ms: int = Field(0, alias="latencyMs")
    timings: dict = Field(default_factory=dict)
    providers_used: list[str] = Field(default_factory=list, alias="providersUsed")
    total_candidates: int = Field(0, alias="totalCandidates")
    deduped_count: int = Field(0, alias="dedupedCount")
    filtered_noise_count: int = Field(0, alias="filteredNoiseCount")
    deep_trace: list[dict] = Field(default_factory=list, alias="deepTrace")
    manual_search_links: list[dict[str, str]] = Field(default_factory=list, alias="manualSearchLinks",
                                                      description="Interactive publisher searches available after a scoped miss.")
    cached: bool = False
    cached_latency_ms: int | None = Field(None, alias="cachedLatencyMs")


class VisualSearchRequestIn(BaseModel):
    """Photo / Visual Deep Search request (accepts base64 data URL or remote image URL)."""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    image_base64: str | None = Field(None, alias="imageBase64")
    image_url: str | None = Field(None, alias="imageUrl")
    query: str | None = None
    num_results: int = Field(10, alias="numResults")
    deep: bool = True
    include_text: bool = Field(False, alias="includeText")
    model: str | None = None


class FindSimilarRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    url: str | None = None
    text: str | None = None
    num_results: int | None = Field(None, alias="numResults")
    exclude_domains: list[str] | None = Field(None, alias="excludeDomains")
    exclude_sources: list[str] | None = Field(None, alias="excludeSources")
    contents: ContentsSpec | None = None
    web_fallback: bool = True


class ContentsRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    urls: list[str]
    text: ContentOptions | bool | None = True
    highlights: HighlightsOptions | bool | None = None
    media: bool = True
    links: bool = True
    subpages: int = 0
    subpage_target: str | list[str] | None = Field(None, alias="subpageTarget")
    livecrawl: str | None = None


class DrilldownRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    url: str
    query: str | None = None
    max_subpages: int = Field(5, alias="maxSubpages")
    include_citations: bool = Field(False, alias="includeCitations")
    max_chars: int = Field(5000, alias="maxCharacters")
    summarize: bool = False
    model: str | None = None


class AnswerRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    query: str
    num_results: int | None = Field(None, alias="numResults")
    stream: bool = Field(
        False,
        description="Stream tokens as SSE. Defaults to false (single JSON answer, OpenAI-compatible).",
    )
    include_domains: list[str] | None = Field(None, alias="includeDomains")
    category: str | None = None
    model: str | None = None
    thinking: bool | None = None
    results: list[dict] | None = None

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        return normalize_category(v) if isinstance(v, str) else v


class AnswerCitationOut(BaseModel):
    """The id is the 1-based reference number used in the generated answer."""

    id: str
    url: str
    title: str | None = None
    published_date: str | None = Field(None, alias="publishedDate")
    text: str


class AnswerResponseOut(BaseModel):
    answer: str
    model: str
    results: list[dict]
    citations: list[AnswerCitationOut]
    search_ms: int


class AgentMessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str
    content: str = ""
    images: list[str] | None = None
    sources: list[dict[str, Any]] | None = None


class AgentChatRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    messages: list[AgentMessageIn]
    category: str | None = None
    include_domains: list[str] | None = Field(None, alias="includeDomains")
    mode: str = "auto"
    num_results: int = Field(8, alias="numResults")
    model: str | None = None
    stream: bool = True

    @field_validator("category", mode="before")
    @classmethod
    def _cat(cls, v):
        return normalize_category(v) if isinstance(v, str) else v


class ChatCompletionsRequestIn(BaseModel):
    """OpenAI-compatible /v1/chat/completions schema backed by the WideSeek Search Agent."""

    model_config = ConfigDict(extra="forbid")
    model: str = "wideseek-agent"
    messages: list[dict[str, Any]]
    stream: bool = False
    temperature: float | None = None
    max_tokens: int | None = None
    category: str | None = None
    include_domains: list[str] | None = None


class ApiKeyCreateIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    name: str
    rate_limit_rpm: int = Field(60, alias="rateLimitRpm")
    quota_total: int | None = Field(None, alias="quotaTotal")
    scopes: list[str] | None = None


class IndexRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    urls: list[str] | None = None
    sitemap: str | None = None
    rss: list[str] | None = None
    domain: str | None = None
    commoncrawl: bool = True
    max_pages: int = 200
    force: bool = False
    wait: bool = False
    concurrency: int | None = None


class IndexTaskOut(BaseModel):
    task_id: str
    status: str
    report: dict | None = None


class EvalCase(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")

    query: str
    relevant_urls: list[str] = Field(default_factory=list)
    preferred_domains: list[str] = Field(default_factory=list)
    category: str | None = None
    language: str | None = None
    notes: str | None = None


class EvalRunRequestIn(BaseModel):
    model_config = ConfigDict(populate_by_name=True, extra="forbid")
    mode: str = "auto"
    top_k: int = 10
    judge: bool = False
    cases: list[EvalCase] | None = None
