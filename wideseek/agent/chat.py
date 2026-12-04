"""Standard Autonomous Tool-Calling Web Research Agent (ReAct / OpenAI Function Calling).

Architecture — ZERO hardcoded domain rules or search restrictions:
1. Exposes a general-purpose, unrestricted set of web tools to the LLM:
   - ``web_search``: multi-source global + domestic web search (supports parallel calls, time range, domain filters)
   - ``read_webpage``: fetches & parses any public webpage/PDF (with JS-SPA fallback) into clean text, outline, media & links
   - ``search_images``: dedicated domestic + global image search
   - ``search_videos``: video search across YouTube, Brave Videos, and Bilibili
2. Runs a standard multi-step autonomous loop (up to ``max_steps`` iterations):
   - The Agent freely decides whether to search, what queries to write (Chinese/English/quotes/operators),
     whether to inspect results and read full webpages, or whether to re-plan and search from a new angle.
   - Multiple tool calls emitted in the same step execute in parallel.
3. Streams live transparent step events (``step_start``, ``step_result``, ``sources``, ``token``, ``done``)
   and produces grounded Markdown answers with verified inline ``[1][2]`` citations.
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import logging
import time
from typing import Any, AsyncIterator

from ..config import get_settings
from ..llm.client import LLMClient
from ..retrieval.orchestrator import Orchestrator, SearchRequest
from ..utils import normalize_url

log = logging.getLogger("wideseek.agent")

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": (
                "Search the open global and domestic web across multiple live engines (Google, Brave, Toutiao, "
                "360, Sogou, Naver, Seznam, Google News, Wikipedia, GitHub, arXiv, OpenAlex, Semantic Scholar, "
                "PubMed, StackOverflow, HuggingFace, CSDN, V2EX, HackerNews). "
                "Call with concise keywords (2-6 words). You can invoke multiple web_search calls in parallel "
                "(e.g., Chinese + English queries, or different angles/entities)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise search keywords (avoid full conversational sentences; supports quotes and technical terms).",
                    },
                    "num_results": {
                        "type": "integer",
                        "default": 8,
                        "minimum": 1,
                        "maximum": 15,
                        "description": "Number of top results to return.",
                    },
                    "time_range": {
                        "type": "string",
                        "enum": ["day", "week", "month", "year"],
                        "description": "Optional recency filter for fresh/recent topics.",
                    },
                    "include_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional domain allowlist (e.g. ['github.com', 'arxiv.org', 'docs.python.org']).",
                    },
                    "exclude_domains": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Optional domains to exclude.",
                    },
                    "language": {
                        "type": "string",
                        "enum": ["zh", "en"],
                        "description": "Optional language preference.",
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_webpage",
            "description": (
                "Fetch and parse any public webpage or PDF URL into clean structured text, heading outline, "
                "focused highlights, images/files, and outbound/internal links (supports JS-rendered SPAs). "
                "Use this whenever a search snippet is insufficient and you need exact facts, tables, numbers, "
                "code, quotes, or deeper links from a page — or when the user provides a URL directly."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "Full http/https URL of the webpage or PDF to read.",
                    },
                    "focus_query": {
                        "type": "string",
                        "description": "Optional topic or question to highlight the most relevant passages and subpages.",
                    },
                    "max_subpages": {
                        "type": "integer",
                        "default": 0,
                        "minimum": 0,
                        "maximum": 4,
                        "description": "Optionally also crawl up to N most relevant child subpages on the same site.",
                    },
                    "max_chars": {
                        "type": "integer",
                        "default": 4500,
                        "minimum": 800,
                        "maximum": 12000,
                    },
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_images",
            "description": (
                "Search public images across domestic and global image indexes (360 Images + Wikimedia Commons). "
                "Use when the user asks for photos, portraits, diagrams, charts, product pictures, or visual references."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise visual subject keywords.",
                    },
                    "num_results": {
                        "type": "integer",
                        "default": 8,
                        "minimum": 1,
                        "maximum": 12,
                    },
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_videos",
            "description": (
                "Search public videos across YouTube, Brave Videos, and Bilibili for talks, tutorials, demos, "
                "keynotes, or reviews."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Concise video search keywords.",
                    },
                    "num_results": {
                        "type": "integer",
                        "default": 6,
                        "minimum": 1,
                        "maximum": 12,
                    },
                },
                "required": ["query"],
            },
        },
    },
]


def _start_date_from_range(time_range: str | None) -> str | None:
    if not time_range:
        return None
    days_map = {"day": 1, "week": 7, "month": 31, "year": 366}
    d = days_map.get(str(time_range).lower().strip())
    return (dt.date.today() - dt.timedelta(days=d)).isoformat() if d else None


def _call_key(name: str, args: dict[str, Any]) -> str:
    """Canonical identity of a tool call, used to detect redundant repeated calls within a turn."""
    if name == "read_webpage":
        return f"read_webpage|{normalize_url(str(args.get('url') or ''))}"
    q = " ".join(str(args.get("query") or "").lower().split())
    extra = "|".join(
        f"{k}={json.dumps(args[k], sort_keys=True, ensure_ascii=False)}"
        for k in ("time_range", "include_domains", "exclude_domains", "language")
        if args.get(k)
    )
    return f"{name}|{q}|{extra}"


def _domain_of(url: str) -> str:
    from urllib.parse import urlsplit

    host = (urlsplit(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


_UNREADABLE_HINT = (
    "This page cannot be read automatically (login wall, access denial, or anti-bot verification; "
    "WideSeek never bypasses such checks). Do NOT retry it. Rely on its search snippet, or search for the "
    "same facts on other publicly readable sources (news sites, encyclopedias, official sites, mirrors/reposts)."
)


def _parse_tool_args(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        v = json.loads(raw or "{}")
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


def _aggregate_assets(results: list[dict[str, Any]]) -> tuple[dict[str, list[dict]], list[dict]]:
    images, videos, audios, files, citations = [], [], [], [], []
    seen_img, seen_vid, seen_aud, seen_file, seen_cite = set(), set(), set(), set(), set()

    for idx, r in enumerate(results, 1):
        src_tag = {"source_index": idx, "source_title": r.get("title") or "", "source_url": r.get("url") or ""}
        media = r.get("media") or {}
        for im in media.get("images") or []:
            nu = normalize_url(im.get("url") or "")
            if nu and nu not in seen_img and len(images) < 16:
                seen_img.add(nu)
                images.append({**im, **src_tag})
        for vd in media.get("videos") or []:
            nu = normalize_url(vd.get("url") or "")
            if nu and nu not in seen_vid and len(videos) < 10:
                seen_vid.add(nu)
                videos.append({**vd, **src_tag})
        for au in media.get("audios") or []:
            nu = normalize_url(au.get("url") or "")
            if nu and nu not in seen_aud and len(audios) < 6:
                seen_aud.add(nu)
                audios.append({**au, **src_tag})
        for fl in media.get("files") or []:
            nu = normalize_url(fl.get("url") or "")
            if nu and nu not in seen_file and len(files) < 10:
                seen_file.add(nu)
                files.append({**fl, **src_tag})
        links = r.get("links") or {}
        for ct in links.get("citations") or []:
            nu = normalize_url(ct.get("url") or "")
            if nu and nu not in seen_cite and len(citations) < 18:
                seen_cite.add(nu)
                citations.append({**ct, **src_tag})

    agg_media = {k: v for k, v in (("images", images), ("videos", videos), ("audios", audios), ("files", files)) if v}
    return agg_media, citations


class _EvidencePool:
    """Maintains deduplicated, stably-numbered [1]..[N] sources collected across all tool calls."""

    def __init__(self) -> None:
        self._items: list[dict[str, Any]] = []
        self._by_norm: dict[str, int] = {}  # norm_url -> 1-based index
        self.providers_used: list[str] = []

    def add_providers(self, names: list[str]) -> None:
        for p in names:
            if p and p not in self.providers_used:
                self.providers_used.append(p)

    def upsert(self, item: dict[str, Any]) -> int:
        url = (item.get("url") or "").strip()
        nu = normalize_url(url)
        if not nu:
            return 0
        if nu in self._by_norm:
            idx = self._by_norm[nu]
            prev = self._items[idx - 1]
            # Merge richer data (e.g. full text / outline / media from read_webpage) into existing hit
            if item.get("text") and len(str(item["text"])) > len(str(prev.get("text") or "")):
                prev["text"] = item["text"]
            if item.get("title") and len(str(item["title"])) > len(str(prev.get("title") or "")):
                prev["title"] = item["title"]
            if item.get("outline") and not prev.get("outline"):
                prev["outline"] = item["outline"]
            if item.get("links") and not prev.get("links"):
                prev["links"] = item["links"]
            if item.get("media"):
                prev_m = dict(prev.get("media") or {})
                for mk, mv in item["media"].items():
                    if mv:
                        dst = list(prev_m.get(mk) or [])
                        seen = {normalize_url(x.get("url") or "") for x in dst}
                        for m_it in mv:
                            mn = normalize_url(m_it.get("url") or "")
                            if mn and mn not in seen:
                                seen.add(mn)
                                dst.append(m_it)
                        prev_m[mk] = dst
                prev["media"] = prev_m
            if float(item.get("score") or 0) > float(prev.get("score") or 0):
                prev["score"] = item["score"]
            return idx
        self._items.append(dict(item))
        idx = len(self._items)
        self._by_norm[nu] = idx
        return idx

    @property
    def items(self) -> list[dict[str, Any]]:
        return self._items


class SearchAgent:
    """Standard autonomous multi-step tool-calling research Agent."""

    MAX_STEPS = 6

    def _build_system_prompt(self, prior_sources: list[dict[str, Any]]) -> str:
        today = dt.date.today().isoformat()
        prior_block = ""
        if prior_sources:
            lines = [f"- {s.get('title', '')} ({s.get('url', '')})" for s in prior_sources[:8]]
            prior_block = "\n\nPreviously retrieved URLs in this conversation (you may call read_webpage on them if the user asks to inspect them):\n" + "\n".join(lines)
        return (
            f"You are WideSeek, an autonomous AI research & web search agent. Today is {today}.\n"
            "You have full access to both global and domestic public web search tools (`web_search`, `read_webpage`, `search_images`, `search_videos`).\n\n"
            "How to work like an expert research agent:\n"
            "1. Decide autonomously whether you need live web tools. For greetings or pure reasoning that needs no external facts, answer directly without unnecessary searches.\n"
            "2. When searching:\n"
            "   - Write crisp, focused keyword queries (2-6 words), NOT long conversational sentences.\n"
            "   - Use parallel tool calls freely: e.g., search Chinese AND English queries simultaneously for global tech/research topics, or compare multiple entities at once.\n"
            "   - Evaluate the results you receive! If the first search returns weak, incomplete, or off-topic results, DO NOT give up — reformulate your query from a different angle (different keywords, English/Chinese switch, broader/narrower terms, or specific domain) and search again.\n"
            "   - Every call must add new information: never repeat a query you already ran, and never send identical parallel calls.\n"
            "   - If a page is reported unreadable (login wall / anti-bot), do not retry it — use other public sources.\n"
            "3. When snippets aren't enough (for data extraction, verification, technical details, tables, dates, quotes, or when the user gives a URL):\n"
            "   - Call `read_webpage` on the top 1-3 most authoritative URLs to read the actual page content and extract verified data.\n"
            "4. Strict accuracy & grounding:\n"
            "   - Never fabricate facts, statistics, quotes, URLs, or image links.\n"
            "   - Verify entity identities carefully (never confuse two different people or companies with similar names).\n"
            "   - If reliable public information truly cannot be found after multiple search angles, state that clearly and transparently.\n"
            "5. Final response formatting:\n"
            "   - Answer in the SAME language as the user; begin directly with the answer (no English/meta preamble like 'I have all the information needed').\n"
            "   - Cite claims with inline `[N]` markers matching the `source_id` numbers returned by your tool calls.\n"
            "   - Use clean Markdown structure (headings, bullet lists, tables, code blocks) and surface verified images/links/files when helpful."
            + prior_block
        )

    async def _exec_tool(
        self,
        orch: Orchestrator,
        pool: _EvidencePool,
        name: str,
        args: dict[str, Any],
        *,
        default_category: str | None = None,
        default_include_domains: list[str] | None = None,
        mode: str = "auto",
    ) -> tuple[str, dict[str, Any]]:
        """Execute a single tool call, register discoveries into ``pool``, and return (observation_json, ui_meta)."""
        t0 = time.time()
        try:
            if name == "web_search":
                q = str(args.get("query") or "").strip()
                if not q:
                    return json.dumps({"error": "query is required"}, ensure_ascii=False), {"summary": "空查询", "count": 0, "ms": 0}
                num = max(1, min(int(args.get("num_results") or 8), 15))
                inc_doms = args.get("include_domains") or default_include_domains
                exc_doms = args.get("exclude_domains")
                start_d = _start_date_from_range(args.get("time_range"))
                # Inside the autonomous Agent loop, the Agent LLM itself evaluates all snippets
                # and explicitly calls `read_webpage` for pages needing full content — so avoid
                # redundant inner LLM rerank & livecrawl timeouts when mode is default "auto".
                search_mode = "fast" if mode == "auto" else mode
                resp = await orch.search(
                    SearchRequest(
                        query=q,
                        num_results=num,
                        category=default_category,
                        include_domains=inc_doms,
                        exclude_domains=exc_doms,
                        start_published_date=start_d,
                        language=args.get("language"),
                        include_text=False,
                        include_media=True,
                        include_links=True,
                        mode=search_mode,
                        livecrawl="never",
                        skip_qu_llm=True,
                    )
                )
                pool.add_providers(resp.providers_used)
                obs_rows = []
                for r in resp.results:
                    sid = pool.upsert(r)
                    imgs = [im.get("url") for im in ((r.get("media") or {}).get("images") or [])[:2] if im.get("url")]
                    obs_rows.append(
                        {
                            "source_id": f"[{sid}]",
                            "title": r.get("title") or "",
                            "url": r.get("url") or "",
                            "snippet": (r.get("highlights") or [r.get("snippet") or ""])[0][:360],
                            "published_date": r.get("published_date"),
                            "score": r.get("score"),
                            "sources": r.get("sources") or [],
                            **({"images": imgs} if imgs else {}),
                        }
                    )
                ms = int((time.time() - t0) * 1000)
                obs = json.dumps(
                    {
                        "query": q,
                        "providers": resp.providers_used,
                        "total_found": len(obs_rows),
                        "results": obs_rows,
                    },
                    ensure_ascii=False,
                )
                return obs, {"summary": f"找到 {len(obs_rows)} 条结果", "count": len(obs_rows), "providers": resp.providers_used, "ms": ms}

            if name == "read_webpage":
                url = str(args.get("url") or "").strip()
                if not url.startswith(("http://", "https://")):
                    return json.dumps({"error": "invalid url"}, ensure_ascii=False), {"summary": "无效网址", "count": 0, "ms": 0}
                focus_q = args.get("focus_query")
                max_sub = max(0, min(int(args.get("max_subpages") or 0), 4))
                max_chars = max(800, min(int(args.get("max_chars") or 4500), 12000))
                payload = await orch.drilldown(url, query=focus_q, max_subpages=max_sub, max_chars=max_chars, summarize=False)
                page = payload["page"]
                page_entry = {
                    "title": page.get("title") or url,
                    "url": page.get("url") or url,
                    "snippet": page.get("description") or (page.get("text") or "")[:300],
                    "text": page.get("text"),
                    "highlights": page.get("highlights") or [],
                    "category": page.get("category"),
                    "published_date": page.get("published_date"),
                    "media": page.get("media"),
                    "links": page.get("links"),
                    "outline": page.get("outline"),
                    "sources": ["read_webpage"],
                    "score": 0.95,
                }
                sid = pool.upsert(page_entry)
                sub_obs = []
                for sp in payload.get("subpages") or []:
                    sp_sid = pool.upsert(
                        {
                            "title": sp.get("title") or sp.get("url"),
                            "url": sp.get("url"),
                            "snippet": sp.get("snippet") or "",
                            "text": sp.get("text"),
                            "highlights": sp.get("highlights") or [],
                            "category": sp.get("category"),
                            "published_date": sp.get("published_date"),
                            "media": sp.get("media"),
                            "sources": ["subpage"],
                            "score": 0.88,
                        }
                    )
                    sub_obs.append(
                        {
                            "source_id": f"[{sp_sid}]",
                            "title": sp.get("title") or "",
                            "url": sp.get("url") or "",
                            "text": (sp.get("text") or "")[:1200],
                        }
                    )
                text_len = len(page.get("text") or "")
                imgs = [im.get("url") for im in ((page.get("media") or {}).get("images") or [])[:5] if im.get("url")]
                files = [{"title": f.get("title"), "url": f.get("url"), "type": f.get("type")} for f in ((page.get("media") or {}).get("files") or [])[:5]]
                out_links = [{"title": c.get("title"), "url": c.get("url")} for c in ((page.get("links") or {}).get("citations") or [])[:8]]
                ms = int((time.time() - t0) * 1000)
                obs = json.dumps(
                    {
                        "source_id": f"[{sid}]",
                        "title": page.get("title") or "",
                        "url": page.get("url") or url,
                        "published_date": page.get("published_date"),
                        "outline": (page.get("outline") or [])[:12],
                        "highlights": (page.get("highlights") or [])[:4],
                        "text": (page.get("text") or "")[:max_chars],
                        "images": imgs,
                        "files": files,
                        "outbound_links": out_links,
                        **({"subpages": sub_obs} if sub_obs else {}),
                    },
                    ensure_ascii=False,
                )
                return obs, {"summary": f"已解析正文 {text_len:,} 字" + (f" · {len(imgs)} 图" if imgs else "") + (f" · {len(sub_obs)} 子页" if sub_obs else ""), "count": 1 + len(sub_obs), "ms": ms}

            if name == "search_images":
                q = str(args.get("query") or "").strip()
                num = max(1, min(int(args.get("num_results") or 8), 12))
                search_mode = "fast" if mode == "auto" else mode
                resp = await orch.search(
                    SearchRequest(
                        query=q,
                        num_results=num,
                        category="image",
                        include_text=False,
                        include_media=True,
                        include_links=False,
                        mode=search_mode,
                        livecrawl="never",
                        skip_qu_llm=True,
                    )
                )
                pool.add_providers(resp.providers_used)
                obs_rows = []
                for r in resp.results:
                    sid = pool.upsert(r)
                    imgs = (r.get("media") or {}).get("images") or []
                    obs_rows.append(
                        {
                            "source_id": f"[{sid}]",
                            "title": r.get("title") or "",
                            "page_url": r.get("url") or "",
                            "images": [
                                {"url": im.get("url"), "width": im.get("width"), "height": im.get("height"), "alt": im.get("alt")}
                                for im in imgs[:3]
                                if im.get("url")
                            ],
                        }
                    )
                ms = int((time.time() - t0) * 1000)
                obs = json.dumps({"query": q, "total_found": len(obs_rows), "results": obs_rows}, ensure_ascii=False)
                return obs, {"summary": f"检索到 {len(obs_rows)} 组图片", "count": len(obs_rows), "providers": resp.providers_used, "ms": ms}

            if name == "search_videos":
                q = str(args.get("query") or "").strip()
                num = max(1, min(int(args.get("num_results") or 6), 12))
                search_mode = "fast" if mode == "auto" else mode
                resp = await orch.search(
                    SearchRequest(
                        query=q,
                        num_results=num,
                        category="video",
                        include_text=False,
                        include_media=True,
                        include_links=False,
                        mode=search_mode,
                        livecrawl="never",
                        skip_qu_llm=True,
                    )
                )
                pool.add_providers(resp.providers_used)
                obs_rows = []
                for r in resp.results:
                    sid = pool.upsert(r)
                    obs_rows.append(
                        {
                            "source_id": f"[{sid}]",
                            "title": r.get("title") or "",
                            "url": r.get("url") or "",
                            "snippet": (r.get("snippet") or "")[:240],
                            "author": r.get("author"),
                            "duration": (r.get("extra") or {}).get("duration"),
                        }
                    )
                ms = int((time.time() - t0) * 1000)
                obs = json.dumps({"query": q, "total_found": len(obs_rows), "results": obs_rows}, ensure_ascii=False)
                return obs, {"summary": f"检索到 {len(obs_rows)} 条视频", "count": len(obs_rows), "providers": resp.providers_used, "ms": ms}

            return json.dumps({"error": f"unknown tool: {name}"}, ensure_ascii=False), {"summary": f"未知工具 {name}", "count": 0, "ms": 0}
        except Exception as e:  # noqa: BLE001
            ms = int((time.time() - t0) * 1000)
            log.warning("agent tool %s failed: %s", name, e)
            if name == "read_webpage":
                obs = {"error": str(e)[:300], "url": args.get("url"), "hint": _UNREADABLE_HINT}
                return json.dumps(obs, ensure_ascii=False), {"summary": "该页面无法自动读取（登录/访问限制/反爬验证），已提示 Agent 换源", "count": 0, "ms": ms, "failed": True}
            return json.dumps({"error": str(e)[:300]}, ensure_ascii=False), {"summary": f"调用失败：{str(e)[:60]}", "count": 0, "ms": ms, "failed": True}

    async def stream_turn(
        self,
        messages: list[dict[str, Any]],
        *,
        category: str | None = None,
        include_domains: list[str] | None = None,
        mode: str = "auto",
        num_results: int = 8,
        model: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Run a full autonomous tool-calling Agent turn and yield structured SSE events."""
        s = get_settings()
        if not s.llm_configured:
            raise RuntimeError("Remote AI is not configured: set WIDESEEK_API_KEY and WIDESEEK_BASE_URL")
        if not messages:
            raise ValueError("messages cannot be empty")

        t0 = time.time()
        orch = Orchestrator.get()
        client = LLMClient.get()
        pool = _EvidencePool()

        # Collect prior sources from history so the Agent can reference or read_webpage on them
        prior_sources: list[dict[str, Any]] = []
        seen_prior: set[str] = set()
        for m in reversed(messages[:-1]):
            for ps in m.get("sources") or []:
                nu = normalize_url(ps.get("url") or "")
                if nu and nu not in seen_prior:
                    seen_prior.add(nu)
                    prior_sources.append(ps)
            if len(prior_sources) >= 10:
                break
        prior_sources.reverse()

        llm_msgs: list[dict[str, Any]] = [{"role": "system", "content": self._build_system_prompt(prior_sources)}]
        for hm in messages[-10:]:
            role = "assistant" if hm.get("role") == "assistant" else "user"
            content = str(hm.get("content") or "").strip()
            if content:
                llm_msgs.append({"role": role, "content": content[:3000]})

        direct_answer: str | None = None
        steps_executed = 0
        call_memo: dict[str, int] = {}  # call_key -> step it first ran in
        unreadable_domains: dict[str, str] = {}  # domain -> first failing url
        force_answer = False

        for step in range(1, self.MAX_STEPS + 1):
            yield {
                "type": "status",
                "stage": "thinking",
                "step": step,
                "message": "正在分析需求并自主规划下一步…" if step == 1 else f"第 {step} 步：正在分析已获取信息并决定下一步…",
            }
            resp = await client.chat_with_tools(
                llm_msgs,
                AGENT_TOOLS,
                model=model,
                tool_choice="none" if force_answer else "auto",
                temperature=0.1,
                max_tokens=1800,
                enable_thinking=False,
            )
            tool_calls = resp.get("tool_calls") or []
            if not tool_calls:
                direct_answer = resp.get("content") or ""
                break
            if force_answer:
                # Model ignored tool_choice="none": stop looping and synthesize from gathered evidence
                break

            steps_executed += 1
            parsed_calls = [
                {
                    "id": tc["id"],
                    "name": tc["name"],
                    "args": _parse_tool_args(tc.get("arguments", "{}")),
                }
                for tc in tool_calls
            ]

            # Record assistant tool_calls message in OpenAI standard format
            llm_msgs.append(
                {
                    "role": "assistant",
                    "content": resp.get("content") or None,
                    "tool_calls": [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": tc.get("arguments", "{}")},
                        }
                        for tc in tool_calls
                    ],
                }
            )

            yield {
                "type": "step_start",
                "step": step,
                "thought": resp.get("content") or "",
                "calls": parsed_calls,
            }

            # Skip redundant calls (exact repeats within this turn, or pages on domains already
            # found unreadable) so a degenerate model loop cannot burn time without new information.
            skipped: dict[int, tuple[str, dict[str, Any]]] = {}
            to_run: list[int] = []
            for idx, pc in enumerate(parsed_calls):
                key = _call_key(pc["name"], pc["args"])
                if key in call_memo:
                    prev_step = call_memo[key]
                    skipped[idx] = (
                        json.dumps(
                            {
                                "duplicate": True,
                                "note": (
                                    f"You already made this exact call in step {prev_step}; its results are in the "
                                    "conversation above and repeating it returns nothing new. Use a substantively "
                                    "different query/angle, read a promising URL, or write the final answer now."
                                ),
                            },
                            ensure_ascii=False,
                        ),
                        {"summary": f"与第 {prev_step} 步重复，已跳过", "count": 0, "ms": 0, "skipped": True},
                    )
                    continue
                if pc["name"] == "read_webpage":
                    dom = _domain_of(str(pc["args"].get("url") or ""))
                    if dom and dom in unreadable_domains:
                        skipped[idx] = (
                            json.dumps(
                                {"error": f"Pages on {dom} already proved unreadable in this task ({unreadable_domains[dom]}).", "hint": _UNREADABLE_HINT},
                                ensure_ascii=False,
                            ),
                            {"summary": f"{dom} 本轮已确认无法读取，已跳过", "count": 0, "ms": 0, "skipped": True},
                        )
                        call_memo[key] = step
                        continue
                call_memo[key] = step
                to_run.append(idx)

            ran = await asyncio.gather(
                *(
                    self._exec_tool(
                        orch,
                        pool,
                        parsed_calls[idx]["name"],
                        parsed_calls[idx]["args"],
                        default_category=category,
                        default_include_domains=include_domains,
                        mode=mode,
                    )
                    for idx in to_run
                )
            )
            ran_by_idx = dict(zip(to_run, ran))
            exec_results = [ran_by_idx.get(i) or skipped[i] for i in range(len(parsed_calls))]

            for pc, (_obs, meta) in zip(parsed_calls, exec_results):
                if pc["name"] == "read_webpage" and meta.get("failed"):
                    u = str(pc["args"].get("url") or "")
                    dom = _domain_of(u)
                    if dom:
                        unreadable_domains.setdefault(dom, u)

            # Stall guard: a step that produced no new information means the model is looping
            if not to_run:
                force_answer = True
                llm_msgs_note = (
                    "All of your last tool calls were redundant. Stop calling tools and write the final answer now "
                    "from the evidence already gathered (state clearly what could not be found)."
                )
            else:
                llm_msgs_note = None

            for pc, (obs_str, meta) in zip(parsed_calls, exec_results):
                llm_msgs.append(
                    {
                        "role": "tool",
                        "tool_call_id": pc["id"],
                        "content": obs_str,
                    }
                )
                yield {
                    "type": "step_result",
                    "step": step,
                    "id": pc["id"],
                    "name": pc["name"],
                    "args": pc["args"],
                    **meta,
                }

            if llm_msgs_note:
                llm_msgs.append({"role": "user", "content": llm_msgs_note})

            # Stream updated discovered sources & media live to the UI
            agg_media, agg_citations = _aggregate_assets(pool.items)
            yield {
                "type": "sources",
                "results": pool.items,
                "media": agg_media,
                "citations": agg_citations,
                "providers_used": pool.providers_used,
            }

        # Emit final answer (either direct answer from the loop, or streamed final synthesis if max_steps hit)
        if direct_answer:
            # Emit cleanly in small chunks for smooth rendering
            chunk_sz = 24
            for i in range(0, len(direct_answer), chunk_sz):
                yield {"type": "token", "text": direct_answer[i : i + chunk_sz]}
        else:
            yield {"type": "status", "stage": "synthesizing", "message": "正在整合所有已验证信息生成最终回答…"}
            llm_msgs.append(
                {
                    "role": "user",
                    "content": "You have finished gathering evidence. Now synthesize the complete, well-structured final answer with inline [N] citations based strictly on the retrieved evidence.",
                }
            )
            async for tok in client.stream(llm_msgs, model=model, temperature=0.25, max_tokens=1600, enable_thinking=False):
                yield {"type": "token", "text": tok}

        yield {
            "type": "done",
            "model": client.model,
            "steps": steps_executed,
            "sources_count": len(pool.items),
            "latency_ms": int((time.time() - t0) * 1000),
        }

    async def run_once(
        self,
        messages: list[dict[str, Any]],
        **kwargs,
    ) -> dict[str, Any]:
        answer_parts: list[str] = []
        sources: list[dict[str, Any]] = []
        media: dict[str, Any] = {}
        citations: list[dict[str, Any]] = []
        trace: list[dict[str, Any]] = []
        active_model: str | None = None
        latency_ms = 0
        steps = 0

        async for ev in self.stream_turn(messages, **kwargs):
            t = ev.get("type")
            if t in ("step_start", "step_result"):
                trace.append(ev)
            elif t == "sources":
                sources = ev.get("results") or []
                media = ev.get("media") or {}
                citations = ev.get("citations") or []
            elif t == "token":
                answer_parts.append(ev.get("text") or "")
            elif t == "done":
                active_model = ev.get("model")
                latency_ms = ev.get("latency_ms") or 0
                steps = ev.get("steps") or 0

        return {
            "answer": "".join(answer_parts),
            "model": active_model,
            "steps": steps,
            "trace": trace,
            "results": sources,
            "media": media,
            "citations": citations,
            "latency_ms": latency_ms,
        }
