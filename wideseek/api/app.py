"""FastAPI application: Exa-style search API + deep drill-down + multi-turn Agent + OpenAI /v1 + MCP + API Key auth."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from ..auth import ApiKeyManager, UsageMeterMiddleware, require_scope, verify_admin
from .console import TelemetryASGIMiddleware
from .console import router as console_router
from .schemas import (
    AgentChatRequestIn,
    AnswerRequestIn,
    AnswerResponseOut,
    ApiKeyCreateIn,
    ChatCompletionsRequestIn,
    ContentOptions,
    ContentsRequestIn,
    DrilldownRequestIn,
    EvalRunRequestIn,
    FindSimilarRequestIn,
    HighlightsOptions,
    IndexRequestIn,
    IndexTaskOut,
    SearchRequestIn,
    SearchResponseOut,
    VisualSearchRequestIn,
)

log = logging.getLogger("wideseek.api")
_tasks: dict[str, dict] = {}
_MAX_TASKS = 200


def _internal_error(code: str, *, message: str = "internal error", status: int = 500) -> HTTPException:
    """Client-safe error envelope: exception details stay in the server log (W-13)."""
    return HTTPException(status_code=status, detail={"code": code, "message": message})


def _record_task(task_id: str, state: dict) -> None:
    _tasks[task_id] = state
    if len(_tasks) > _MAX_TASKS:
        for old_id in list(_tasks.keys()):
            if len(_tasks) <= _MAX_TASKS:
                break
            if _tasks[old_id].get("status") != "running":
                _tasks.pop(old_id, None)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from ..config import get_settings
    from ..utils import setup_logging

    s = get_settings()
    setup_logging(s.log_level)
    log.info(
        "WideSeek v0.4 starting (searxng=%s remote_ai=%s auth_required=%s)",
        s.searxng_url,
        s.llm_base_url if s.llm_configured else "not configured",
        s.auth_required,
    )

    async def warm():
        try:
            from ..indexing.pipeline import IndexingPipeline

            await IndexingPipeline.get().warm()
            log.info("store & remote AI catalog warmed up")
        except Exception as e:  # noqa: BLE001
            log.warning("warm-up failed (will lazy load): %s", e)

    app.state.warm_task = asyncio.create_task(warm())
    yield
    from ..http import close_client

    await close_client()


def _answer_citations(results: list[dict]) -> list[dict]:
    """Exa-style ``citations`` (1-based ``id`` matches the ``[n]`` markers in the answer text)."""
    return [
        {
            "id": str(i + 1),
            "url": r.get("url"),
            "title": r.get("title"),
            "publishedDate": r.get("published_date") or r.get("publishedDate"),
            "text": r.get("snippet") or "\n".join(r.get("highlights") or []),
        }
        for i, r in enumerate(results)
        if r.get("url")
    ]


def create_app() -> FastAPI:
    from ..config import PROJECT_ROOT, get_settings

    app = FastAPI(
        title="WideSeek",
        version="0.4.1",
        description="WideSeek Enterprise Search & Agent API",
        # Swagger/ReDoc live under /api/*; /docs stays the SPA documentation page.
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(TelemetryASGIMiddleware)
    s = get_settings()
    cors_origins = [o.strip() for o in (s.cors_allow_origins or []) if o.strip()]
    if s.cors_allow_all:
        # Anonymous public API: wildcard origin without credentials (the browser
        # spec forbids "*" + allow_credentials, and credentialed cookies would be
        # leaked to every site).
        app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    elif cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=cors_origins,
            allow_credentials=True,
            allow_methods=["*"],
            allow_headers=["*"],
        )
    app.add_middleware(UsageMeterMiddleware)
    app.include_router(console_router)

    # ------------------------------------------------------------------ categories
    @app.get("/categories")
    @app.get("/v1/categories", include_in_schema=False)
    async def list_categories():
        from ..models import CATEGORIES, CATEGORY_ALIASES, CATEGORY_META

        return {"total": len(CATEGORIES), "categories": CATEGORY_META, "aliases": CATEGORY_ALIASES}

    # ------------------------------------------------------------------ search
    @app.post("/search", response_model=SearchResponseOut, response_model_exclude_none=False)
    @app.post("/v1/search", response_model=SearchResponseOut, response_model_exclude_none=False, include_in_schema=False)
    async def search(body: SearchRequestIn, _key=Depends(require_scope("search"))):
        from ..retrieval.orchestrator import Orchestrator

        if not body.query or not body.query.strip():
            raise HTTPException(400, "query is required")
        try:
            resp = await Orchestrator.get().search(body.to_internal())
        except Exception as e:  # noqa: BLE001
            log.exception("search failed")
            raise _internal_error("search_failed", message="search failed") from e
        out = SearchResponseOut.model_validate({**resp.__dict__, "cached": resp.cached})
        return JSONResponse(content=json.loads(out.model_dump_json(by_alias=True)))

    @app.post("/search/image")
    @app.post("/v1/search/image", include_in_schema=False)
    async def visual_search(body: VisualSearchRequestIn, _key=Depends(require_scope("search"))):
        from ..retrieval.visual_search import visual_deep_search

        if not body.image_base64 and not body.image_url:
            raise HTTPException(400, "imageBase64 or imageUrl is required")
        try:
            return await visual_deep_search(
                image_base64=body.image_base64,
                image_url=body.image_url,
                query=body.query,
                num_results=max(1, min(body.num_results, 25)),
                deep=body.deep,
                include_text=body.include_text,
                model=body.model,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except RuntimeError as e:
            raise HTTPException(412, str(e)) from e
        except Exception as e:  # noqa: BLE001
            log.exception("visual search failed")
            raise _internal_error("visual_search_failed", message="visual search failed") from e

    @app.post("/findSimilar", include_in_schema=False)
    @app.post("/v1/findSimilar", include_in_schema=False)
    async def find_similar_alias(body: FindSimilarRequestIn, _key=Depends(require_scope("search"))):
        return await find_similar(body, _key)

    @app.post("/find_similar")
    @app.post("/v1/find_similar", include_in_schema=False)
    async def find_similar(body: FindSimilarRequestIn, _key=Depends(require_scope("search"))):
        from ..retrieval.orchestrator import Orchestrator

        if not body.url and not body.text:
            raise HTTPException(400, "url or text is required")
        want_text = bool(body.contents and body.contents.text)
        try:
            return await Orchestrator.get().find_similar(
                url=body.url,
                text=body.text,
                num_results=body.num_results or 10,
                exclude_domains=body.exclude_domains or body.exclude_sources,
                include_text=bool(want_text),
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e

    # ------------------------------------------------------------------ contents & deep drill-down
    @app.post("/contents")
    @app.post("/v1/contents", include_in_schema=False)
    async def contents(body: ContentsRequestIn, _key=Depends(require_scope("contents"))):
        from ..retrieval.orchestrator import Orchestrator

        if not body.urls:
            raise HTTPException(400, "urls is required")
        if len(body.urls) > 100:
            raise HTTPException(400, "max 100 urls per request")
        # Exa returns one result per requested URL, in request order. Dedupe first so the
        # response stays 1:1 with the input instead of silently collapsing duplicates.
        urls = list(dict.fromkeys(u.strip() for u in body.urls if u and u.strip()))
        if not urls:
            raise HTTPException(400, "urls is required")
        text_max = None
        with_text = bool(body.text)
        if isinstance(body.text, ContentOptions) and body.text.max_characters:
            text_max = body.text.max_characters
        hl_query = hl_max = None
        hl_items = 3
        if isinstance(body.highlights, HighlightsOptions):
            hl_max, hl_query = body.highlights.max_characters, body.highlights.query
            if body.highlights.num_sentences is not None:
                hl_items = body.highlights.num_sentences
        sub_target = (
            " ".join(body.subpage_target) if isinstance(body.subpage_target, list) else body.subpage_target
        )
        out = await Orchestrator.get().contents(
            urls,
            text_max_chars=text_max,
            highlight_max_chars=hl_max,
            highlight_items=hl_items,
            highlights_query=hl_query,
            livecrawl=body.livecrawl,
            with_text=with_text,
            with_highlights_flag=bool(body.highlights),
            with_media=body.media,
            with_links=body.links,
            subpages=body.subpages,
            subpage_target=sub_target,
        )
        # Exa contract: statuses[i] describes results[i]; id is the URL the caller sent.
        statuses: list[dict[str, str]] = []
        for requested, item in zip(urls, out, strict=True):
            err = item.get("error")
            entry: dict[str, str] = {"id": requested, "status": "error" if err else "success"}
            if err:
                entry["error"] = str(err)
            statuses.append(entry)
        return {"statuses": statuses, "results": out}

    @app.post("/drilldown")
    @app.post("/v1/drilldown", include_in_schema=False)
    async def drilldown(body: DrilldownRequestIn, _key=Depends(require_scope("drilldown"))):
        from ..retrieval.orchestrator import Orchestrator

        if not body.url or not body.url.strip():
            raise HTTPException(400, "url is required")
        try:
            return await Orchestrator.get().drilldown(
                body.url.strip(),
                query=body.query,
                max_subpages=body.max_subpages,
                include_citations=body.include_citations,
                max_chars=body.max_chars,
                summarize=body.summarize,
                model=body.model,
            )
        except ValueError as e:
            raise HTTPException(400, str(e)) from e
        except Exception as e:  # noqa: BLE001
            log.exception("drilldown failed")
            raise _internal_error("drilldown_failed", message="drilldown failed") from e

    # ------------------------------------------------------------------ answer (single-turn RAG)
    @app.post("/answer", response_model=AnswerResponseOut, responses={200: {"content": {"text/event-stream": {}}}})
    @app.post("/v1/answer", response_model=AnswerResponseOut, include_in_schema=False)
    async def answer(body: AnswerRequestIn, _key=Depends(require_scope("answer"))):
        from ..retrieval.orchestrator import Orchestrator

        ans_kw: dict = {
            "num_results": body.num_results,
            "include_domains": body.include_domains,
            "category": body.category,
        }
        if body.results:
            ans_kw["results"] = body.results
        try:
            prep = await Orchestrator.get().answer(body.query, **ans_kw)
        except RuntimeError as e:
            raise HTTPException(412, str(e)) from e
        client, messages = prep["client"], prep["messages"]
        results = [
            {
                k: v
                for k, v in r.items()
                if k in ("title", "url", "snippet", "highlights", "published_date", "sources", "category", "media", "links")
            }
            for r in prep["results"]
        ]
        citations = _answer_citations(prep["results"])
        llm_kw: dict = {"temperature": 0.3, "max_tokens": 1200}
        if body.model:
            llm_kw["model"] = body.model
        if body.thinking is not None:
            llm_kw["enable_thinking"] = body.thinking
        if not body.stream:
            txt = await client.chat(messages, **llm_kw)
            return {
                "answer": txt,
                "model": client.model,
                "results": results,
                # Exa-compatible alias: the [n] markers in the answer index into this list.
                "citations": citations,
                "search_ms": prep["search_ms"],
            }

        async def gen():
            yield f"data: {json.dumps({'type': 'results', 'results': results, 'citations': citations, 'model': client.model}, ensure_ascii=False)}\n\n"
            async for tok in client.stream(messages, **llm_kw):
                yield f"data: {json.dumps({'type': 'token', 'text': tok}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'model': client.model})}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    # ------------------------------------------------------------------ multi-turn Search Agent + OpenAI /v1/chat/completions
    @app.post("/agent/chat")
    @app.post("/v1/agent/chat", include_in_schema=False)
    async def agent_chat(body: AgentChatRequestIn, _key=Depends(require_scope("agent"))):
        from ..agent.chat import SearchAgent

        if not body.messages:
            raise HTTPException(400, "messages is required")
        agent = SearchAgent()
        msgs = [m.model_dump() for m in body.messages]
        kw = {
            "category": body.category,
            "include_domains": body.include_domains,
            "mode": body.mode,
            "num_results": body.num_results,
            "model": body.model,
        }
        if not body.stream:
            try:
                return await agent.run_once(msgs, **kw)
            except RuntimeError as e:
                raise HTTPException(412, str(e)) from e

        async def gen():
            try:
                async for ev in agent.stream_turn(msgs, **kw):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            except Exception as e:  # noqa: BLE001
                log.exception("agent_chat stream error")
                yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/v1/chat/completions")
    async def openai_chat_completions(body: ChatCompletionsRequestIn, _key=Depends(require_scope("agent"))):
        """OpenAI-compatible multi-turn web-search chat endpoint for third-party SDKs (LangChain, Dify, Cursor, etc.)."""
        from ..agent.chat import SearchAgent, strip_sources_footer

        agent = SearchAgent()
        chosen_model = None if body.model in ("wideseek", "wideseek-agent", "auto", "") else body.model
        kw = {
            "category": body.category,
            "include_domains": body.include_domains,
            "model": chosen_model,
        }
        cid = "chatcmpl-" + uuid.uuid4().hex[:16]
        created = int(time.time())

        if not body.stream:
            try:
                res = await agent.run_once(body.messages, **kw)
            except RuntimeError as e:
                raise HTTPException(412, str(e)) from e
            refs = "\n".join(f"[{r.get('source_id', i + 1)}] {r.get('title')} - {r.get('url')}" for i, r in enumerate(res.get("results") or []))
            full_txt = strip_sources_footer(res["answer"]) + f"\n\n---\nSources:\n{refs}" if refs else res["answer"]
            return {
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": body.model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": full_txt},
                        "finish_reason": "stop",
                    }
                ],
                "citations": [r.get("url") for r in (res.get("results") or []) if r.get("url")],
                "results": res.get("results") or [],
                "media": res.get("media") or {},
            }

        async def sse_gen():
            sources: list[dict] = []
            async for ev in agent.stream_turn(body.messages, **kw):
                if ev.get("type") == "sources":
                    sources = ev.get("results") or []
                elif ev.get("type") == "token":
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": body.model,
                        "choices": [{"index": 0, "delta": {"content": ev["text"]}, "finish_reason": None}],
                    }
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            if sources:
                refs = "\n\n---\nSources:\n" + "\n".join(
                    f"[{r.get('source_id', i + 1)}] {r.get('title')} - {r.get('url')}" for i, r in enumerate(sources)
                )
                ref_chunk = {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [{"index": 0, "delta": {"content": refs}, "finish_reason": None}],
                }
                yield f"data: {json.dumps(ref_chunk, ensure_ascii=False)}\n\n"
            done_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": body.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(sse_gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    # ------------------------------------------------------------------ MCP Server (Streamable HTTP + SSE)
    @app.post("/mcp")
    async def mcp_streamable_http(request: Request, _key=Depends(require_scope("mcp"))):
        from ..mcp_server import MCPDispatcher

        try:
            payload = await request.json()
        except Exception as e:
            raise HTTPException(400, f"Invalid JSON-RPC payload: {e}") from e

        dispatcher = MCPDispatcher()
        if isinstance(payload, list):
            resps = [r for r in [await dispatcher.handle_message(m) for m in payload] if r is not None]
            return JSONResponse(resps) if resps else Response(status_code=202)
        resp = await dispatcher.handle_message(payload)
        if resp is None:
            return Response(status_code=202)
        return JSONResponse(resp)

    @app.get("/mcp/sse")
    async def mcp_sse_connect(request: Request, _key=Depends(require_scope("mcp"))):
        from ..mcp_server import mcp_hub

        sid, q = mcp_hub.create()
        post_endpoint = f"/mcp/messages?session_id={sid}"

        async def sse():
            try:
                yield f"event: endpoint\ndata: {post_endpoint}\n\n"
                while True:
                    if await request.is_disconnected():
                        break
                    try:
                        msg = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"event: message\ndata: {json.dumps(msg, ensure_ascii=False)}\n\n"
                    except TimeoutError:
                        yield ": keepalive\n\n"
            finally:
                mcp_hub.remove(sid)

        return StreamingResponse(sse(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})

    @app.post("/mcp/messages")
    async def mcp_sse_messages(session_id: str, request: Request, _key=Depends(require_scope("mcp"))):
        from ..mcp_server import MCPDispatcher, mcp_hub

        q = mcp_hub.queues.get(session_id)
        if q is None:
            raise HTTPException(404, "Unknown MCP SSE session_id")
        payload = await request.json()
        resp = await MCPDispatcher().handle_message(payload)
        if resp is not None:
            await q.put(resp)
        return Response(status_code=202)

    # ------------------------------------------------------------------ third-party API Key admin endpoints
    @app.get("/admin/keys")
    async def admin_list_keys(request: Request):
        verify_admin(request)
        from ..config import get_settings

        return {
            "auth_required": get_settings().auth_required,
            "keys": ApiKeyManager.get().list_keys(),
        }

    @app.post("/admin/keys")
    async def admin_create_key(body: ApiKeyCreateIn, request: Request):
        verify_admin(request)
        return ApiKeyManager.get().create_key(
            body.name,
            rate_limit_rpm=body.rate_limit_rpm,
            quota_total=body.quota_total,
            scopes=body.scopes,
        )

    @app.delete("/admin/keys/{key_id}")
    async def admin_revoke_key(key_id: str, request: Request):
        verify_admin(request)
        ok = ApiKeyManager.get().revoke_key(key_id)
        if not ok:
            raise HTTPException(404, "key not found")
        return {"revoked": True, "id": key_id}

    # ------------------------------------------------------------------ remote AI models
    @app.get("/models")
    @app.get("/v1/models", include_in_schema=False)
    async def list_models(refresh: bool = False, ping: bool = False):
        from ..config import get_settings
        from ..llm.client import LLMClient

        s = get_settings()
        if not s.llm_configured:
            return {
                "object": "list",
                "configured": False,
                "base_url": None,
                "catalog_url": None,
                "active_model": None,
                "models": [],
                "data": [{"id": "wideseek-agent", "object": "model", "owned_by": "wideseek"}],
            }
        client = LLMClient.get()
        if ping:
            try:
                diag = await client.ping()
                models = await client.discover_models(force=False)
                return {"object": "list", "configured": True, **diag, "models": models, "data": models}
            except Exception as e:  # noqa: BLE001
                log.exception("remote model ping failed")
                raise _internal_error(
                    "model_ping_failed", message="remote model ping failed", status=502
                ) from e
        models = await client.discover_models(force=refresh)
        data_list = [{"id": "wideseek-agent", "object": "model", "owned_by": "wideseek"}] + [
            {"id": m["id"], "object": "model", "owned_by": m.get("owned_by") or "remote"} for m in models
        ]
        return {
            "object": "list",
            "configured": True,
            "base_url": s.llm_base_url,
            "catalog_url": s.model_catalog_url,
            "active_model": client.model,
            "embedding_model": s.embedding_model,
            "reranker_model": s.reranker_model,
            "models": models,
            "data": data_list,
        }

    # ------------------------------------------------------------------ indexing
    @app.post("/index", response_model=IndexTaskOut)
    async def index(body: IndexRequestIn, _key=Depends(require_scope("index"))):
        from ..indexing.discovery import commoncrawl_urls, rss_urls, sitemap_urls
        from ..indexing.pipeline import IndexingPipeline

        if not any([body.urls, body.sitemap, body.rss, body.domain]):
            raise HTTPException(400, "one of urls / sitemap / rss / domain is required")
        pipe = IndexingPipeline.get()
        task_id = uuid.uuid4().hex[:12]
        _record_task(task_id, {"status": "running", "report": None})

        async def run():
            t0 = time.time()
            try:
                urls: list[str] = list(body.urls or [])
                if body.sitemap:
                    urls += await sitemap_urls(body.sitemap, limit=body.max_pages * 3)
                if body.rss:
                    for feed in body.rss:
                        try:
                            urls += [u for u, _, _ in await rss_urls(feed, limit=100)]
                        except Exception as e:  # noqa: BLE001
                            log.warning("rss %s failed: %s", feed, e)
                if body.domain:
                    if body.commoncrawl:
                        try:
                            urls += await commoncrawl_urls(body.domain, limit=body.max_pages * 3)
                        except Exception as e:  # noqa: BLE001
                            log.warning("commoncrawl %s failed: %s", body.domain, e)
                    urls += await sitemap_urls(body.domain, limit=body.max_pages * 3)
                rep = await pipe.index_urls(
                    urls,
                    source="user",
                    force=body.force,
                    max_pages=body.max_pages,
                    concurrency=body.concurrency,
                )
                _record_task(
                    task_id,
                    {"status": "done", "report": {**rep.dict(), "elapsed_total": round(time.time() - t0, 2)}},
                )
            except Exception:  # noqa: BLE001
                log.exception("index task failed")
                _record_task(task_id, {"status": "error", "report": {"error": "index task failed"}})

        if body.wait:
            await run()
        else:
            asyncio.create_task(run())
        return IndexTaskOut(task_id=task_id, status=_tasks[task_id]["status"], report=_tasks[task_id]["report"])

    @app.post("/index/seeds", response_model=IndexTaskOut)
    async def index_seeds(max_pages: int = 300, concurrency: int = 8, wait: bool = False, _key=Depends(require_scope("index"))):
        from ..indexing.pipeline import IndexingPipeline
        from ..indexing.seeds import collect, load_seed_files

        pipe = IndexingPipeline.get()
        task_id = uuid.uuid4().hex[:12]
        _record_task(task_id, {"status": "running", "report": None})

        async def run():
            t0 = time.time()
            try:
                urls: list[str] = []
                for seed in load_seed_files():
                    urls += await collect(seed)
                urls = list(dict.fromkeys(urls))
                rep = await pipe.index_urls(urls, source="seed", max_pages=max_pages, concurrency=concurrency)
                _record_task(
                    task_id,
                    {
                        "status": "done",
                        "report": {**rep.dict(), "seed_urls": len(urls), "elapsed_total": round(time.time() - t0, 1)},
                    },
                )
            except Exception as e:  # noqa: BLE001
                log.exception("seed task failed")
                _record_task(task_id, {"status": "error", "report": {"error": str(e)}})

        if wait:
            await run()
        else:
            asyncio.create_task(run())
        return IndexTaskOut(task_id=task_id, status=_tasks[task_id]["status"], report=_tasks[task_id]["report"])

    @app.get("/index/status/{task_id}", response_model=IndexTaskOut)
    async def index_status(task_id: str):
        t = _tasks.get(task_id)
        if not t:
            raise HTTPException(404, "unknown task")
        return IndexTaskOut(task_id=task_id, status=t["status"], report=t["report"])

    @app.delete("/index")
    async def index_delete(urls: list[str] = Query(None), _key=Depends(require_scope("index"))):
        from ..indexing.pipeline import IndexingPipeline

        if not urls:
            raise HTTPException(400, "urls required")
        n = await IndexingPipeline.get().store.delete_pages(urls)
        return {"deleted": n}

    # ------------------------------------------------------------------ discovery & ops
    @app.get("/discover")
    async def discover(domain: str, source: str = "commoncrawl", limit: int = 100, _key=Depends(require_scope("search"))):
        from ..indexing.discovery import commoncrawl_urls, sitemap_urls

        if source == "sitemap":
            return {"urls": await sitemap_urls(domain, limit)}
        return {"urls": await commoncrawl_urls(domain, limit)}

    @app.get("/health")
    async def health():
        # Unauthenticated liveness endpoint: expose status only, never upstream URLs or keys.
        from ..config import get_settings
        from ..providers.registry import Registry

        s = get_settings()
        out = {
            "status": "ok",
            "version": "0.4.1",
            "auth_required": s.auth_required,
            "searxng": {"enabled": s.searxng_enabled},
            "llm": {"configured": s.llm_configured},
            "mcp": {"http": "/mcp", "sse": "/mcp/sse"},
            "providers": {},
        }
        for p in Registry.get().all():
            if p.name == "searxng":
                t = time.time()
                ok = await p.health()
                out["providers"]["searxng"] = {"ok": ok, "ms": int((time.time() - t) * 1000)}
        # No index-size counters here: /health is unauthenticated and must stay a liveness probe.
        return out

    @app.get("/stats")
    async def stats():
        from ..cache import cache_stats
        from ..config import get_settings
        from ..llm.client import LLMClient
        from ..models import CATEGORIES
        from ..providers.registry import Registry

        s = get_settings()
        active_model = None
        catalog_models: list[str] = []
        if s.llm_configured:
            client = LLMClient.get()
            catalog = await client.discover_models()
            active_model = client.model
            catalog_models = [m["id"] for m in catalog]
        out = {
            # Whitelist provider metadata: describe() includes upstream URLs we do not expose here.
            "providers": [
                {k: v for k, v in p.items() if k in ("name", "vertical")} for p in Registry.get().describe()
            ],
            "categories_count": len(CATEGORIES),
            "auth": {"required": s.auth_required},
            "mcp": {"streamable_http": "/mcp", "sse": "/mcp/sse"},
            "settings": {
                "embedding_model": s.embedding_model,
                "reranker_model": s.reranker_model,
                "reranker_mode": (
                    "remote_api"
                    if s.remote_reranker_configured
                    else ("llm+lexical" if (s.llm_configured and s.llm_rerank) else "lexical")
                ),
                "livecrawl_default": s.livecrawl_default,
                "index_on_search": s.index_on_search,
                "llm": {
                    "configured": s.llm_configured,
                    "model": active_model,
                    "catalog_models": catalog_models,
                    "query_understanding": s.llm_query_understanding,
                    "llm_rerank": s.llm_rerank,
                },
            },
            "cache": cache_stats(),
        }
        try:
            from ..indexing.pipeline import IndexingPipeline

            out["store"] = IndexingPipeline.get().store.stats()
        except Exception as e:  # noqa: BLE001
            log.warning("store stats failed: %s", e)
            out["store"] = {"error": "store unavailable"}
        return out

    @app.get("/providers")
    async def providers():
        from ..providers.registry import Registry

        return [p.describe() for p in Registry.get().all()]

    # ------------------------------------------------------------------ eval
    @app.post("/eval/run")
    async def eval_run(body: EvalRunRequestIn, _key=Depends(require_scope("search"))):
        from ..eval.runner import run_eval

        try:
            return await run_eval(
                cases=[c.model_dump() for c in body.cases] if body.cases else None,
                mode=body.mode,
                top_k=body.top_k,
                judge=body.judge,
            )
        except Exception as e:  # noqa: BLE001
            log.exception("eval failed")
            raise _internal_error("eval_failed", message="eval failed") from e

    # ------------------------------------------------------------------ UI & Exa-style SPA routes
    web_dir = PROJECT_ROOT / "web"
    if web_dir.exists():
        app.mount("/ui", StaticFiles(directory=str(web_dir), html=True), name="ui")

        def _render_spa() -> HTMLResponse:
            return HTMLResponse(
                (web_dir / "index.html").read_text(encoding="utf-8"),
                headers={"Cache-Control": "no-cache"},
            )

        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/login", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/docs", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/docs/{subpage}", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/home", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/usage", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/request-history", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/api-keys", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/billing", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/team-settings", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/templates", response_class=HTMLResponse, include_in_schema=False)
        @app.get("/playground/{subpage}", response_class=HTMLResponse, include_in_schema=False)
        async def spa_entry(subpage: str | None = None):
            _ = subpage  # path param kept for FastAPI routing; the SPA reads location.pathname
            return _render_spa()

        @app.get("/favicon.ico", include_in_schema=False)
        async def favicon():
            svg = (
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 28 28">'
                '<rect width="28" height="28" rx="6" fill="#1818EB"/>'
                '<path d="M14 6L21.5 20H6.5L14 6Z" fill="none" stroke="#fff" stroke-width="2.1" stroke-linejoin="round"/>'
                '<circle cx="14" cy="15.5" r="2" fill="#fff"/></svg>'
            )
            return Response(content=svg, media_type="image/svg+xml")

    return app


app = create_app()
