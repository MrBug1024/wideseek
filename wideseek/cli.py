"""WideSeek command line: ``wideseek <command>``."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .config import get_settings
from .utils import setup_logging

app = typer.Typer(
    add_completion=False,
    help=f"WideSeek v{__version__} - self-hosted Exa-style web search & Agent platform",
)
log = logging.getLogger("wideseek.cli")
searxng_app = typer.Typer(help="Manage the bundled SearXNG metasearch instance")
blind_app = typer.Typer(help="Offline pooled search evaluation on supplied snapshots")
app.add_typer(blind_app, name="blind")
keys_app = typer.Typer(help="Create, list, and revoke third-party client API keys")
app.add_typer(searxng_app, name="searxng")
app.add_typer(keys_app, name="keys")
console = Console()


def _async(coro):
    return asyncio.run(coro)


# --------------------------------------------------------------------------- serve & mcp
@app.command()
def serve(
    host: str = typer.Option(None, help="bind host"),
    port: int = typer.Option(None, help="port"),
    reload: bool = typer.Option(False, help="uvicorn reload (dev)"),
    with_searxng: bool = typer.Option(True, help="also start SearXNG if not running"),
    require_auth: bool | None = typer.Option(None, help="override WIDESEEK_AUTH_REQUIRED"),
):
    """Run the WideSeek API + Agent UI + HTTP MCP server (+ SearXNG)."""
    import os

    if require_auth is not None:
        os.environ["WIDESEEK_AUTH_REQUIRED"] = "true" if require_auth else "false"
    s = get_settings()
    setup_logging(s.log_level)
    if with_searxng and s.searxng_enabled:
        from .searxng_mgr import start

        if not start():
            console.print("[yellow]SearXNG is not reachable; search will use the other providers only.[/yellow]")
    import uvicorn

    uvicorn.run(
        "wideseek.api.app:app",
        host=host or s.host,
        port=port or s.port,
        reload=reload,
        log_level=s.log_level.lower(),
    )


@app.command()
def mcp(
    server_url: str | None = typer.Option(None, help="optional remote WideSeek server URL to proxy to"),
    api_key: str | None = typer.Option(None, help="client API key (wsk_...) when proxying to a remote server"),
):
    """Run the WideSeek MCP server over stdio (for Claude Desktop, Cursor, Antigravity, etc.)."""
    from .mcp_server import run_stdio_server

    _async(run_stdio_server(server_url=server_url, api_key=api_key))


# --------------------------------------------------------------------------- third-party API keys
@keys_app.command("create")
def keys_create(
    name: str = typer.Argument(..., help="label for the third-party client/app"),
    rpm: int = typer.Option(60, help="rate limit in requests per minute"),
    quota: int | None = typer.Option(None, help="optional total request quota"),
):
    """Issue a new third-party client API key (wsk_...)."""
    from .auth import ApiKeyManager

    rec = ApiKeyManager.get().create_key(name, rate_limit_rpm=rpm, quota_total=quota)
    console.print(f"[bold green]Created API Key for '{rec['name']}':[/bold green]")
    console.print(f"  Key (save now, shown once): [bold yellow]{rec['key']}[/bold yellow]")
    console.print(f"  ID: {rec['id']}  RPM: {rec['rate_limit_rpm']}  Quota: {rec['quota_total'] or 'unlimited'}")


@keys_app.command("list")
def keys_list():
    """List all issued third-party API keys and usage stats."""
    from .auth import ApiKeyManager

    rows = ApiKeyManager.get().list_keys()
    t = Table(title=f"Third-Party Client API Keys (WIDESEEK_AUTH_REQUIRED={get_settings().auth_required})")
    for col in ("id", "name", "prefix", "active", "rpm", "usage", "quota"):
        t.add_column(col)
    for r in rows:
        t.add_row(
            r["id"],
            r["name"],
            r["prefix"],
            "✓" if r.get("active") else "revoked",
            str(r.get("rate_limit_rpm", 60)),
            str(r.get("usage_count", 0)),
            str(r.get("quota_total") or "∞"),
        )
    console.print(t)


@keys_app.command("revoke")
def keys_revoke(target: str = typer.Argument(..., help="key ID, prefix, or name")):
    """Revoke a third-party client API key."""
    from .auth import ApiKeyManager

    ok = ApiKeyManager.get().revoke_key(target)
    console.print("[green]revoked[/green]" if ok else "[red]not found[/red]")


# --------------------------------------------------------------------------- searxng
@searxng_app.command("setup")
def sx_setup():
    """Clone SearXNG, apply the Windows patch, create its conda env and install requirements."""
    from .searxng_mgr import setup

    setup_logging()
    repo = setup()
    console.print(f"[green]SearXNG ready:[/green] {repo}")


@searxng_app.command("start")
def sx_start(foreground: bool = typer.Option(False, help="run in the foreground")):
    from .searxng_mgr import start

    setup_logging()
    console.print("[green]running[/green]" if start(foreground=foreground) else "[red]failed[/red]")


@searxng_app.command("stop")
def sx_stop():
    from .searxng_mgr import stop

    setup_logging()
    console.print("[green]stopped[/green]" if stop() else "[dim]nothing to stop[/dim]")


@searxng_app.command("status")
def sx_status():
    from .searxng_mgr import status

    setup_logging()
    st = status()
    console.print_json(json.dumps(st, ensure_ascii=False, default=str))


@searxng_app.command("query")
def sx_query(q: str = typer.Argument(...), categories: str = typer.Option("general"), n: int = typer.Option(10)):
    """Query SearXNG directly (debug)."""
    import httpx

    r = httpx.get(
        f"{get_settings().searxng_url}/search",
        params={"q": q, "format": "json", "categories": categories},
        timeout=20,
    )
    d = r.json()
    console.print(f"{len(d.get('results', []))} results; unresponsive: {d.get('unresponsive_engines')}")
    for res in d.get("results", [])[:n]:
        console.print(f"- [{res.get('engine')}] {res.get('title')} [dim]{res.get('url')}[/dim]")


# --------------------------------------------------------------------------- models & categories
@app.command()
def models(
    check: bool = typer.Option(True, help="verify completion connectivity & measure latency"),
    model: str | None = typer.Option(None, help="override model ID for the check"),
):
    """Inspect remote AI model catalog (WIDESEEK_MODEL_CATALOG_URL) and verify connectivity."""
    setup_logging("WARNING")
    s = get_settings()
    if not s.llm_configured:
        console.print(
            "[red]Remote AI server is not configured.[/red] Set WIDESEEK_API_KEY and WIDESEEK_BASE_URL in .env."
        )
        raise typer.Exit(1)
    from .llm.client import LLMClient

    client = LLMClient.get()
    catalog = _async(client.discover_models(force=True))
    t = Table(title=f"Remote Model Catalog ({s.model_catalog_url})")
    for col in ("id", "display_name", "type", "owned_by", "active"):
        t.add_column(col)
    for m in catalog:
        active = "✓" if m["id"] == client.model else ""
        t.add_row(m["id"], str(m.get("display_name") or ""), str(m.get("type") or ""), str(m.get("owned_by") or ""), active)
    console.print(t)
    console.print(
        f"Base URL: [cyan]{s.llm_base_url}[/cyan]  Active LLM: [bold green]{client.model or '(none)'}[/bold green]  "
        f"Embedding: [dim]{s.embedding_model or 'BM25 sparse (no local model)'}[/dim]  "
        f"Reranker: [dim]{s.reranker_model or ('LLM+lexical' if s.llm_rerank else 'lexical')}[/dim]"
    )
    if check:
        diag = _async(client.ping(model=model))
        console.print(
            f"[green]Connectivity OK[/green]  catalog={diag['catalog_ms']}ms  chat={diag['chat_ms']}ms  reply={diag['reply']!r}"
        )


@app.command()
def categories():
    """List all 26 supported search categories."""
    from .models import CATEGORY_META

    t = Table(title=f"WideSeek Search Categories ({len(CATEGORY_META)})")
    for col in ("id", "label", "group", "description"):
        t.add_column(col)
    for c in CATEGORY_META:
        t.add_row(c["id"], c["label"], c["group"], c["description"])
    console.print(t)


# --------------------------------------------------------------------------- index & seed
@app.command()
def index(
    urls: list[str] | None = typer.Option(None, help="URL(s) to index"),
    file: Path | None = typer.Option(None, help="text file with one URL per line"),
    feed: list[str] | None = typer.Option(None, help="RSS/Atom feed URL(s)"),
    domain: str | None = typer.Option(None, help="domain to crawl via Common Crawl index + sitemap"),
    sitemap: str | None = typer.Option(None, help="sitemap / site root"),
    max_pages: int = typer.Option(200),
    force: bool = typer.Option(False, help="re-index even if present"),
    concurrency: int = typer.Option(12),
):
    """Index pages into the Qdrant store."""
    setup_logging()
    from .indexing.discovery import commoncrawl_urls, rss_urls, sitemap_urls
    from .indexing.pipeline import IndexingPipeline

    all_urls = list(urls or [])
    if file:
        all_urls += [
            line.strip()
            for line in file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        ]
    if feed:
        for f in feed:
            all_urls += [u for u, _, _ in _async(rss_urls(f, limit=100))]
    if sitemap:
        all_urls += _async(sitemap_urls(sitemap, limit=max_pages * 3))
    if domain:
        all_urls += _async(commoncrawl_urls(domain, limit=max_pages * 3))
        all_urls += _async(sitemap_urls(domain, limit=max_pages * 3))
    if not all_urls:
        console.print("[red]nothing to index: pass --urls/--file/--feed/--domain/--sitemap[/red]")
        raise typer.Exit(1)
    console.print(f"indexing up to {max_pages} of {len(all_urls)} urls ...")
    t = time.time()
    rep = _async(
        IndexingPipeline.get().index_urls(
            all_urls, source="cli", force=force, max_pages=max_pages, concurrency=concurrency
        )
    )
    d = rep.dict()
    console.print_json(json.dumps({**d, "elapsed_total": round(time.time() - t, 1)}, ensure_ascii=False, indent=1))
    console.print(IndexingPipeline.get().store.stats())


@app.command()
def seed(max_pages: int = typer.Option(400, help="max pages per run"), concurrency: int = typer.Option(12)):
    """Index the curated seed sources (config/seeds/*.yaml: feeds, HN top, landmark pages)."""
    setup_logging()
    import httpx

    s = get_settings()
    try:
        r = httpx.post(
            f"http://{s.host}:{s.port}/index/seeds",
            params={"max_pages": max_pages, "concurrency": concurrency},
            timeout=10,
        )
        if r.status_code == 200:
            out = r.json()
            console.print(
                f"[green]delegated to the API server[/green] task_id={out['task_id']} -> GET /index/status/{out['task_id']}"
            )
            return
    except Exception:
        log.debug("API delegation failed; falling back to local indexing", exc_info=True)
    from .indexing.pipeline import IndexingPipeline
    from .indexing.seeds import collect, load_seed_files

    async def run():
        pipe = IndexingPipeline.get()
        await pipe.warm()
        all_urls: list[str] = []
        for seed_item in load_seed_files():
            all_urls += await collect(seed_item)
        all_urls = list(dict.fromkeys(all_urls))
        console.print(f"seed: {len(all_urls)} urls (indexing up to {max_pages})")
        rep = await pipe.index_urls(all_urls, source="seed", max_pages=max_pages, concurrency=concurrency)
        console.print_json(json.dumps(rep.dict(), ensure_ascii=False, indent=1))
        console.print(pipe.store.stats())

    _async(run())


# --------------------------------------------------------------------------- stats
@app.command()
def stats():
    """Show index / store & remote AI statistics."""
    setup_logging("WARNING")
    from .auth import ApiKeyManager
    from .cache import cache_stats
    from .indexing.pipeline import IndexingPipeline

    st = _async(IndexingPipeline.get().warm())
    s = get_settings()
    ai_info = {"configured": s.llm_configured, "base_url": s.llm_base_url, "catalog_url": s.model_catalog_url}
    if s.llm_configured:
        from .llm.client import LLMClient

        ai_info["active_model"] = LLMClient.get().model
    auth_info = {"auth_required": s.auth_required, "managed_keys": len(ApiKeyManager.get().list_keys())}
    console.print_json(
        json.dumps({"store": st, "ai": ai_info, "auth": auth_info, "cache": cache_stats()}, ensure_ascii=False, indent=1)
    )


# --------------------------------------------------------------------------- search, drilldown & answer
@app.command()
def search(
    query: str = typer.Argument(...),
    n: int = typer.Option(10, "--num", "-n"),
    mode: str = typer.Option("auto", help="auto|neural|keyword|fast"),
    category: str | None = typer.Option(None),
    text: bool = typer.Option(False, help="show extracted text"),
    debug: bool = typer.Option(False),
):
    """Search from the command line."""
    from rich.markup import escape

    setup_logging("WARNING")
    from .models import normalize_category
    from .retrieval.orchestrator import Orchestrator, SearchRequest

    t = time.time()
    resp = _async(
        Orchestrator.get().search(
            SearchRequest(
                query=query,
                num_results=n,
                mode=mode,
                category=normalize_category(category),
                include_text=text,
                debug=debug,
            )
        )
    )
    console.print(
        f"[bold]{escape(query)}[/bold]  mode={resp.search_type} providers={resp.providers_used} "
        f"candidates={resp.total_candidates} [dim]{resp.latency_ms}ms[/dim]"
        + (f" timings={resp.timings}" if resp.timings else "")
    )
    if resp.resolved_query:
        console.print(f"[dim]resolved: {escape(str(resp.resolved_query))}[/dim]")
    for i, r in enumerate(resp.results, 1):
        score = r.get("score")
        title_s = escape(str(r.get("title") or "")[:90])
        cat_s = escape(str(r.get("category") or "general"))
        src_s = escape(str(r.get("sources") or []))
        console.print(
            f"[cyan]{i:2d}.[/cyan] [bold]{title_s}[/bold] [dim]{escape(str(r.get('url') or ''))}[/dim] "
            f"[yellow]{score}[/yellow] \\[{cat_s}] {src_s}"
        )
        for hl in (r.get("highlights") or [])[:2]:
            console.print(f"     [dim]{escape(hl[:200])}[/dim]")
        media = r.get("media") or {}
        links = r.get("links") or {}
        m_counts = [f"{k}:{len(v)}" for k, v in media.items() if v]
        c_count = len(links.get("citations") or [])
        s_count = len(links.get("subpages") or [])
        if m_counts or c_count or s_count:
            console.print(
                f"     [green]assets:[/green] {' '.join(m_counts)} citations={c_count} subpages={s_count}"
            )
        if text and r.get("text"):
            console.print(f"     {escape(r['text'][:300].replace(chr(10), ' '))} ...")
    console.print(f"[dim]{(time.time() - t) * 1000:.0f} ms total[/dim]")


@app.command()
def drilldown(
    url: str = typer.Argument(..., help="URL to inspect in depth"),
    query: str | None = typer.Option(None, "--query", "-q", help="optional focus query"),
    subpages: int = typer.Option(4, help="number of child subpages to crawl"),
    summarize: bool = typer.Option(False, help="generate an AI deep-dive summary"),
):
    """Deep drill-down into an original webpage (outline, media, citation links, and subpages)."""
    setup_logging("WARNING")
    from .retrieval.orchestrator import Orchestrator

    res = _async(Orchestrator.get().drilldown(url, query=query, max_subpages=subpages, summarize=summarize))
    page = res["page"]
    console.print(f"[bold]{page['title']}[/bold]  [{page['category']}]  [dim]{page['url']} ({res['latency_ms']}ms)[/dim]")
    console.print(
        f"Outline: {len(page.get('outline') or [])} headings  "
        f"Media: { {k: len(v) for k, v in (page.get('media') or {}).items()} }  "
        f"Citations: {len((page.get('links') or {}).get('citations') or [])}  "
        f"Crawled Subpages: {len(res.get('subpages') or [])}"
    )
    for sp in res.get("subpages") or []:
        console.print(f"  ↳ [cyan]{sp['title'][:80]}[/cyan] [dim]{sp['url']}[/dim]")
    if res.get("summary"):
        console.print(f"\n[bold green]Summary:[/bold green]\n{res['summary']}")


@app.command()
def answer(
    query: str = typer.Argument(...),
    n: int = typer.Option(6, "--num", "-n"),
    model: str | None = typer.Option(None, help="override remote model ID"),
):
    """Search and generate a cited RAG answer using the remote AI server."""
    setup_logging("WARNING")
    from .retrieval.orchestrator import Orchestrator

    async def _run():
        prep = await Orchestrator.get().answer(query, num_results=n)
        client, messages, results = prep["client"], prep["messages"], prep["results"]
        console.print(f"[dim]Search completed in {prep['search_ms']}ms ({len(results)} sources)[/dim]\n")
        async for tok in client.stream(messages, model=model, temperature=0.3, max_tokens=1200):
            console.print(tok, end="", markup=False)
        console.print("\n")
        for i, r in enumerate(results, 1):
            console.print(f"[cyan][{i}][/cyan] {r.get('title')} [dim]{r.get('url')}[/dim]")

    _async(_run())


# --------------------------------------------------------------------------- eval & clean
@blind_app.command("capture")
def blind_capture(questions: Path, output: Path, top_k: int = typer.Option(10, min=1),
                  searxng_url: str | None = typer.Option(None)) -> None:
    """Send only the supplied questions to public search providers, using temporary storage."""
    import subprocess
    import sys

    command = [sys.executable, "-m", "wideseek.eval.capture", str(questions), str(output), "--top-k", str(top_k)]
    if searxng_url:
        command.extend(["--searxng-url", searxng_url])
    raise typer.Exit(subprocess.run(command, check=False).returncode)


@blind_app.command("prepare")
def blind_prepare(snapshot: Path, output: Path, top_k: int = typer.Option(10, min=1),
                 rrf_k: int = typer.Option(60, min=1), seed: int | None = typer.Option(None)) -> None:
    """Write a shuffled review sheet and a separate scoring key into a new directory."""
    from .eval.blind import prepare

    count = prepare(snapshot, output, top_k=top_k, rrf_k=rrf_k, seed=seed)
    console.print(f"{count} items for review")


@blind_app.command("score")
def blind_score(directory: Path) -> None:
    """Score completed human judgments on the shared pool."""
    from .eval.blind import score

    console.print_json(json.dumps(score(directory)))


@app.command("eval")
def eval_(
    mode: str = typer.Option("auto"),
    top_k: int = typer.Option(10),
    judge: bool = typer.Option(False, help="use LLM-as-judge if configured"),
    cases: Path | None = typer.Option(None),
):
    """Run the golden-set evaluation."""
    setup_logging("WARNING")
    from .eval.runner import run_eval

    report = _async(run_eval(cases_file=cases, mode=mode, top_k=top_k, judge=judge))
    console.print_json(json.dumps(report["summary"], indent=1, ensure_ascii=False))
    t = Table(title=f"Per-query (mode={mode}, k={top_k})")
    for col in ("query", "recall", "mrr", "ndcg", "latency"):
        t.add_column(col)
    for c in report["cases"]:
        numbers = [f"{c[key]:.3f}" if c[key] is not None else "n/a" for key in ("recall", "mrr", "ndcg")]
        t.add_row(c["query"], *numbers, str(c["latency_ms"]))
    console.print(t)
    (get_settings().data_dir / "eval_last.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8"
    )


@app.command()
def clean():
    """Delete cache, index and temporary runtime data."""
    import shutil

    s = get_settings()
    for p in (s.cache_dir, s.qdrant_path, s.data_dir / "models"):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            console.print(f"removed {p}")
    for f in (s.data_dir / "bm25_stats.json", s.data_dir / "dedup.pkl"):
        f.unlink(missing_ok=True)


if __name__ == "__main__":
    app()
