# AGENTS.md

Guidance for coding agents working in this repository.

## What this is

WideSeek — a self-hosted web search API, contents extractor, and agent runtime with
Exa-compatible endpoints (`/v1/search`, `/v1/contents`, `/v1/findSimilar`, `/v1/answer`)
plus an HTTP MCP server. Python 3.12, FastAPI, uv, SQLite, SearXNG.

## Setup

```bash
uv sync --frozen --extra dev
cp .env.example .env   # optional; every setting has a sane default
```

## The four gates (all must pass before a PR)

```bash
uv run ruff check .
uv run mypy wideseek
uv run vulture wideseek --min-confidence 90
uv run pytest -q
```

CI (`.github/workflows/ci.yml`) runs exactly these. Do not weaken them to get a change in:
fix the finding, or add a narrow, commented ignore with the reason.

- **mypy** is strict-optional everywhere; `disallow_untyped_defs` is on for the six core
  packages (`auth`, `sso`, `llm`, `eval`, `agent`, `net_guard`). Prefer narrowing
  (`isinstance`, early return, local variables) over `cast`; never `type: ignore` without a
  reason on the same line.
- **vulture** is tuned to 90% confidence, so unused public API parameters are usually
  false positives — prefix the parameter with `_` and keep the signature stable.
- **Hypothesis** is available for boundary invariants (`tests/test_property_invariants.py`).

## Contracts that must not regress

- Every request model rejects unknown fields (`extra="forbid"`). New models: add them to
  `INPUT_MODELS` in `tests/test_architecture_boundaries.py`.
- `docs/openapi.json` is a pinned snapshot. Regenerate with
  `uv run python scripts/export_openapi.py` and commit the diff when the public API changes.
- All outbound HTTP goes through `wideseek/http.py` (or the explicit allowlist in the
  architecture test: `llm/client.py`, `mcp_server.py`). Domain modules must not import
  `wideseek.api`.
- Public fetches run through `wideseek/net_guard.py` (SSRF guard, redirect re-checks) and
  `respect_robots` defaults to on.
- API keys, auth defaults, and CORS defaults are security decisions — read the comments in
  `wideseek/config.py` before changing them.

## Layout

| Path | Purpose |
| --- | --- |
| `wideseek/api/` | FastAPI app, schemas, console/SSO routes |
| `wideseek/retrieval/` | search orchestration, fusion, rerank, quality filters |
| `wideseek/extraction/` | fetching, HTML/meta extraction, chunking |
| `wideseek/indexing/` | crawl/index pipeline, vector store, seeds |
| `wideseek/providers/` | search providers (SearXNG, neural, arXiv, …) |
| `wideseek/eval/` | golden-set evaluator |
| `tests/` | pytest suite (no network; fixtures isolate `data/`) |

## Search relevance

Ground routing, scores, filtering, and highlights in query/document evidence, structured
provider metadata, or reproducible statistics from corpora independent of the evaluations.
Do not encode topic keywords, synonym lists, publisher reputations, or benchmark examples
as production decisions in code, configuration, prompts, or generated assets. Document
source revisions and transformations for any shipped linguistic data. Keep explicit API
identifiers, provider wire formats, request constraints, and security checks intact.

## Working style

- Conventional Commits, one focused change per commit; Python ≥ 3.12 typing.
- Tests must be deterministic and offline; mock providers/HTTP instead of calling them.
- When a test needs a temp data dir, rely on the autouse `isolated_settings` fixture.
- Never commit `.env`, keys, tokens, or generated `data/` artifacts.
