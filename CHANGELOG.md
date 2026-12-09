# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.4.1] - 2026-12-09

Audit release: 20 reported issues fixed (`#1`–`#20`), 50 files changed (+4980/−329),
test suite 118 → 258 passing.

### Security

- **SSRF guard for every public fetch surface** (`#1`): only `http`/`https`, port allowlist
  (`80/443` by default), rejects loopback/private/link-local/reserved addresses, re-validates
  each redirect hop, and keeps `example.com`-style targets working. Fake-IP DNS resolvers can
  be allowlisted with `WIDESEEK_FETCH_TRUSTED_RESOLVER_CIDRS`.
- **Developer login disabled by default** (`#2`): requires `WIDESEEK_DEV_LOGIN_ENABLED=true`
  and a loopback transport peer; `X-Forwarded-For`/proxy headers cannot spoof it.
- **Authentication required by default; state endpoints trimmed** (`#8`): anonymous requests
  get `401`; `/health` and `/stats` no longer expose upstream URLs, keys or index counters.

### Fixed

- **Enrichment timeout keeps completed pages** (`#3`): per-URL tasks with one shared deadline;
  a stalled host only loses its own page (`kept 8/10 pages` in the reproduction).
- **Evaluator URL matching** (`#4`): scheme/`www.` insensitive, prefix matches only on path
  segment boundaries, bare domains no longer match the whole site, arXiv version suffixes are
  treated as the same paper.
- **Search cache key and latency** (`#5`): key covers `use_llm`/`skip_qu_llm`/`livecrawl` and
  mode; on a cache hit `latencyMs` is the current request time and the first run is exposed as
  `cachedLatencyMs`.
- **Invalid request bodies return `422`** (`#6`): unknown fields/modes, out-of-range
  `numResults`, or `pageno < 1` are rejected with a field-level `detail.loc` instead of being
  silently coerced.
- **Robots policy actually wired** (`#7`): `respect_robots` reaches all eight fetch call sites;
  default stays `true`.
- **Exa-compatible `/contents` statuses** (`#11`): `[null | "failed"]` became
  `[{"id", "status": "success" | "error", "error"?}]`, in request order, deduplicated.
- **CORS** (`#12`): no middleware by default; `WIDESEEK_CORS_ALLOW_ORIGINS` is a credentialed
  allowlist, `WIDESEEK_CORS_ALLOW_ALL=true` serves anonymous wildcard traffic without
  credentials, and setting both fails validation.
- **5xx responses no longer echo internal exceptions** (`#13`): only
  `{"detail": {"code", "message"}}`; tracebacks stay in the log.
- **Fast mode honors the response cache** (`#17`): removed the `mode != "fast"` bypass.
- **Session cookie `Secure` from transport scheme** (`#18`): `X-Forwarded-Proto` is only
  consulted when `WIDESEEK_TRUST_FORWARDED_PROTO=true`.
- **`/v1/answer` defaults to JSON** (`#19`): SSE requires `stream: true`, matching OpenAI
  client conventions.
- **Docs surface** (`#20`): Swagger at `/api/docs`, ReDoc at `/api/redoc`, schema at
  `/openapi.json`; the SPA keeps `/docs`; README now states that SearXNG is the primary search
  source and documents the default port plus `WIDESEEK_PORT`/`--port`.

### Changed

- **API keys stored in SQLite/WAL** (`#9`): `api_keys.db` with an `api_key_hits` sliding
  window; quota is settled after a successful response; legacy `api_keys.json` is imported once
  and renamed `.migrated`.
- **Static environment keys obey scope/RPM/quota** (`#10`): configured through
  `WIDESEEK_CLIENT_API_KEY_*`.
- **Silent exception swallowing removed** (`#14`): 26 pass-only handlers now log with
  tracebacks (debug for expected parse failures, warning for degradable paths, error for
  configuration faults such as an unwritable key-vault secret); an AST test guards the four
  core modules and the whole package against new pass-only handlers.
- **Neutral defaults for forks** (`#17`): `OIDC_ISSUER` defaults to empty (SSO disabled until
  configured), dev-login defaults to `dev@localhost`, `.env.example` no longer points at
  vendor domains.
- **API key metering** and `cachedLatencyMs` are reflected in OpenAPI.

### Added

- MIT `LICENSE` file matching `pyproject` metadata (`#15`).
- GitHub Actions workflow (ruff + smoke import + pytest), `uv.lock` (95 packages) and upper
  bounds for key dependencies (`#16`).
- Regression suites: SSRF/net-guard, enrichment partial results, evaluator matcher, cache
  semantics, input validation, robots wiring, contents contract, CORS, error sanitization,
  key-store concurrency, cookie security, answer defaults, docs surface, exception-logging
  guard.

### Breaking / upgrade notes

1. **Authentication is required by default** — set `WIDESEEK_AUTH_REQUIRED=false` for local
   single-user setups, or provision `WIDESEEK_CLIENT_API_KEYS` / console keys.
2. **Dev login is off** — enable with `WIDESEEK_DEV_LOGIN_ENABLED=true` (loopback only).
3. **CORS is off** — configure `WIDESEEK_CORS_ALLOW_ORIGINS` for browser clients.
4. **`/v1/answer` is non-streaming by default** — send `stream: true` for SSE.
5. **`/contents` statuses changed shape** — update clients that parse the old `"failed"`
   string.
6. **`latencyMs` means current request time on cache hits**; first-run latency moved to
   `cachedLatencyMs`.
7. **Docs moved**: schema at `/openapi.json`, UI at `/api/docs`; `/docs` remains the SPA.
8. **Key store migration** happens automatically on first start; back up `data/` before
   rolling back.
9. **Install with `uv sync --frozen`** (as CI does) for reproducible environments.

### Verification

- `ruff` clean, `pytest -q`: **258 passed** on Linux/Python 3.12.
- Upstream CI: push run `48245190164` and PR run `48245065687` successful.
- Per-issue acceptance screenshots and recordings are linked from `#1`–`#20`; batch reports
  live under `reports/`.

[0.4.1]: https://github.com/MrBug1024/wideseek/releases/tag/v0.4.1
