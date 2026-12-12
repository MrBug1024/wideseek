"""Deep vertical direct search providers (zero API keys, structured JSON, <1.8s latency).

Uncovers deeply buried primary documents that surface web SERPs miss or bury:
- JuejinProvider: Chinese deep technical engineering articles & architecture write-ups
- GithubIssuesProvider: Deep GitHub Issues, PRs & RFC/PEP tracking threads
- PackageRegistryProvider: Official PyPI / npm / crates.io package specs, docs & upstream repos
- CrossRefProvider: Global DOI scholarly, conference & technical report registry
- ArchiveOrgProvider: Internet Archive full-text & historical PDF/whitepaper repository
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import re
from datetime import UTC
from typing import Any
from urllib.parse import quote

from ..cache import cache_get, cache_set
from ..http import fetch_json, get_client
from ..keywords import content_terms, english_part, english_variant, is_chinese, web_query
from ..models import ParsedQuery, SearchHit
from ..net_guard import check_url_static
from ..utils import strip_html, url_domain
from .base import SearchProvider, to_iso_date

log = logging.getLogger("wideseek.providers.deep_sources")

_CHROME_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/126.0.0.0 Safari/537.36"
)
_BOT_UA = "WideSeekBot/0.5 (https://github.com/wideseek; contact@wideseek.local)"


def _passes_anchor_precheck(pq: ParsedQuery, title: str, snippet: str, url: str = "") -> bool:
    """Fast provider-side pre-filter so vertical APIs never inject unrelated partial matches."""
    from ..retrieval.quality import _NON_ALNUM_CJK_RE, _anchor_matches_text, extract_query_anchors

    spec = extract_query_anchors(pq)
    if not spec.distinctive_terms:
        return True
    blob = f"{title} {snippet} {url}".lower()
    norm_blob = _NON_ALNUM_CJK_RE.sub("", blob)
    matched = [d for d in spec.distinctive_terms if _anchor_matches_text(d, blob, norm_blob)]
    if not matched:
        return False
    if len(spec.distinctive_terms) >= 2 and not spec.is_comparison_query and len(matched) == 1:
        if re.fullmatch(r"[\u4e00-\u9fff]{2}", matched[0]):
            return False
    return True


class JuejinProvider(SearchProvider):
    """Chinese deep technical engineering blogs & architecture posts via Juejin search API."""

    name = "juejin"
    vertical = "code"

    def __init__(self, timeout: float = 4.5):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        if pq.lang and pq.lang != "zh" and not re.search(r"[\u4e00-\u9fff]", pq.search_query):
            return []
        q = web_query(pq.search_query, max_words=6)
        if not q:
            return []
        ck = "juejin:v1:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        cached = cache_get(ck)
        if isinstance(cached, list):
            rows = cached
        else:
            try:
                hc = await get_client()
                r = await hc.post(
                    "https://api.juejin.cn/search_api/v1/search",
                    json={"key_word": q, "search_type": 2, "cursor": "0", "limit": min(max(limit, 8), 15)},
                    headers={"User-Agent": _CHROME_UA, "Content-Type": "application/json"},
                    timeout=self.timeout,
                )
                if r.status_code != 200:
                    return []
                payload = r.json()
                rows = payload.get("data") or []
            except Exception as e:  # noqa: BLE001
                log.debug("juejin search failed for %r: %s", q, e)
                return []
            if rows:
                cache_set(ck, rows, 3600)

        hits: list[SearchHit] = []
        n = max(len(rows), 1)
        for i, entry in enumerate(rows):
            if not isinstance(entry, dict):
                continue
            result_model = entry.get("result_model")
            model: dict[str, Any] = result_model if isinstance(result_model, dict) else entry
            article_info = model.get("article_info")
            info: dict[str, Any] = article_info if isinstance(article_info, dict) else {}
            aid = info.get("article_id") or model.get("article_id")
            title = strip_html(info.get("title") or model.get("title") or "").strip()
            brief = strip_html(info.get("brief_content") or model.get("brief_content") or "").strip()
            if not aid or not title:
                continue
            url = f"https://juejin.cn/post/{aid}"
            if not _passes_anchor_precheck(pq, title, brief, url):
                continue
            author_info = model.get("author_user_info")
            author = author_info.get("user_name") if isinstance(author_info, dict) else None
            tags = [t.get("tag_name") for t in (model.get("tags") or []) if isinstance(t, dict) and t.get("tag_name")]
            ctime = info.get("ctime")
            pub = None
            if ctime and str(ctime).isdigit():
                from datetime import datetime

                try:
                    pub = datetime.fromtimestamp(int(ctime), tz=UTC).date()
                except Exception:
                    pub = None
            diggs = info.get("digg_count") or 0
            hits.append(
                SearchHit(
                    url=url,
                    title=title[:220],
                    snippet=brief[:420],
                    source="juejin",
                    score=1.0 - i / (n + 1),
                    rank=len(hits),
                    published_date=pub,
                    category="blog",
                    lang="zh",
                    author=author,
                    extra={"points": diggs, "topics": tags[:6]},
                )
            )
            if len(hits) >= limit:
                break
        if hits:
            log.info("juejin: %d hits for %r", len(hits), q)
        return hits


class GithubIssuesProvider(SearchProvider):
    """Deep GitHub Issues & PRs search — uncovers bug tracebacks, RFC/PEP threads, and buried technical specs."""

    name = "github_issues"
    vertical = "code"

    def __init__(self, token: str | None = None, timeout: float = 4.8):
        self.timeout = timeout
        self._headers = {"Accept": "application/vnd.github+json", "User-Agent": _BOT_UA}
        if token:
            self._headers["Authorization"] = f"Bearer {token}"

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            q = content_terms(cand, 5)
            if q and len(q) >= 3:
                break
        if not q:
            return []
        ck = f"gh_iss:v1:{q}:{limit}"
        data = await fetch_json(
            "https://api.github.com/search/issues",
            params={"q": q, "per_page": min(limit, 10)},
            headers=self._headers,
            timeout=self.timeout,
            retries=0,
            cache_key=ck,
            cache_ttl=3600,
        )
        items = (data or {}).get("items") or []
        if not items:
            return []
        hits: list[SearchHit] = []
        n = max(len(items), 1)
        for i, it in enumerate(items):
            url = (it.get("html_url") or "").strip()
            title = (it.get("title") or "").strip()
            if not url.startswith("http") or not title:
                continue
            body = strip_html((it.get("body") or "")[:500])
            if not _passes_anchor_precheck(pq, title, body, url):
                continue
            comments = it.get("comments") or 0
            state = it.get("state") or ""
            repo_api = it.get("repository_url") or ""
            repo_slug = "/".join(repo_api.rstrip("/").split("/")[-2:]) if "/repos/" in repo_api else ""
            full_title = f"{title} · {repo_slug}" if repo_slug and repo_slug.lower() not in title.lower() else title
            hits.append(
                SearchHit(
                    url=url,
                    title=full_title[:220],
                    snippet=(body[:380] or f"GitHub Issue/PR ({state}, {comments} comments) in {repo_slug}"),
                    source="github_issues",
                    score=1.0 - i / (n + 1),
                    rank=len(hits),
                    published_date=to_iso_date(it.get("updated_at") or it.get("created_at")),
                    category="qa" if "/issues/" in url else "github",
                    lang="en",
                    author=(it.get("user") or {}).get("login"),
                    extra={"comments": comments},
                )
            )
            if len(hits) >= limit:
                break
        if hits:
            log.info("github_issues: %d hits for %r", len(hits), q)
        return hits


class PackageRegistryProvider(SearchProvider):
    """Direct package metadata & official docs discovery across PyPI, npm, and crates.io."""

    name = "packages"
    vertical = "code"

    def __init__(self, timeout: float = 4.2):
        self.timeout = timeout

    async def _pypi_lookup(self, pkg_name: str) -> SearchHit | None:
        clean = re.sub(r"[^a-zA-Z0-9_.\-]", "", pkg_name).strip("-._").lower()
        if len(clean) < 2:
            return None
        data = await fetch_json(
            f"https://pypi.org/pypi/{quote(clean)}/json",
            headers={"User-Agent": _BOT_UA},
            timeout=min(self.timeout, 3.2),
            retries=0,
            cache_key=f"pypi:v1:{clean}",
            cache_ttl=3600 * 12,
        )
        info = (data or {}).get("info") if isinstance(data, dict) else None
        if not isinstance(info, dict) or not info.get("name"):
            return None
        proj_urls = info.get("project_urls") or {}
        docs_u = (
            proj_urls.get("Documentation")
            or proj_urls.get("Docs")
            or info.get("docs_url")
            or info.get("home_page")
        )
        repo_u = proj_urls.get("Source") or proj_urls.get("Repository") or proj_urls.get("GitHub")
        url = info.get("package_url") or f"https://pypi.org/project/{info['name']}/"
        summary = (info.get("summary") or "").strip()
        ver = info.get("version") or ""
        citations = []
        for label, cu in (("Official Docs", docs_u), ("Source Repository", repo_u)):
            if isinstance(cu, str) and cu.startswith("http"):
                citations.append({"url": cu, "title": f"{info['name']} {label}", "domain": cu.split("/")[2]})
        return SearchHit(
            url=url,
            title=f"{info['name']} {ver} · PyPI".strip(),
            snippet=f"{summary} (PyPI package {info['name']} v{ver})".strip()[:400],
            source="packages",
            score=0.95,
            rank=0,
            category="github",
            lang="en",
            author=info.get("author"),
            links={"citations": citations} if citations else None,
            extra={"homepage": docs_u or repo_u, "license": info.get("license")},
        )

    async def _npm_search(self, q: str, limit: int) -> list[SearchHit]:
        data = await fetch_json(
            "https://registry.npmjs.org/-/v1/search",
            params={"text": q, "size": min(limit, 5)},
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=0,
            cache_key=f"npm:v1:{q}:{limit}",
            cache_ttl=3600 * 6,
        )
        objs = (data or {}).get("objects") or []
        out: list[SearchHit] = []
        for i, obj in enumerate(objs[:limit]):
            pkg = obj.get("package") or {}
            name = pkg.get("name")
            if not name:
                continue
            links = pkg.get("links") or {}
            url = links.get("npm") or f"https://www.npmjs.com/package/{name}"
            desc = (pkg.get("description") or "").strip()
            ver = pkg.get("version") or ""
            cites = [
                {"url": links[k], "title": f"{name} {k}", "domain": links[k].split("/")[2]}
                for k in ("homepage", "repository")
                if isinstance(links.get(k), str) and links[k].startswith("http")
            ]
            out.append(
                SearchHit(
                    url=url,
                    title=f"{name} ({ver}) · npm",
                    snippet=f"{desc} [npm package {name}]"[:400],
                    source="packages",
                    score=0.90 - 0.05 * i,
                    rank=i,
                    published_date=to_iso_date(pkg.get("date")),
                    category="github",
                    lang="en",
                    links={"citations": cites} if cites else None,
                )
            )
        return out

    async def _crates_search(self, q: str, limit: int) -> list[SearchHit]:
        data = await fetch_json(
            "https://crates.io/api/v1/crates",
            params={"q": q, "per_page": min(limit, 5)},
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=0,
            cache_key=f"crates:v1:{q}:{limit}",
            cache_ttl=3600 * 6,
        )
        crates = (data or {}).get("crates") or []
        out: list[SearchHit] = []
        for i, cr in enumerate(crates[:limit]):
            name = cr.get("name")
            if not name:
                continue
            url = f"https://crates.io/crates/{name}"
            desc = (cr.get("description") or "").strip()
            ver = cr.get("max_stable_version") or cr.get("max_version") or ""
            cites = [
                {"url": cr[k], "title": f"{name} {k}", "domain": cr[k].split("/")[2]}
                for k in ("documentation", "repository", "homepage")
                if isinstance(cr.get(k), str) and cr[k].startswith("http")
            ]
            out.append(
                SearchHit(
                    url=url,
                    title=f"{name} ({ver}) · crates.io",
                    snippet=f"{desc} [Rust crate {name}]"[:400],
                    source="packages",
                    score=0.90 - 0.05 * i,
                    rank=i,
                    published_date=to_iso_date(cr.get("updated_at")),
                    category="github",
                    lang="en",
                    links={"citations": cites} if cites else None,
                )
            )
        return out

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        terms = content_terms(pq.search_query, 3) or content_terms(english_variant(pq.search_query), 3)
        if not terms:
            return []
        first_tok = terms.split()[0]
        # Ask each registry for evidence. A package may exist in any ecosystem,
        # including one the caller did not name. The provider deadline bounds fan-out.
        tasks = (self._pypi_lookup(first_tok), self._npm_search(terms, min(limit, 4)),
                 self._crates_search(terms, min(limit, 4)))
        res = await asyncio.gather(*tasks, return_exceptions=True)
        hits: list[SearchHit] = []
        for r in res:
            if isinstance(r, SearchHit):
                if _passes_anchor_precheck(pq, r.title, r.snippet, r.url):
                    hits.append(r)
            elif isinstance(r, list):
                for h in r:
                    if _passes_anchor_precheck(pq, h.title, h.snippet, h.url):
                        hits.append(h)
        for idx, h in enumerate(hits):
            h.rank = idx
        return hits[:limit]


class CrossRefProvider(SearchProvider):
    """Global DOI scholarly & technical specification metadata search via CrossRef REST API."""

    name = "crossref"
    vertical = "academic"

    def __init__(self, mailto: str | None = None, timeout: float = 4.8):
        self.mailto = mailto
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = ""
        for cand in [pq.search_query] + list(pq.neural_queries or []) + [english_variant(pq.search_query)]:
            phrase, terms = english_part(cand)
            if len(phrase.split()) >= 2 and not is_chinese(cand):
                q = phrase
            elif terms:
                q = terms
            if q:
                break
        if not q:
            return []
        params: dict = {
            "query.bibliographic": q,
            "rows": min(limit, 10),
            "select": "DOI,title,URL,abstract,author,published,is-referenced-by-count,container-title,resource",
        }
        if self.mailto:
            params["mailto"] = self.mailto
        data = await fetch_json(
            "https://api.crossref.org/works",
            params=params,
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=0,
            cache_key=f"xref:v2:{q}:{limit}",
            cache_ttl=3600 * 6,
        )
        items = ((data or {}).get("message") or {}).get("items") or []
        hits: list[SearchHit] = []
        n = max(len(items), 1)
        for i, it in enumerate(items):
            titles = it.get("title") or []
            title = strip_html(titles[0] if titles else "").strip()
            doi = (it.get("DOI") or "").strip()
            if not title or not doi:
                continue
            url = f"https://doi.org/{doi}"
            # resource.primary.URL is the publisher-deposited landing page. The
            # resolver can negotiate a machine-readable metadata representation.
            resource = it.get("resource")
            primary = resource.get("primary") if isinstance(resource, dict) else None
            landing = primary.get("URL") if isinstance(primary, dict) else None
            if isinstance(landing, str):
                try:
                    landing = check_url_static(landing)
                except ValueError:
                    landing = None
                if landing:
                    host = url_domain(landing)
                    if not pq.include_domains or any(host == d or host.endswith("." + d) for d in pq.include_domains):
                        url = landing
            abstract = strip_html(it.get("abstract") or "").strip()
            cites = it.get("is-referenced-by-count") or 0
            containers = it.get("container-title") or []
            venue = containers[0] if containers else ""
            snippet = abstract[:500] or f"{venue} · DOI: {doi} · Cited by {cites}".strip(" ·")
            if not _passes_anchor_precheck(pq, title, snippet, url):
                continue
            authors = [
                f"{a.get('given', '')} {a.get('family', '')}".strip()
                for a in (it.get("author") or [])[:6]
                if isinstance(a, dict)
            ]
            date_parts = (((it.get("published") or {}).get("date-parts")) or [[]])[0]
            pub_str = None
            if date_parts and isinstance(date_parts[0], int):
                y = date_parts[0]
                m = date_parts[1] if len(date_parts) > 1 else 1
                d = date_parts[2] if len(date_parts) > 2 else 1
                pub_str = f"{y:04d}-{m:02d}-{d:02d}"
            hits.append(
                SearchHit(
                    url=url,
                    title=title[:240],
                    snippet=snippet,
                    source="crossref",
                    score=1.0 - i / (n + 1),
                    rank=len(hits),
                    published_date=to_iso_date(pub_str),
                    category="research paper",
                    lang="en",
                    author=", ".join(a for a in authors if a)[:180] or None,
                    extra={"doi": doi, "citations": cites, "venue": venue or None},
                )
            )
            if len(hits) >= limit:
                break
        if hits:
            log.info("crossref: %d hits for %r", len(hits), q)
        return hits


class ArchiveOrgProvider(SearchProvider):
    """Internet Archive full-text & document repository search (buried PDFs, reports, whitepapers, books)."""

    name = "archive_org"
    vertical = "archive"

    def __init__(self, timeout: float = 4.8):
        self.timeout = timeout

    async def search(self, pq: ParsedQuery, limit: int) -> list[SearchHit]:
        q = web_query(pq.search_query, max_words=6)
        if not q or len(q) < 3:
            return []
        ck = "ia:v1:" + hashlib.md5(f"{q}:{limit}".encode()).hexdigest()
        data = await fetch_json(
            "https://archive.org/advancedsearch.php",
            params={
                "q": f'({q}) AND mediatype:(texts OR web OR data)',
                "fl[]": ["identifier", "title", "description", "date", "creator"],
                "rows": min(limit, 8),
                "page": 1,
                "output": "json",
            },
            headers={"User-Agent": _BOT_UA},
            timeout=self.timeout,
            retries=0,
            cache_key=ck,
            cache_ttl=3600 * 6,
        )
        docs = ((data or {}).get("response") or {}).get("docs") or []
        hits: list[SearchHit] = []
        n = max(len(docs), 1)
        for i, doc in enumerate(docs):
            ident = (doc.get("identifier") or "").strip()
            raw_title = doc.get("title")
            if isinstance(raw_title, list):
                raw_title = raw_title[0] if raw_title else ""
            title = strip_html(str(raw_title or "")).strip()
            if not ident or not title:
                continue
            raw_desc = doc.get("description")
            if isinstance(raw_desc, list):
                raw_desc = " ".join(str(x) for x in raw_desc[:2])
            desc = strip_html(str(raw_desc or "")).strip()
            url = f"https://archive.org/details/{quote(ident)}"
            if not _passes_anchor_precheck(pq, title, desc, url):
                continue
            creator = doc.get("creator")
            if isinstance(creator, list):
                creator = ", ".join(str(x) for x in creator[:3])
            hits.append(
                SearchHit(
                    url=url,
                    title=f"{title} · Internet Archive"[:220],
                    snippet=(desc[:400] or f"Archived document/text on Internet Archive ({ident})"),
                    source="archive_org",
                    score=1.0 - i / (n + 1),
                    rank=len(hits),
                    published_date=to_iso_date(str(doc.get("date") or "")[:10] or None),
                    category="pdf" if pq.category == "pdf" else "general",
                    author=str(creator)[:120] if creator else None,
                )
            )
            if len(hits) >= limit:
                break
        if hits:
            log.info("archive_org: %d hits for %r", len(hits), q)
        return hits
