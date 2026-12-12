"""Golden-set evaluation: recall@k, MRR, nDCG@k, domain recall, latency; optional LLM-as-judge."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..config import get_settings
from ..utils import url_domain
from .metrics import document_id, ndcg_at_k


def load_cases(path: Path | None = None) -> list[dict]:
    s = get_settings()
    files = [path] if path else sorted(Path(s.eval_dir).glob("*.jsonl"))
    cases = []
    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                cases.append(json.loads(line))
    return cases


def _match(url: str, relevant: list[str]) -> bool:
    return any(_match_one(url, r) for r in relevant)


def _canonical(url: str) -> tuple[str, str]:
    """Return ``(host, path)`` with scheme, fragment, ``www.``, duplicate slashes and trailing
    slash removed so ``http`` vs ``https`` or ``www.`` variants compare equal."""
    parts = urlsplit(url.strip())
    host = (parts.hostname or "").lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    path = re.sub(r"/+", "/", unquote(parts.path or "/")).rstrip("/") or "/"
    return host, path


def _match_one(url: str, ref: str) -> bool:
    """True when ``url`` is the reference page or a sub-page of it.

    Scheme is ignored (many golden entries record ``http`` while providers return ``https``) and
    the URL query/fragment never decides a match. Prefix matching is restricted to path-segment
    boundaries, so ``/post`` matches ``/post/part-2`` but not ``/postmortem``.
    """
    uh, up = _canonical(url)
    rh, rp = _canonical(ref)
    if uh != rh:
        return False
    if up == rp:
        return True
    short, long_ = (up, rp) if len(up) <= len(rp) else (rp, up)
    # Root references ("https://example.com") must not swallow every page of the site.
    if short == "/":
        return False
    if long_.startswith(short + "/"):
        return True
    # Versioned identifiers: arXiv 2309.06180 and 2309.06180v1 are the same paper.
    if not long_.startswith(short):
        return False
    rest = long_[len(short):]
    return bool(re.match(r"v\d+(?:/|$)", rest))


def evaluate_case(case: dict, results: list[dict], k: int) -> dict:
    """Score judged pages once. Domain coverage is a separate diagnostic."""
    references = {document_id(url) for url in case.get("relevant_urls") or []}
    domains = {d.lower() for d in case.get("preferred_domains") or []}
    matched: set[str] = set()
    grades: list[int] = []
    domain_hits = 0
    for result in results[:k]:
        url = result.get("url") or ""
        doc = document_id(url)
        relevant = doc in references and doc not in matched
        grades.append(int(relevant))
        if relevant:
            matched.add(doc)
        host = url_domain(url)
        domain_hits += any(host == domain or host.endswith("." + domain) for domain in domains)
    first = next((i for i, grade in enumerate(grades, 1) if grade), None)
    return {
        "recall": len(matched) / len(references) if references else None,
        "mrr": (1.0 / first if first else 0.0) if references else None,
        "ndcg": ndcg_at_k(grades, [1] * min(k, len(references)), k) if references else None,
        "hits": len(matched), "domain_hit_at_k": bool(domain_hits) if domains else None,
        "top_urls": [r.get("url") for r in results[:k]],
        "top_titles": [r.get("title") for r in results[:k]],
        "top_snippets": [r.get("snippet") for r in results[:k]],
    }


async def llm_judge(query: str, results: list[dict], k: int = 10) -> list[int] | None:
    """Grade top-k results 0..3 for relevance with the configured LLM (graded nDCG)."""
    from ..llm.client import LLMClient

    if not LLMClient.available():
        return None
    items = "\n".join(f"[{i}] {r.get('title')}\n    {(r.get('snippet') or (r.get('highlights') or [''])[0] if isinstance(r.get('highlights'), list) else r.get('snippet') or '')[:200]}\n    {r.get('url')}" for i, r in enumerate(results[:k], 1))
    prompt = f"Query: {query}\n\nRate each search result 0-3 for how well it answers the query (3 = directly answers with authoritative content, 2 = relevant, 1 = tangential, 0 = irrelevant). Return JSON {{\"grades\": [..]}} with {min(k, len(results))} integers.\n\nResults:\n{items}"
    data = await LLMClient.get().chat_json(
        [{"role": "system", "content": "Output strict JSON only."}, {"role": "user", "content": prompt}],
        temperature=0.0,
        timeout=40.0,
        max_tokens=200,
        enable_thinking=False,
    )
    g = (data or {}).get("grades")
    return [int(x) for x in g] if isinstance(g, list) and g else None


async def run_eval(cases: list[dict] | None = None, cases_file: Path | None = None, mode: str = "auto", top_k: int = 10, judge: bool = False, verbose: bool = True) -> dict:
    from ..retrieval.orchestrator import Orchestrator, SearchRequest

    if top_k < 1:
        raise ValueError("top_k must be positive")
    cases = load_cases(cases_file) if cases is None else cases
    orch = Orchestrator.get()
    out_cases = []
    for case in cases:
        start = time.monotonic()
        providers: list[str] = []
        failed = False
        try:
            resp = await orch.search(SearchRequest(query=case["query"], num_results=top_k, mode=mode, category=case.get("category"), language=case.get("language"), include_text=False, debug=True))
            results = resp.results
            providers = resp.providers_used
            lat = resp.latency_ms
        except Exception:  # noqa: BLE001 - a failed query is a measured miss
            results, failed = [], True
            lat = int((time.monotonic() - start) * 1000)
        metrics = evaluate_case(case, results, top_k)
        if judge:
            grades = await llm_judge(case["query"], results, top_k) if results else []
            metrics["judge_direct_at_3"] = any(g == 3 for g in grades[:3]) if grades is not None else None
            metrics["judge_grades"] = grades
        out_cases.append({"query": case["query"], "category": case.get("category"), **metrics,
                          "latency_ms": lat, "providers": providers, "failed": failed,
                          "wall_ms": int((time.monotonic() - start) * 1000)})
        if verbose:
            print(f"  {case['query'][:40]:40s} hits={metrics['hits']} {lat}ms")
    def mean(field: str) -> float | None:
        values = [row[field] for row in out_cases if row.get(field) is not None]
        return round(sum(values) / len(values), 4) if values else None

    summary = {"metrics_version": 2, "mode": mode, "top_k": top_k, "n_cases": len(cases),
               "n_reference_cases": sum(row["recall"] is not None for row in out_cases),
               "n_domain_cases": sum(row["domain_hit_at_k"] is not None for row in out_cases),
               "failures": sum(row["failed"] for row in out_cases),
               "avg_latency_ms": int(mean("latency_ms") or 0),
               **{name: mean(name) for name in ("recall", "mrr", "ndcg", "domain_hit_at_k")}}
    if judge:
        summary["judge_direct_at_3"] = mean("judge_direct_at_3")
    return {"summary": summary, "cases": out_cases, "timestamp": time.time()}
