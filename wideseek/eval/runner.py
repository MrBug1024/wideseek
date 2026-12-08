"""Golden-set evaluation: recall@k, MRR, nDCG@k, domain recall, latency; optional LLM-as-judge."""
from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from urllib.parse import unquote, urlsplit

from ..config import get_settings
from ..utils import url_domain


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
    relevant = case.get("relevant_urls") or []
    domains = [d.lower() for d in (case.get("preferred_domains") or [])]
    hits = 0
    exact_matched: set[int] = set()
    domain_hits = 0
    first_rel = None
    gains = []
    for i, r in enumerate(results[:k], 1):
        u = r.get("url", "")
        rel_idx = next((j for j, ru in enumerate(relevant) if _match_one(u, ru)), None)
        dom = url_domain(u)
        dom_ok = any(dom == d or dom.endswith("." + d) for d in domains) if domains else False
        if rel_idx is not None and rel_idx not in exact_matched:
            exact_matched.add(rel_idx)
            g = 1.0
        elif dom_ok:
            g = 0.5
        else:
            g = 0.0
        if not relevant and not domains:
            g = 0.0
        gains.append(g)
        if g >= 1.0:
            hits += 1
            if first_rel is None:
                first_rel = i
        elif g > 0:
            domain_hits += 1
            if first_rel is None:
                first_rel = i
    if relevant:
        recall = len(exact_matched) / len(relevant)
    elif domains:
        recall = min(1.0, domain_hits / min(k, 5))  # domain-only cases: how many of the top-5 are on preferred domains
    else:
        recall = 0.0
    mrr = (1.0 / first_rel) if first_rel else 0.0
    dcg = sum(g / math.log2(i + 1) for i, g in enumerate(gains, 1))
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    ndcg = dcg / idcg if idcg > 0 else 0.0
    return {"recall": recall, "mrr": mrr, "ndcg": ndcg, "hits": hits, "top_urls": [r.get("url") for r in results[:k]], "top_titles": [r.get("title") for r in results[:k]], "top_snippets": [r.get("snippet") for r in results[:k]]}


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

    cases = cases or load_cases(cases_file)
    orch = Orchestrator.get()
    out_cases = []
    agg = {"recall": 0.0, "mrr": 0.0, "ndcg": 0.0, "latency_ms": 0.0, "judge_ndcg": 0.0, "n": 0}
    for case in cases:
        t = time.time()
        try:
            resp = await orch.search(SearchRequest(query=case["query"], num_results=top_k, mode=mode, category=case.get("category"), language=case.get("language"), include_text=False, debug=True))
            results = resp.results
            lat = resp.latency_ms
        except Exception as e:  # noqa: BLE001
            results, lat = [], 0
            if verbose:
                print(f"  ! {case['query']}: {e}")
        m = evaluate_case(case, results, top_k)
        jn = None
        if judge:
            grades = await llm_judge(case["query"], results, top_k)
            if grades:
                gains = [min(3, max(0, g)) for g in grades]
                dcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(gains, 1))
                idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(sorted(gains, reverse=True), 1))
                jn = dcg / idcg if idcg else 0.0
                m["judge_grades"] = grades
        out_cases.append({"query": case["query"], "category": case.get("category"), **m, "judge_ndcg": jn, "latency_ms": lat, "providers": resp.providers_used if results else [], "wall_ms": int((time.time() - t) * 1000)})
        agg["recall"] += m["recall"]; agg["mrr"] += m["mrr"]; agg["ndcg"] += m["ndcg"]; agg["latency_ms"] += lat; agg["n"] += 1
        if jn is not None:
            agg["judge_ndcg"] += jn
        if verbose:
            print(f"  {case['query'][:40]:40s} recall={m['recall']:.2f} mrr={m['mrr']:.2f} ndcg={m['ndcg']:.2f} {lat}ms")
    n = max(1, agg["n"])
    summary = {"mode": mode, "top_k": top_k, "n_cases": agg["n"], "recall": round(agg["recall"] / n, 4), "mrr": round(agg["mrr"] / n, 4), "ndcg": round(agg["ndcg"] / n, 4), "avg_latency_ms": int(agg["latency_ms"] / n)}
    if judge and agg["judge_ndcg"] > 0:
        summary["judge_ndcg"] = round(agg["judge_ndcg"] / n, 4)
    return {"summary": summary, "cases": out_cases, "timestamp": time.time()}
