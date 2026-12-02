"""Tests for the 26-category taxonomy, media/citation extraction, deep drill-down,
third-party API Key auth, MCP JSON-RPC server, and multi-turn Search Agent."""
from __future__ import annotations

import json

from httpx import ASGITransport, AsyncClient

from wideseek.api.app import app
from wideseek.auth import ApiKeyManager
from wideseek.config import reset_settings
from wideseek.extraction.extractor import extract_html
from wideseek.extraction.fetcher import FetchedPage
from wideseek.indexing.classifier import CategoryClassifier
from wideseek.models import CATEGORIES, guess_category, normalize_category
from wideseek.retrieval.query_understanding import QueryUnderstanding


# --------------------------------------------------------------------------- 1. 26-Category Taxonomy
def test_comprehensive_categories_and_aliases():
    assert len(CATEGORIES) >= 26
    for must in ("people", "jobs", "company", "finance", "legal", "government", "patent", "medical", "education", "audio", "image", "event", "travel"):
        assert must in CATEGORIES

    assert normalize_category("linkedin") == "people"
    assert normalize_category("linkedin profile") == "people"
    assert normalize_category("领英") == "people"
    assert normalize_category("招聘") == "jobs"
    assert normalize_category("求职") == "jobs"
    assert normalize_category("recruitment") == "jobs"
    assert normalize_category("财报") == "finance"
    assert normalize_category("专利") == "patent"


def test_linkedin_and_vertical_url_disambiguation():
    assert guess_category("https://www.linkedin.com/in/satyanadella") == "people"
    assert guess_category("https://www.linkedin.com/jobs/view/39123456") == "jobs"
    assert guess_category("https://www.linkedin.com/company/openai") == "company"
    assert guess_category("https://www.zhipin.com/job_detail/123.html") == "jobs"
    assert guess_category("https://boards.greenhouse.io/anthropic/jobs/123") == "jobs"
    assert guess_category("https://www.sec.gov/ixviewer/ix.html") == "finance"
    assert guess_category("https://www.miit.gov.cn/zwgk/zcwj/index.html") == "government"
    assert guess_category("https://cs.stanford.edu/courses") == "education"
    assert guess_category("https://patents.google.com/patent/US10234567B2") == "patent"
    assert guess_category("https://clinicaltrials.gov/study/NCT01234567") == "medical"

    clf = CategoryClassifier.get()
    assert clf.classify_one("https://startup.ai/careers/ml-engineer", "Senior ML Engineer", "岗位职责与任职要求，薪资待遇优厚") == "jobs"
    assert clf.classify_one("https://lab.org/team/alice", "Alice Zhang", "PhD in Computer Science, Co-founder & CTO") == "people"


def test_qu_routes_jobs_and_people():
    qu = QueryUnderstanding()
    pq_jobs = qu.heuristic("大模型推理工程师 北京 招聘 薪资")
    assert pq_jobs.category == "jobs" and "jobs" in pq_jobs.verticals

    pq_people = qu.heuristic("Sam Altman 领英 个人履历")
    assert pq_people.category == "people" and "people" in pq_people.verticals


# --------------------------------------------------------------------------- 2. Media, Citations & Deep Drill-Down
SAMPLE_HTML = """<!doctype html>
<html lang="zh">
<head>
  <title>vLLM Architecture Overview</title>
  <meta property="og:image" content="https://docs.example.org/assets/arch-cover.png" />
</head>
<body>
  <article>
    <h1>vLLM Architecture</h1>
    <p>vLLM is a high-throughput memory-efficient inference and serving engine for LLMs. It implements PagedAttention to eliminate KV cache fragmentation across GPU blocks and improve serving throughput significantly.</p>
    <h2>Core Components</h2>
    <p>Read the <a href="https://arxiv.org/abs/2309.06180">PagedAttention SOSP Paper</a> and check our <a href="https://github.com/vllm-project/vllm">GitHub Repository</a>.</p>
    <p>Download the <a href="/files/vllm-whitepaper.pdf">Technical Whitepaper PDF</a> or explore <a href="/docs/quickstart">Quickstart Guide</a> and <a href="/docs/quantization">Quantization Docs</a>.</p>
    <img src="/assets/kv-block-diagram.png" alt="KV Cache Block Diagram" width="600" height="320" />
    <iframe src="https://www.youtube.com/embed/dQw4w9WgXcQ" title="vLLM Tech Talk"></iframe>
    <audio src="https://cdn.example.org/podcast/ep1.mp3" title="Episode 1"></audio>
  </article>
</body>
</html>"""

SUBPAGE_HTML = """<!doctype html>
<html><head><title>vLLM Quickstart</title></head>
<body><article><h1>Quickstart Guide</h1><p>Install vLLM with pip install vllm and launch an OpenAI-compatible API server in minutes with offline batched inference support.</p></article></body>
</html>"""


def test_extract_media_citations_subpages_and_outline():
    fp = FetchedPage(
        url="https://docs.example.org/docs/overview",
        final_url="https://docs.example.org/docs/overview",
        status=200,
        content_type="text/html; charset=utf-8",
        body=SAMPLE_HTML.encode("utf-8"),
    )
    ex = extract_html(fp)
    assert ex.ok
    assert any("kv-block-diagram.png" in im["url"] for im in ex.media["images"])
    assert any("youtube.com/embed" in v["url"] for v in ex.media["videos"])
    assert any("ep1.mp3" in a["url"] for a in ex.media["audios"])
    assert any(f["url"].endswith("vllm-whitepaper.pdf") and f["type"] == "pdf" for f in ex.media["files"])
    assert any("arxiv.org/abs/2309.06180" in c["url"] for c in ex.links["citations"])
    assert any("/docs/quickstart" in s["url"] for s in ex.links["subpages"])
    assert len(ex.outline) >= 2 and ex.outline[0]["title"] == "vLLM Architecture"


async def test_drilldown_endpoint_crawls_subpages(respx_mock):
    respx_mock.get("https://docs.example.org/docs/overview").respond(
        200, text=SAMPLE_HTML, headers={"content-type": "text/html"}
    )
    respx_mock.get("https://docs.example.org/docs/quickstart").respond(
        200, text=SUBPAGE_HTML, headers={"content-type": "text/html"}
    )
    respx_mock.get("https://docs.example.org/docs/quantization").respond(
        200, text=SUBPAGE_HTML.replace("Quickstart", "Quantization"), headers={"content-type": "text/html"}
    )

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r = await ac.post("/drilldown", json={"url": "https://docs.example.org/docs/overview", "maxSubpages": 2})
    assert r.status_code == 200
    body = r.json()
    assert "vLLM Architecture" in body["page"]["title"]
    assert len(body["page"]["links"]["citations"]) >= 2
    assert len(body["page"]["media"]["files"]) >= 1
    assert len(body["subpages"]) >= 1
    assert any("Quickstart" in sp["title"] for sp in body["subpages"])


# --------------------------------------------------------------------------- 3. API Key Auth, MCP & Multi-Turn Agent
async def test_third_party_api_key_auth_and_quota(monkeypatch):
    monkeypatch.setenv("WIDESEEK_AUTH_REQUIRED", "true")
    monkeypatch.setenv("WIDESEEK_ADMIN_KEY", "adm-secret")
    reset_settings()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # Unauthenticated call rejected with 401
        r_unauth = await ac.post("/v1/search", json={"query": "hello", "mode": "neural"})
        assert r_unauth.status_code == 401

        # Create a client key with quota=2 via /admin/keys
        r_create = await ac.post(
            "/admin/keys",
            headers={"x-admin-key": "adm-secret"},
            json={"name": "partner-a", "rateLimitRpm": 30, "quotaTotal": 2},
        )
        assert r_create.status_code == 200
        client_key = r_create.json()["key"]
        key_id = r_create.json()["id"]
        assert client_key.startswith("wsk_")

        # Authenticated via Bearer and x-api-key both succeed until quota=2 is hit
        r1 = await ac.post("/mcp", headers={"Authorization": f"Bearer {client_key}"}, json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
        r2 = await ac.post("/mcp", headers={"x-api-key": client_key}, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        r3 = await ac.post("/mcp", headers={"x-api-key": client_key}, json={"jsonrpc": "2.0", "id": 3, "method": "ping"})
        assert r1.status_code == 200
        assert r2.status_code == 200
        tools = [t["name"] for t in r2.json()["result"]["tools"]]
        assert "wideseek_search" in tools and "wideseek_drilldown" in tools
        assert r3.status_code == 429  # quota=2 exceeded on 3rd request

        # Revoke key
        r_rev = await ac.delete(f"/admin/keys/{key_id}", headers={"x-admin-key": "adm-secret"})
        assert r_rev.status_code == 200 and ApiKeyManager.get().list_keys()[0]["active"] is False


async def test_mcp_initialize_and_categories_tool():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        init_r = await ac.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
        )
        assert init_r.status_code == 200
        assert init_r.json()["result"]["serverInfo"]["name"] == "wideseek-mcp"

        call_r = await ac.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "wideseek_categories", "arguments": {}}},
        )
        assert call_r.status_code == 200
        cats_payload = json.loads(call_r.json()["result"]["content"][0]["text"])
        assert len(cats_payload["categories"]) >= 26


async def test_multiturn_agent_chat_and_openai_v1_compat(monkeypatch):
    monkeypatch.setenv("WIDESEEK_API_KEY", "sk-test")
    monkeypatch.setenv("WIDESEEK_BASE_URL", "http://llm.test/v1")
    monkeypatch.setenv("WIDESEEK_LLM_MODEL", "test-model")
    reset_settings()

    from wideseek.llm.client import LLMClient
    from wideseek.retrieval.orchestrator import Orchestrator, SearchResponse

    async def fake_chat_with_tools(self, messages, tools, **kw):
        has_tool_obs = any(m.get("role") == "tool" for m in messages)
        if not has_tool_obs:
            return {
                "content": "检索 vLLM 推理工程师招聘岗位信息",
                "tool_calls": [
                    {
                        "id": "call_job_1",
                        "name": "web_search",
                        "arguments": json.dumps({"query": "vLLM 推理工程师 招聘 薪资"}),
                    }
                ],
                "finish_reason": "tool_calls",
            }
        return {
            "content": "根据检索结果，该岗位要求熟悉 vLLM 与 CUDA 优化 [1]。",
            "tool_calls": [],
            "finish_reason": "stop",
        }

    async def fake_search(self, req):
        return SearchResponse(
            query=req.query,
            results=[
                {
                    "title": "AI Inference Engineer - Job Opening",
                    "url": "https://www.linkedin.com/jobs/view/999",
                    "snippet": "Looking for vLLM and CUDA engineers",
                    "text": "Responsibilities: optimize vLLM KV cache and CUDA kernels.",
                    "category": "jobs",
                    "score": 0.92,
                    "sources": ["searxng:google"],
                    "media": {"files": [{"url": "https://example.org/jd.pdf", "type": "pdf", "title": "JD PDF"}]},
                    "links": {"citations": [{"url": "https://github.com/vllm-project/vllm", "title": "vLLM", "domain": "github.com", "category": "github"}]},
                }
            ],
            providers_used=["searxng:google"],
            latency_ms=12,
        )

    monkeypatch.setattr(LLMClient, "chat_with_tools", fake_chat_with_tools)
    monkeypatch.setattr(Orchestrator, "search", fake_search)

    conv = [
        {"role": "user", "content": "最近有哪些大模型推理框架比较火？"},
        {"role": "assistant", "content": "vLLM 是目前最主流的高吞吐推理引擎之一。"},
        {"role": "user", "content": "帮我看看它相关的招聘岗位要求"},
    ]

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        r_sse = await ac.post("/agent/chat", json={"messages": conv, "stream": True})
        r_oai = await ac.post("/v1/chat/completions", json={"model": "wideseek-agent", "messages": conv, "stream": False})

    assert r_sse.status_code == 200
    events = [json.loads(line[6:]) for line in r_sse.text.split("\n\n") if line.startswith("data: ")]
    types = [e["type"] for e in events]
    assert "step_start" in types and "step_result" in types and "sources" in types and "token" in types and "done" in types
    src_ev = next(e for e in events if e["type"] == "sources")
    assert src_ev["results"][0]["category"] == "jobs"
    assert src_ev["media"]["files"][0]["url"].endswith("jd.pdf")

    assert r_oai.status_code == 200
    oai_body = r_oai.json()
    assert oai_body["object"] == "chat.completion"
    assert "[1]" in oai_body["choices"][0]["message"]["content"]
    assert "https://www.linkedin.com/jobs/view/999" in oai_body["citations"]
