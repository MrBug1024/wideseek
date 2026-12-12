from __future__ import annotations

import datetime as dt

from wideseek.extraction.chunker import chunk_text, make_summary
from wideseek.keywords import english_part, extract_keywords, to_keyword_query
from wideseek.models import ParsedQuery, SearchHit, guess_category
from wideseek.providers.arxiv import build_query
from wideseek.retrieval.fusion import apply_filters, fuse
from wideseek.retrieval.query_understanding import QueryUnderstanding
from wideseek.retrieval.rerank import content_query, make_highlights


# --------------------------------------------------------------------------- chunker
def test_chunk_text_respects_size_and_overlap():
    text = "\n\n".join(("句子。" * 200) for _ in range(5))  # 5 paragraphs x 600 chars
    chunks = chunk_text(text, max_chars=600, overlap=100)
    assert len(chunks) >= 5
    assert all(len(c) <= 620 for c in chunks)
    # consecutive chunks share the overlap
    assert chunks[1].startswith(chunks[0][-100:]) or chunks[0][-50:] in chunks[1]


def test_chunk_text_short():
    assert chunk_text("hello", 600, 100) == []  # too short -> dropped
    assert chunk_text("x" * 200, 600, 100) == ["x" * 200]


def test_make_summary():
    s = make_summary("第一句话。第二句话。第三句话。" * 10, 60)
    assert len(s) <= 70 and s.startswith("第一句话")


# --------------------------------------------------------------------------- keywords
def test_english_part_keeps_phrase_order_and_drops_fillers():
    phrase, terms = english_part("Attention Is All You Need 论文")
    assert phrase == "Attention Is All You Need"
    assert terms == "attention"


def test_extract_keywords_chinese():
    kws = extract_keywords("大模型推理 KV Cache 优化 PagedAttention")
    assert any("推理" in k or "模型" in k for k in kws)
    assert "kv" in kws and "cache" in kws


def test_to_keyword_query():
    assert to_keyword_query("如何用 Python 读取 Excel 文件")  # non-empty


def test_build_query_arxiv():
    assert build_query("Attention Is All You Need 论文") == 'all:%22Attention+Is+All+You+Need%22'
    assert build_query("大模型推理 KV Cache 优化 PagedAttention") == "all:kv+AND+all:cache+AND+all:pagedattention"
    assert build_query("KV cache paged attention") == "all:%22KV+cache+paged+attention%22"
    assert build_query("如何学习") == ""


# --------------------------------------------------------------------------- query understanding
def test_qu_heuristic_zh_docs():
    pq = QueryUnderstanding().heuristic("python asyncio 官方文档")
    assert pq.lang == "zh"
    assert "docs" in pq.verticals
    assert "code" not in pq.verticals


def test_qu_heuristic_academic():
    pq = QueryUnderstanding().heuristic("Attention Is All You Need 论文")
    assert "academic" in pq.verticals and pq.intent == "academic" and pq.category == "research paper"


def test_qu_heuristic_site_operator():
    pq = QueryUnderstanding().heuristic("vllm 性能 site:arxiv.org")
    assert pq.include_domains == ["arxiv.org"]
    assert "site:" not in pq.search_query


def test_qu_heuristic_code():
    pq = QueryUnderstanding().heuristic("rust web 框架 推荐")
    assert "code" in pq.verticals and pq.intent == "code"


def test_qu_heuristic_news_relative_date():
    pq = QueryUnderstanding().heuristic("小米 SU7 最新消息")
    assert pq.intent == "news"
    assert pq.start_date is None  # An inferred news topic does not impose a publication cutoff.
    explicit = QueryUnderstanding().heuristic("published in the past 2 days")
    assert explicit.start_date == dt.date.today() - dt.timedelta(days=2)


# --------------------------------------------------------------------------- fusion
def _hit(url, source, rank, score=0.5, **kw):
    return SearchHit(url=url, title=url, snippet="", source=source, rank=rank, score=score, **kw)


def test_fuse_rrf_prefers_multi_source_hits():
    a = _hit("https://a.com/1", "searxng:bing", 0)
    b = _hit("https://b.com/1", "searxng:bing", 1)
    b2 = _hit("https://b.com/1", "arxiv", 0)  # same URL from two providers
    c = _hit("https://c.com/1", "arxiv", 1)
    out = fuse({"searxng:bing": [a, b], "arxiv": [b2, c]}, ParsedQuery(original="q", search_query="q"), limit=10)
    assert out[0].url == "https://b.com/1"
    assert set(out[0].sources) == {"searxng:bing", "arxiv"}


def test_fuse_dedups_normalized_urls():
    a = _hit("https://www.a.com/x/?utm_source=t", "searxng:bing", 0)
    a2 = _hit("https://a.com/x", "github", 0)
    out = fuse({"p": [a], "q": [a2]}, ParsedQuery(original="q", search_query="q"), limit=10)
    assert len(out) == 1


def test_apply_filters_domains_and_category():
    hits = [_hit("https://arxiv.org/abs/1", "arxiv", 0, category="research paper"), _hit("https://blog.csdn.net/x", "searxng:bing", 1, category="blog")]
    pq = ParsedQuery(original="q", search_query="q", include_domains=["arxiv.org"])
    assert [h.url for h in apply_filters(hits, pq)] == ["https://arxiv.org/abs/1"]
    pq2 = ParsedQuery(original="q", search_query="q", category="research paper", explicit_category=True)
    assert [h.url for h in apply_filters(hits, pq2)] == ["https://arxiv.org/abs/1"]


def test_guess_category():
    assert guess_category("https://arxiv.org/abs/1706.03762") == "research paper"
    assert guess_category("https://github.com/vllm-project/vllm") == "github"
    assert guess_category("https://blog.csdn.net/x") == "blog"
    assert guess_category("https://x.com/a/status/1") == "social"
    assert guess_category("https://example.com/doc.pdf") == "pdf"
    assert guess_category("https://example.com/whatever") == "general"


# --------------------------------------------------------------------------- rerank helpers
def test_content_query_strips_type_cues():
    assert content_query("Attention Is All You Need 论文") == "Attention Is All You Need"
    assert content_query("小米 SU7 最新消息") == "小米 SU7"


def test_make_highlights():
    text = "KV Cache 是大模型推理中显存占用的主要来源之一。PagedAttention 通过分页管理显存。其他无关内容。" * 3
    hls = make_highlights(text, "KV Cache 显存 优化", 300)
    assert hls and "KV Cache" in hls[0]
    assert make_highlights("", "q", 100) == []
