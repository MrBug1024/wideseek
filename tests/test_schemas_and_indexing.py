from __future__ import annotations

from wideseek.api.schemas import ContentsRequestIn, FindSimilarRequestIn, SearchRequestIn
from wideseek.indexing.classifier import CategoryClassifier
from wideseek.indexing.embedder import BM25SparseEncoder, tokenize
from wideseek.indexing.store import PageDoc, VectorStore
from wideseek.models import SearchHit
from wideseek.retrieval.rerank import lexical_score, rerank
from wideseek.utils import stable_uuid


def test_schemas_exa_camelcase():
    r = SearchRequestIn.model_validate(
        {
            "query": "q",
            "numResults": 5,
            "category": "paper",
            "includeDomains": ["arxiv.org"],
            "contents": {"text": {"maxCharacters": 500}},
            "type": "neural",
            "useAutoprompt": True,
        }
    )
    internal = r.to_internal()
    assert internal.num_results == 5
    assert internal.category == "research paper"
    assert internal.include_domains == ["arxiv.org"]
    assert internal.include_text and internal.text_max_chars == 500
    assert internal.mode == "neural"
    assert internal.use_llm is True


def test_schemas_snake_case_defaults():
    r = SearchRequestIn(query="q")
    internal = r.to_internal()
    assert internal.mode == "auto" and internal.num_results == 10 and internal.rerank is True


def test_contents_request():
    c = ContentsRequestIn(urls=["https://a.com"], text={"maxCharacters": 100})
    assert c.text.max_characters == 100


def test_find_similar_requires_url_or_text():
    assert FindSimilarRequestIn(url="https://a.com").url


def test_tokenizer_chinese_and_english():
    toks = tokenize("大模型推理 KV Cache 优化 https://x.com the")
    assert "大模型" in toks or "模型" in toks
    assert "cache" in toks
    assert "the" not in toks and "https" not in toks and "大" not in toks


def test_bm25_sparse_encoder(tmp_path):
    enc = BM25SparseEncoder(tmp_path / "stats.json")
    out = enc.encode(["大模型 KV Cache 优化", "rust web framework"])
    assert len(out) == 2 and out[0].indices and out[0].values
    rare = enc._id("pagedattentionxyz")
    common = enc._id("model")
    assert enc.idf(rare) > enc.idf(common)


async def test_vector_store_bm25_sparse_without_local_models():
    store = VectorStore.get()
    assert store.vector_mode == "bm25_sparse"
    docs = [
        PageDoc(
            url="https://example.org/pagedattention",
            title="PagedAttention: Efficient KV Cache Memory Management",
            text="PagedAttention partitions the KV cache into fixed-size blocks to eliminate memory fragmentation in vLLM.",
            chunks=["PagedAttention partitions the KV cache into fixed-size blocks to eliminate memory fragmentation in vLLM."],
            category="research paper",
            lang="en",
        ),
        PageDoc(
            url="https://example.org/cooking",
            title="Best Chocolate Cake Recipe",
            text="Bake flour, cocoa powder, eggs and butter at 180 degrees for 35 minutes.",
            chunks=["Bake flour, cocoa powder, eggs and butter at 180 degrees for 35 minutes."],
            category="blog",
            lang="en",
        ),
    ]
    n = await store.upsert_pages(docs)
    assert n == 2
    rows = await store.search_pages("KV cache PagedAttention vLLM", limit=5)
    assert rows and rows[0][0]["url"] == "https://example.org/pagedattention"
    assert store.stats()["pages"] == 2


def test_zero_model_category_classifier():
    clf = CategoryClassifier.get()
    cats = clf.classify_batch(
        [
            ("https://arxiv.org/abs/2309.06180", "vLLM Paper", "Abstract"),
            ("https://acme.io/docs/quickstart", "Quickstart", "API reference parameters and return value"),
            ("https://mysite.org/p/1", "New Study", "Abstract: We propose an ablation study on NeurIPS benchmark preprint."),
        ]
    )
    assert cats == ["research paper", "documentation", "research paper"]


async def test_lexical_rerank_orders_relevant_first():
    hits = [
        SearchHit(url="https://a.com", title="Unrelated Weather Today", snippet="Sunny in Beijing", fused_score=0.4),
        SearchHit(
            url="https://b.com",
            title="PagedAttention KV Cache Optimization Guide",
            snippet="Deep dive into KV Cache memory optimization for LLM inference",
            fused_score=0.35,
        ),
    ]
    assert lexical_score("KV Cache optimization", hits[1]) > lexical_score("KV Cache optimization", hits[0])
    ranked = await rerank("KV Cache optimization", hits, llm=False)
    assert ranked[0].url == "https://b.com"


def test_stable_uuid():
    assert stable_uuid("a", "b") == stable_uuid("a", "b") != stable_uuid("a", "c")
