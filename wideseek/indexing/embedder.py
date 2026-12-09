"""Encoders for indexing & search: BM25 sparse (jieba + IDF, zero AI models) + optional RemoteEmbedder.

No AI models are downloaded or executed locally. By default, indexing and search
use fast bilingual BM25 sparse vectors in Qdrant; if ``WIDESEEK_EMBEDDING_MODEL``
is configured against the remote OpenAI-compatible server, ``RemoteEmbedder`` adds
dense semantic vectors for hybrid RRF retrieval.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from ..config import get_settings

log = logging.getLogger("wideseek.embedder")

_QUERY_INSTRUCTION = "Given a web search query, retrieve relevant web pages that answer the query"
_JIEBA_QUIET = False


def _ensure_jieba():
    global _JIEBA_QUIET
    import jieba

    if not _JIEBA_QUIET:
        jieba.setLogLevel(60)
        _JIEBA_QUIET = True
    return jieba


class RemoteEmbedder:
    """OpenAI-compatible remote embedding client (used only when ``WIDESEEK_EMBEDDING_MODEL`` is set)."""

    _inst: RemoteEmbedder | None = None
    _lock = threading.Lock()

    def __init__(self, model_name: str | None = None):
        from openai import OpenAI

        s = get_settings()
        self.model_name = model_name or s.embedding_model
        if not self.model_name or not s.embedding_base_url:
            raise RuntimeError("Remote embedding is not configured (set WIDESEEK_EMBEDDING_MODEL)")
        self.client = OpenAI(
            base_url=s.embedding_base_url,
            api_key=s.embedding_api_key or "none",
            timeout=30.0,
            max_retries=1,
        )
        self._dim: int | None = None
        self._is_qwen3 = "qwen3-embedding" in self.model_name.lower()

    @classmethod
    def available(cls) -> bool:
        return get_settings().remote_embedding_configured

    @classmethod
    def get(cls) -> RemoteEmbedder | None:
        if not cls.available():
            return None
        if cls._inst is None:
            with cls._lock:
                if cls._inst is None:
                    cls._inst = RemoteEmbedder()
        return cls._inst

    @property
    def dim(self) -> int:
        if self._dim is None:
            vec = self._embed_batch(["dim probe"])
            self._dim = int(vec.shape[1])
            log.info("remote embedding model %s ready (dim=%d)", self.model_name, self._dim)
        return self._dim

    def _prefix_query(self, q: str) -> str:
        return f"Instruct: {_QUERY_INSTRUCTION}\nQuery: {q}" if self._is_qwen3 else q

    def _embed_batch(self, batch: list[str]) -> np.ndarray:
        model = self.model_name
        if not model:
            raise RuntimeError("embedding model is not configured")
        resp = self.client.embeddings.create(model=model, input=batch)
        rows = [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]
        arr = np.asarray(rows, dtype=np.float32)
        if self._dim is None and arr.ndim == 2:
            self._dim = int(arr.shape[1])
        return arr

    def embed_documents(self, texts: Iterable[str], batch_size: int | None = None) -> np.ndarray:
        texts = [t or " " for t in texts]
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        bs = batch_size or get_settings().embedding_batch_size
        batches = [self._embed_batch(texts[i : i + bs]) for i in range(0, len(texts), bs)]
        return np.vstack(batches)

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        qs = [self._prefix_query(q) or " " for q in queries]
        if not qs:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed_batch(qs)


# --------------------------------------------------------------------------- BM25 sparse (jieba)
_TOKEN_RE = re.compile(r"[a-z0-9_][a-z0-9_\-\+\.#]{1,}|[\u4e00-\u9fff]+")
_STOP = set(
    ["的", "了", "和", "是", "就", "都", "而", "及", "与", "着", "或", "一个", "没有", "我们", "你们", "他们", "它们", "这个", "那个", "这些", "那些", "什么", "怎么", "如何", "为什么", "哪些", "可以", "the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "not", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those", "it", "its", "as", "com", "www", "http", "https", "html", "htm", "php"]
)


def tokenize(text: str) -> list[str]:
    jieba = _ensure_jieba()
    toks: list[str] = []
    for part in _TOKEN_RE.findall(text.lower()):
        if re.search(r"[\u4e00-\u9fff]", part):
            for w in jieba.cut_for_search(part):
                if len(w) > 1:
                    toks.append(w)
        else:
            if part not in _STOP and len(part) > 1:
                toks.append(part)
    return [t for t in toks if t not in _STOP]


class BM25SparseEncoder:
    """BM25 sparse vectors with stable hashed token ids and a persistent IDF table.

    IDF = log(1 + (N - df + 0.5) / (df + 0.5)) (Qdrant's BM25 formula); unknown tokens
    get the maximum IDF so rare terms (ids, names, code symbols) match strongly.
    """

    def __init__(self, stats_path: Path, k1: float = 1.2, b: float = 0.75, avg_len: float = 220.0):
        self.stats_path = Path(stats_path)
        self.k1, self.b, self.avg_len = k1, b, avg_len
        self.N: int = 0
        self.df: dict[int, int] = {}
        self._lock = threading.Lock()
        self._load()

    def _load(self) -> None:
        if self.stats_path.exists():
            try:
                d = json.loads(self.stats_path.read_text("utf-8"))
                self.N = int(d.get("N", 0))
                self.df = {int(k): int(v) for k, v in d.get("df", {}).items()}
            except Exception:
                log.warning("bm25 stats corrupted, starting fresh")
        if self.N == 0:
            self.N = 20_000
            common = (
                ["的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都", "一", "一个", "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好", "自己", "这", "那", "他", "她", "它", "我们", "你们", "他们", "什么", "怎么", "如何", "可以", "需要", "学习", "使用", "实现", "方法", "大", "model", "ai", "data", "python", "linux", "javascript", "java", "github", "下载", "安装", "教程", "the", "and", "for", "with", "that", "this", "from", "have", "are", "not", "you", "all", "can", "will"]
            )
            for t in common:
                for tok in tokenize(t):
                    self.df[self._id(tok)] = 4000
            for w in (
                "information", "system", "time", "data", "user", "web", "page",
                "search", "model", "service", "open", "source", "new", "best",
            ):
                self.df[self._id(w)] = 1500

    def save(self) -> None:
        with self._lock:
            self.stats_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.stats_path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"N": self.N, "df": {str(k): v for k, v in self.df.items()}}), "utf-8")
            tmp.replace(self.stats_path)

    @staticmethod
    def _id(tok: str) -> int:
        h = hashlib.md5(tok.encode("utf-8")).digest()
        return int.from_bytes(h[:4], "big")

    def idf(self, tid: int) -> float:
        df = self.df.get(tid, 0)
        return float(np.log(1.0 + (self.N - df + 0.5) / (df + 0.5)))

    def update(self, texts: Iterable[str]) -> None:
        """Add documents to the corpus statistics (call after a successful indexing batch)."""
        with self._lock:
            for t in texts:
                self.N += 1
                for tid in {self._id(tok) for tok in tokenize(t)}:
                    self.df[tid] = self.df.get(tid, 0) + 1

    def encode(self, texts: list[str]) -> list:
        from qdrant_client.models import SparseVector

        out = []
        for t in texts:
            toks = tokenize(t)
            tf: dict[int, int] = {}
            for tok in toks:
                tid = self._id(tok)
                tf[tid] = tf.get(tid, 0) + 1
            L = max(len(toks), 1)
            norm = self.k1 * (1 - self.b + self.b * L / self.avg_len)
            idx, vals = [], []
            for tid, f in tf.items():
                idf = self.idf(tid)
                score = idf * (f * (self.k1 + 1)) / (f + norm)
                if score > 0:
                    idx.append(tid)
                    vals.append(float(score))
            n = float(np.linalg.norm(vals)) if vals else 1.0
            out.append(SparseVector(indices=idx, values=[v / n for v in vals]))
        return out
