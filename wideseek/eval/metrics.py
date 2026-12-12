"""Document identity and ranking metrics shared by offline evaluators."""
from __future__ import annotations

import math
import re
from collections.abc import Sequence
from urllib.parse import urlsplit, urlunsplit

from ..utils import normalize_url


def document_id(url: str) -> str:
    parts = urlsplit(normalize_url(url))
    # The arXiv protocol uses the same work ID in its abstract, HTML and PDF routes.
    if parts.hostname == "arxiv.org":
        paper = re.fullmatch(r"/(?:abs|html|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?(?:\.pdf)?", parts.path)
        if paper:
            return f"arxiv:{paper[1]}"
    return urlunsplit(("", parts.netloc, parts.path.rstrip("/"), parts.query, ""))


def ndcg_at_k(grades: Sequence[int], ideal: Sequence[int], k: int) -> float:
    def dcg(values: Sequence[int]) -> float:
        return sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(values[:k], 1))

    denominator = dcg(ideal)
    return dcg(grades) / denominator if denominator else 0.0
