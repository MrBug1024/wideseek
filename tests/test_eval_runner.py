"""Regressions for W-04: golden matching must ignore scheme/www noise but not over-match prefixes."""
from __future__ import annotations

import pytest

from wideseek.eval.runner import _match_one, evaluate_case


@pytest.mark.parametrize(
    ("url", "ref"),
    [
        # scheme recorded differently by the golden set vs the provider
        ("https://example.com/paper", "http://example.com/paper"),
        ("http://example.com/paper", "https://example.com/paper"),
        # www / trailing slash / fragment / query noise
        ("https://www.example.com/paper/", "https://example.com/paper"),
        ("https://example.com/paper#section-2", "https://example.com/paper"),
        ("https://example.com/paper?utm_source=x", "https://example.com/paper"),
        # hostname case
        ("https://Example.COM/Paper", "https://example.com/Paper"),
        # genuine sub-pages stay matching
        ("https://example.com/blog/post/part-2", "https://example.com/blog/post"),
        ("https://example.com/blog/post", "https://example.com/blog/post/part-2"),
        # arXiv version suffix is not a different page
        ("https://arxiv.org/abs/2309.06180v2", "https://arxiv.org/abs/2309.06180"),
        ("https://arxiv.org/abs/2309.06180", "https://arxiv.org/abs/2309.06180v2"),
    ],
)
def test_match_one_accepts_equivalent_urls(url, ref):
    assert _match_one(url, ref) is True


@pytest.mark.parametrize(
    ("url", "ref"),
    [
        # prefix that does not end on a path-segment boundary
        ("https://example.com/blog/postmortem", "https://example.com/blog/post"),
        ("https://example.com/paper-v2", "https://example.com/paper"),
        # different site or different page
        ("https://other.example.com/paper", "https://example.com/paper"),
        ("https://example.com/another-page", "https://example.com/paper"),
        # a bare domain reference must not match every page on the site
        ("https://example.com/blog/post", "https://example.com"),
        ("https://example.com/paper", "https://example.com/"),
        # different arXiv ids and repo names that merely share a prefix
        ("https://arxiv.org/abs/2606.02332v3", "https://arxiv.org/abs/1706.03762"),
        ("https://github.com/embeddings-benchmark/mtebpaper", "https://github.com/embeddings-benchmark/mteb"),
    ],
)
def test_match_one_rejects_over_matching(url, ref):
    assert _match_one(url, ref) is False


def test_evaluate_case_counts_http_https_as_hit():
    case = {"relevant_urls": ["http://example.com/paper"], "preferred_domains": []}
    results = [{"url": "https://example.com/paper", "title": "Paper"}]
    metrics = evaluate_case(case, results, k=10)
    assert metrics["recall"] == 1.0
    assert metrics["mrr"] == 1.0
