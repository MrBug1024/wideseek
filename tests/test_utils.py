from __future__ import annotations

import datetime as dt

import pytest

from wideseek.utils import detect_lang, normalize_url, parse_date, strip_html, truncate_chars, url_domain


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("https://www.Example.com/a/?utm_source=x&b=2&a=1", "https://example.com/a?a=1&b=2"),
        ("http://example.com/a/#frag", "http://example.com/a"),
        ("https://example.com/", "https://example.com/"),
        ("https://m.example.com/x", "https://m.example.com/x"),
        ("https://example.com/%2Fa%2Fb", "https://example.com/%2Fa%2Fb"),
    ],
)
def test_normalize_url(raw, expected):
    assert normalize_url(raw) == expected


def test_url_domain():
    assert url_domain("https://www.docs.python.org/x") == "docs.python.org"


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("2024-05-06", dt.date(2024, 5, 6)),
        ("2024-05-06T10:00:00Z", dt.date(2024, 5, 6)),
        ("2024年5月6日", dt.date(2024, 5, 6)),
        ("May 6, 2024", dt.date(2024, 5, 6)),
        ("6 May 2024", dt.date(2024, 5, 6)),
        ("Mon, 06 May 2024 10:00:00 GMT", dt.date(2024, 5, 6)),
        ("garbage", None),
        (None, None),
    ],
)
def test_parse_date(raw, expected):
    assert parse_date(raw) == expected


def test_parse_date_relative():
    today = dt.date.today()
    assert parse_date("2 days ago") == today - dt.timedelta(days=2)
    assert parse_date("3天前") == today - dt.timedelta(days=3)


def test_detect_lang():
    assert detect_lang("如何学习大模型推理优化") == "zh"
    assert detect_lang("How to learn rust programming") == "en"
    assert detect_lang("KV Cache 优化 方法 详解") == "zh"


def test_truncate_and_strip():
    assert strip_html("<p>Hello &amp; <b>world</b></p>") == "Hello & world"
    assert len(truncate_chars("x" * 5000, 100)) <= 101
    assert truncate_chars("short", 100) == "short"
