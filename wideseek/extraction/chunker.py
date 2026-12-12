"""Chunking: paragraph-aware, sentence-boundary cuts, overlap."""
from __future__ import annotations

import re

_SENT_END = re.compile(r"(?<=[。！？!?；;])\s*|(?<=\.)\s+|\n+")


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_END.split(text)]
    return [p for p in parts if p]


def chunk_text(text: str, max_chars: int = 1000, overlap: int = 150) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n|\r\n\r\n", text) if p.strip()]
    units: list[str] = []
    for p in paragraphs:
        if len(p) <= max_chars:
            units.append(p)
            continue
        for s in split_sentences(p):
            if len(s) <= max_chars:
                units.append(s)
            else:  # pathological long sentence: hard split
                for i in range(0, len(s), max_chars):
                    units.append(s[i : i + max_chars])
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for u in units:
        if cur and cur_len + len(u) + 1 > max_chars:
            chunks.append("\n".join(cur))
            # overlap: keep the tail of the previous chunk (only when it still fits the budget)
            tail = chunks[-1][-overlap:] if overlap > 0 else ""
            if tail and len(tail) + len(u) + 1 <= max_chars:
                cur, cur_len = [tail], len(tail)
            else:
                cur, cur_len = [], 0
        cur.append(u)
        cur_len += len(u) + 1
    if cur:
        chunks.append("\n".join(cur).strip())
    return [c for c in chunks if len(c) >= 40]


def make_summary(text: str, max_chars: int = 400) -> str:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text
    sents = split_sentences(text)
    out: list[str] = []
    n = 0
    for s in sents:
        if n + len(s) + 1 > max_chars and out:
            break
        out.append(s)
        n += len(s) + 1
        if n >= max_chars:
            break
    return " ".join(out) if out else text[:max_chars]
