"""Name morphology derived from the segmenter's corpus. No per-topic vocabulary."""
from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache

import jieba.analyse
import jieba.posseg

_HAN_RUN = re.compile(r"[\u3400-\u9fff]+")


@lru_cache(maxsize=1)
def _organization_endings() -> frozenset[str]:
    # Learn productive endings from the *organization* POS class of the shipped
    # language corpus. Require support from independent names and a word boundary.
    tags = jieba.posseg.dt.word_tag_tab
    names = [word for word, tag in tags.items() if tag == "nt"]
    counts = Counter(word[i:] for word in names for i in range(1, len(word) - 1) if word[i:] in tags)
    threshold = math.ceil(math.log2(len(names) + 1))
    return frozenset(t for t, n in counts.items() if n >= threshold)


@lru_cache(maxsize=4096)
def _boundaries(run: str) -> tuple[tuple[str, str], ...]:
    return tuple((w, tag) for w, tag in jieba.posseg.cut(run))


def _name_parts(raw: str, ending: str) -> tuple[str, str, str, str, str] | None:
    stem = raw[:-len(ending)]
    words = _boundaries(stem)
    offset, start, place = 0, 0, ""
    for word, tag in words:
        if tag == "ns" and len(stem) - offset - len(word) >= 2:
            start, place = offset, word
            break
        if tag in {"p", "r", "u", "uj"}:
            start = offset + len(word)
        offset += len(word)
    body = stem[start + len(place):]
    if len(body) < 2:
        return None
    # Unknown trade names often straddle ordinary jieba segments. Split from the
    # right at a corpus noun/verb boundary, preserving at least two brand characters.
    tags = jieba.posseg.dt.word_tag_tab
    split = len(body)
    while split > 2:
        boundary = next((i for i in range(2, split - 1)
                         if tags.get(body[i:split], "").startswith(("n", "v", "l"))), None)
        if boundary is None:
            break
        split = boundary
    suffix = body[split:]
    suffix_word = next(iter(_boundaries(suffix)), ("", ""))[0]
    return raw[start:], place, body[:split], body[:split] + suffix_word, suffix


@lru_cache(maxsize=2048)
def _organizations(text: str) -> tuple[tuple[str, str, str, str, str], ...]:
    endings = _organization_endings()
    found = []
    for run in _HAN_RUN.findall(re.sub(r"[（(]([\u3400-\u9fff]+)[)）]", r"\1", text)):
        if len(run) < 4:
            continue
        start, offset = 0, 0
        for word, _ in _boundaries(run):
            offset += len(word)
            if word in endings and offset - start >= len(word) + 2:
                name = _name_parts(run[start:offset], word)
                if name and name not in found:
                    found.append(name)
                start = offset
    return tuple(found)


def extract_zh_company_info(text: str) -> list[dict[str, str]]:
    return [dict(zip(("full", "city", "brand", "brand_plus", "industry"), row, strict=True))
            for row in _organizations(text)]


def is_compound(term: str) -> bool:
    if len(term) != 4 or not _HAN_RUN.fullmatch(term):
        return False
    tags = jieba.posseg.dt.word_tag_tab
    return term[:2] not in tags and tags.get(term[2:]) == "n"


def short_compounds(text: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(run[:4] for run in _HAN_RUN.findall(text) if is_compound(run[:4])))
