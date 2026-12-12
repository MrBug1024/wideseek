"""Rank source passages by the evidence supplied by the query and this document."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator

from .chunker import split_sentences

# Split scripts before tokenizing words so unspaced mixed-language identifiers keep boundaries.
_CJK = re.compile(r"([\u3400-\u9fff\uf900-\ufaff\u3040-\u30ff]+)")
_WORD = re.compile(r"[^\W_]+(?:[.+#_-](?=[^\W_])[^\W_]+)*[+#]*", re.UNICODE)


def match_tokens(text: str, *, singletons: set[str] | None = None) -> Iterator[str]:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    for index, part in enumerate(_CJK.split(normalized)):
        if index % 2:
            if len(part) == 1:
                yield part
            else:
                for i, char in enumerate(part):
                    if singletons and char in singletons:
                        yield char
                    if i + 1 < len(part):
                        yield part[i:i + 2]
        else:
            yield from _WORD.findall(part)


def _windows(sentence: str, size: int) -> Iterator[str]:
    start = 0
    while start + size < len(sentence):
        yield sentence[start:start + size]
        start += max(1, size // 2)
    yield sentence[max(0, len(sentence) - size):]


def make_highlights(text: str, query: str, max_chars: int = 300, max_items: int = 3) -> list[str]:
    if not text or max_chars <= 0 or max_items <= 0:
        return []
    sentences = split_sentences(text)
    if not sentences:
        return []
    terms = set(match_tokens(query))
    if not terms:
        return [sentences[0][:max_chars]]

    singletons = {term for term in terms if len(term) == 1 and _CJK.fullmatch(term)}
    # Count each distinct sentence once. Repeated boilerplate contributes no extra votes.
    seen: set[str] = set()
    frequency: Counter[str] = Counter()
    candidates: list[tuple[int, str, dict[str, int], float]] = []
    for i, sentence in enumerate(sentences):
        fingerprint = " ".join(sentence.casefold().split())
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        present: set[str] = set()
        for window in _windows(sentence, max_chars):
            tokens = list(match_tokens(window, singletons=singletons))
            positions = [pos for pos, token in enumerate(tokens) if token in terms]
            if not positions:
                continue
            counts = Counter(tokens[pos] for pos in positions)
            present.update(counts)
            # Distance between different matches distinguishes a focused passage from scattered mentions.
            proximity = len(positions) / (positions[-1] - positions[0] + 1)
            candidates.append((i, window, dict(counts), proximity))
        frequency.update(present)

    if not candidates:
        return [text.strip()[:max_chars]] if text.strip() else []
    idf = {t: math.log1p((len(seen) - df + 0.5) / (df + 0.5)) for t, df in frequency.items()}
    ranked = sorted(candidates, key=lambda row: (
        -sum(idf[t] * (1 + n / (1 + n)) for t, n in row[2].items()), -row[3], row[0],
    ))
    picked: dict[int, str] = {}
    for i, passage, _, _ in ranked:
        picked.setdefault(i, passage)
        if len(picked) == max_items:
            break
    # A short heading can carry the query identifier while its neighbouring
    # sentence gives the value. Preserve that contiguous source passage when it fits.
    if max_items > 1:
        for i, passage in list(picked.items()):
            if (i + 1 < len(sentences) and i + 1 not in picked and passage == sentences[i]
                    and not re.search(r"[.!?。！？；;]$", passage) and len(passage.split()) <= 12
                    and len(passage) + len(sentences[i + 1]) + 1 <= max_chars):
                picked[i] = passage + " " + sentences[i + 1]
    out: list[str] = []
    previous = -2
    for i in sorted(picked):
        passage = picked[i]
        if i == previous + 1 and len(out[-1]) + len(passage) + 1 <= max_chars:
            out[-1] += " " + passage
        else:
            out.append(passage)
        previous = i
    return out
