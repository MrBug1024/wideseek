"""Read-only lexical evidence learned from independent bilingual reference texts."""
from __future__ import annotations

import gzip
import json
import math
import re
from collections import defaultdict
from functools import lru_cache
from importlib.resources import files

import jieba

_WORD = re.compile(r"[\u3400-\u9fff]+|[a-zA-Z][a-zA-Z0-9+#-]*")


def _load(name: str):
    return json.loads(gzip.decompress(files("wideseek").joinpath("linguistic_data", name).read_bytes()))


@lru_cache(maxsize=1)
def dictionaries() -> tuple[dict[str, str], dict[int, str]]:
    glosses, chars = _load("glosses.json.gz")
    return glosses, str.maketrans(chars)


@lru_cache(maxsize=1)
def _profiles() -> dict[str, dict[str, float]]:
    return _load("topics.json.gz")


@lru_cache(maxsize=1)
def frequencies() -> dict[str, int]:
    return _load("frequency.json.gz")


@lru_cache(maxsize=2048)
def gloss_tokens(text: str) -> tuple[tuple[str, str], ...]:
    glosses, chars = dictionaries()
    tokens: list[tuple[str, str]] = []
    for token in _WORD.findall(text.translate(chars)):
        if token.isascii():
            tokens.append((token.lower(), ""))
        else:
            tokens.extend((t, glosses.get(t, "")) for t in jieba.cut(token))
    return tuple(tokens)


@lru_cache(maxsize=2048)
def topic_scores(text: str) -> tuple[tuple[str, float], ...]:
    index = _profiles()
    _, chars = dictionaries()
    features: dict[str, float] = {}
    for chunk in _WORD.findall(text.translate(chars)):
        tokens = [chunk.casefold()] if chunk.isascii() else list(jieba.cut_for_search(chunk))
        for term in tokens:
            features[term] = 1.0
    for _, gloss in gloss_tokens(text):
        expansion = gloss.split()
        for word in expansion:
            features.setdefault(word, 1 / (1 + len(expansion)))
    scores: dict[str, float] = defaultdict(float)
    for word, weight in features.items():
        matches = index.get(word, {})
        if matches:
            # Shared words are poor classifiers even when frequent in all fields.
            maximum = max(matches.values())
            if word.isascii():
                weight /= math.sqrt(1 + frequencies().get(word, 0))
            for label, strength in matches.items():
                scores[label] += weight * strength ** 2 / (maximum * math.sqrt(len(matches)))
    return tuple(sorted(scores.items(), key=lambda item: -item[1]))


@lru_cache(maxsize=2048)
def infer_topic(text: str) -> str | None:
    scores = [(label, score) for label, score in topic_scores(text) if not label.startswith("provider:") and label != "pdf"]
    if not scores:
        return None
    best = scores[0][1]
    runner_up = scores[1][1] if len(scores) > 1 else 0
    return scores[0][0] if best >= math.log(5) and best > runner_up * 1.35 else None


@lru_cache(maxsize=1)
def _language_identifiers() -> frozenset[str]:
    from pygments.lexers import get_all_lexers

    return frozenset(alias for _, aliases, _, _ in get_all_lexers(plugins=False) for alias in aliases)


def code_context(text: str) -> bool:
    """Require both a registered language identifier and independent software context."""
    terms = {word for word, _ in gloss_tokens(text)}
    languages = terms & _language_identifiers()
    if not languages:
        return False
    remainder = " ".join(sorted(terms - languages))
    return any(label in {"github", "documentation"} or label.startswith("provider:")
               for label, _ in topic_scores(remainder)[:3])
