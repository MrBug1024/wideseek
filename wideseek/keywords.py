"""Keyword extraction for keyword-based engines (arXiv, GitHub, ...) given a natural-language query.

Uses corpus-derived term frequencies for Chinese and Latin text.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

import jieba.analyse

from .lexicon import frequencies, gloss_tokens

_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-\+\.#]*|[\u4e00-\u9fff]+")
_operators = re.compile(r"\b(site|filetype|inurl|intitle|author):(\S+)")


def salient_terms(terms: list[str], limit: int) -> list[str]:
    """Select literal terms by reference-corpus rarity, preserving their order and spelling."""
    unique: dict[str, str] = {}
    for term in terms:
        word = term.rstrip(".-")
        if word:
            unique.setdefault(word.casefold(), word)
    if len(unique) <= limit:
        return list(unique.values())
    counts = frequencies()
    selected = set(sorted(unique, key=lambda w: (len(w) == 1, counts.get(w, 0)))[:limit])
    return [word for key, word in unique.items() if key in selected]


@lru_cache(maxsize=2048)
def english_part(query: str) -> tuple[str, str]:
    """(phrase, terms) built from the Latin-script words of the query, with filler words removed.

    phrase keeps the original word order (good for exact-phrase search, e.g. titles like
    "attention is all you need"); terms are the remaining informative keywords."""
    q = _operators.sub(" ", query)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_\-\+\.#]*", q) if not re.search(r"[\u4e00-\u9fff]", w)]
    phrase = " ".join(words)  # keep the original word order: exact-phrase search for title-like queries
    # Prefer discriminating terms for the AND fallback. Keep the full title for the phrase request.
    freq = frequencies()
    weights = {w.lower(): len(w) / (1 + math.log1p(freq.get(w.lower(), 0))) for w in words if len(w) > 1}
    terms = [w for w, weight in weights.items() if weight >= 1 or weight == max(weights.values())]
    return phrase, " ".join(terms[:6])


@lru_cache(maxsize=2048)
def extract_keywords(query: str, topk: int = 6) -> tuple[str, ...]:
    q = _operators.sub(" ", query)
    jieba.setLogLevel(60)
    # Preserve high-signal Latin technical identifiers alongside Chinese TF-IDF keywords so
    # mixed queries ("Python 3.13 大模型推理优化框架推荐 PEP 703") never lose version/model IDs.
    zh_tags = [t for t in jieba.analyse.extract_tags(q, topK=topk * 2, withWeight=False) if re.search(r"[\u4e00-\u9fff]", t)]
    zh_tags = [t for t in zh_tags if len(t) > 1]
    en_tokens = [t.lower() for t in _TOKEN.findall(q) if not re.search(r"[\u4e00-\u9fff]", t)]
    en_tokens = [t for t in en_tokens if t not in jieba.analyse.default_tfidf.stop_words and len(t) > 1]
    # Interleave high-IDF Latin identifiers early if both scripts are present
    seen, out = set(), []
    merged: list[str] = []
    if zh_tags and en_tokens:
        # Guarantee at least up to 3 Latin identifiers survive alongside Chinese tags
        head_en = en_tokens[: min(3, max(1, topk // 2))]
        head_zh = zh_tags[: max(1, topk - len(head_en))]
        merged = head_zh + head_en + zh_tags[len(head_zh) :] + en_tokens[len(head_en) :]
    else:
        merged = zh_tags + en_tokens
    for t in merged:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return tuple(out[:topk])


@lru_cache(maxsize=2048)
def to_keyword_query(query: str, max_terms: int = 5) -> str:
    """Query string suitable for keyword engines (keywords joined by spaces)."""
    kws = extract_keywords(query, max_terms)
    return " ".join(kws) if kws else query.strip()


def is_chinese(text: str) -> bool:
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cjk > len(text) * 0.2


@lru_cache(maxsize=4096)
def english_variant(query: str) -> str:
    parts = [gloss or term for term, gloss in gloss_tokens(_operators.sub(" ", query)) if gloss or term.isascii()]
    return " ".join(dict.fromkeys(parts))


@lru_cache(maxsize=2048)
def web_english_variant(query: str, limit: int = 8) -> str:
    """A bounded bilingual query with intact Latin literals and translated context."""
    latin, translated = [], {}
    ordered = []
    for span in _TOKEN.findall(_operators.sub(" ", query)):
        if span.isascii():
            term = span.casefold().rstrip(".-")
            if term:
                latin.append(term)
                ordered.append(term)
        else:
            for word, gloss in gloss_tokens(span):
                if gloss:
                    translated[word] = gloss
                    ordered.append(gloss)
    unique = list(dict.fromkeys(ordered))
    if len(unique) <= limit:
        return " ".join(unique)
    # Select translated context by Chinese TF-IDF, before translation. Ranking
    # English fragments of a dictionary entry would break names and titles.
    chinese = " ".join(re.findall(r"[\u3400-\u9fff]+", query))
    tags = jieba.analyse.extract_tags(chinese, topK=None)
    context = list(dict.fromkeys(translated[word] for word in tags if word in translated))
    literals = salient_terms(latin, limit - min(len(context), limit // 3))
    selected = set(literals + context[:limit - len(literals)])
    return " ".join(word for word in unique if word in selected)


@lru_cache(maxsize=4096)
def content_terms(query: str, max_terms: int = 3) -> str:
    return " ".join(english_part(query)[1].split()[:max_terms])


@lru_cache(maxsize=4096)
def web_query(query: str, max_words: int = 8) -> str:
    from .retrieval.names import extract_zh_company_info
    from .retrieval.subject import lookup_subject

    text = " ".join(query.split())
    subject = lookup_subject(text)
    if subject and (_operators.search(text) or re.search(r'["“《「]', text)):
        return text
    if subject and subject.value != text:
        # Separate an unspaced description from its identifier and preserve a name
        # even when TF-IDF ranks other terms higher on a long conversational query.
        if (len(text.split()) > max_words or re.search(r"[,，;；。]", text)
                or re.search(r"[\u3400-\u9fff]", text) and subject.value not in text.split()):
            context = text.replace(subject.value, " ")
            clues = list(subject.clues)
            for company in extract_zh_company_info(context):
                clues = [c.replace(company["full"], company["brand"]) for c in clues]
            prioritized = dict.fromkeys((subject.value, *clues, *extract_keywords(context, max_words)))
            return " ".join(list(prioritized)[:max_words])
    if len(text) > 30 and re.search(r"[，,。？！；、]", text):
        for entity in extract_zh_company_info(text):
            text = text.replace(entity["full"], entity["brand"])
        terms = extract_keywords(text, max_words)
        return " ".join(terms) if terms else query
    if len(text.split()) > max_words and text.isascii():
        return " ".join(salient_terms(_TOKEN.findall(text), max_words))
    return " ".join(text.split()[:max_words])


@lru_cache(maxsize=4096)
def tokenize_for_match(query: str) -> tuple[str, ...]:
    """Lower-cased terms (Chinese tokens via jieba + paired single-char CJK spans + Latin words)."""
    jieba.setLogLevel(60)
    out: list[str] = []
    for part in _TOKEN.findall(query):
        if re.search(r"[\u4e00-\u9fff]", part):
            segs = list(jieba.cut_for_search(part))
            singles: list[str] = []
            for w in segs:
                if len(w) >= 2:
                    if len(singles) >= 2:
                        pair = "".join(singles)
                        if len(pair) <= 4:
                            out.append(pair)
                    singles.clear()
                    out.append(w)
                elif re.match(r"[\u4e00-\u9fff]", w):
                    singles.append(w)
            if len(singles) >= 2:
                pair = "".join(singles)
                if len(pair) <= 4:
                    out.append(pair)
        else:
            t = part.lower()
            if len(t) > 1:
                out.append(t)
    return tuple(dict.fromkeys(out))
