"""Literal lookup subjects shared by planning, provider admission and agent citations."""
from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal
from urllib.parse import unquote, urlsplit

import jieba.posseg

from .names import _boundaries, extract_zh_company_info

# Identifier syntax, independent of the service issuing the identifier. Splitting at
# script boundaries permits an identifier immediately followed by an unspaced question.
_OPERATOR_RE = re.compile(r"\b(?:site|filetype|inurl|intitle|allintitle|author|before|after):\S+", re.I)
_TOKEN = re.compile(r"@?[A-Za-z0-9_]+(?:[.-][A-Za-z0-9_]+)*")
_URL = re.compile(r"https?://[^\s<>\"']+", re.I)
_HAN = re.compile(r"[\u3400-\u9fff]+")
_CLAUSE = re.compile(r"[,，;；。！？!?]")


@dataclass(frozen=True)
class LookupSubject:
    value: str
    kind: Literal["identifier", "person"]
    clues: tuple[str, ...] = ()

    def matching_clues(self, *fields: str) -> tuple[str, ...]:
        if not self.clues:
            return ()
        text = "\n".join(fields).casefold()
        if "://" in text:
            text = _URL.sub(" ", text)
        return tuple(clue for clue in self.clues if clue.casefold() in text)

    def _mention_offset(self, text: str, *, require_marker: bool = False) -> int:
        needle = self.value.removeprefix("@").casefold()
        if needle not in text.casefold():
            return -1
        # Mask links without shifting offsets in the source passage.
        if "://" in text:
            text = _URL.sub(lambda m: " " * len(m[0]), text)
        if self.kind == "person":
            return text.find(self.value)
        for match in _TOKEN.finditer(text):
            if require_marker and not match[0].startswith("@"):
                continue
            if match[0].removeprefix("@").casefold() == needle:
                return match.start()
        return -1

    def in_query(self, query: str) -> bool:
        return self._mention_offset(_OPERATOR_RE.sub(" ", query), require_marker=self.value.startswith("@")) >= 0

    def occurs_in(self, text: str) -> bool:
        return self._mention_offset(text) >= 0

    def excerpt(self, text: str, size: int) -> str:
        """Return visible page text around a verified mention beyond the snippet."""
        offset = self._mention_offset(text, require_marker=self._needs_marker_in_prose)
        if offset < 0 or size < len(self.value):
            return ""
        start = max(0, offset - (size - len(self.value)) // 2)
        return text[start:start + size]

    @property
    def _needs_marker_in_prose(self) -> bool:
        # A dictionary word can also be a handle. The bare word in prose says
        # less than the same literal in a structured byline or profile address.
        return self.value.startswith("@") and self.value[1:].isalpha()

    def evidence_fields(
        self, *, url: str, title: str = "", author: str = "", snippet: str = "", text: str = "",
        highlights: tuple[str, ...] | list[str] = (), work: dict | None = None,
    ) -> tuple[str, ...]:
        fields = []
        for name, value in (("author", author), ("title", title), ("snippet", snippet), ("text", text)):
            require_marker = name != "author" and self._needs_marker_in_prose
            if value and self._mention_offset(value, require_marker=require_marker) >= 0:
                fields.append(name)
        credits = work.get("authors") if isinstance(work, dict) else None
        if isinstance(credits, list) and any(
            self.occurs_in(value) for credit in credits if isinstance(credit, dict)
            for value in credit.values() if isinstance(value, str)
        ):
            fields.append("work_author")
        if any(self._mention_offset(line, require_marker=self._needs_marker_in_prose) >= 0 for line in highlights):
            fields.append("highlights")
        try:
            path = urlsplit(url).path
        except ValueError:
            path = ""
        # A whole decoded path component can identify a public profile. Reflected
        # search parameters and URL fragments are supplied by the caller.
        needle = self.value.casefold().removeprefix("@")
        if any(unquote(part).casefold().removeprefix("@") == needle for part in path.split("/")):
            fields.append("path")
        return tuple(fields)


def _description_clues(text: str, name: str) -> tuple[str, ...]:
    """Literal noun phrases from the user's description, kept intact across word segmentation."""
    clauses = _CLAUSE.split(text)
    clues = []
    for clause in clauses:
        words = _boundaries(clause.strip())
        for i, (_, tag) in enumerate(words):
            if tag != "p":
                continue
            # A prepositional object followed by a predicate supplies a relation
            # clue. Retain intervening noun modifiers and conjunctions verbatim.
            end = i + 1
            while end < len(words) and (words[end][1].startswith("n") or words[end][1] in {"c", "a", "l"}):
                end += 1
            if end > i + 1 and end < len(words) and words[end][1].startswith("v"):
                phrase = "".join(w for w, _ in words[i + 1:end])
                if len(phrase) >= 2 and phrase != name:
                    clues.append(phrase)
    first = clauses[0].partition(name)[2]
    words = _boundaries(first.strip()) if first.strip() else ()
    if words and words[0][1].startswith("v") and words[-1][1] == "n" and len(words[-1][0]) >= 2:
        clues.append(words[-1][0])
    return tuple(dict.fromkeys(clues))


@lru_cache(maxsize=2048)
def lookup_subject(question: str) -> LookupSubject | None:
    """Return one high-confidence literal subject, deferring ambiguous queries to ordinary retrieval."""
    text = _URL.sub(" ", _OPERATOR_RE.sub(" ", question)).strip()
    ids: dict[str, str] = {}
    for m in _TOKEN.finditer(text):
        value = m[0]
        if value.startswith("@"):
            # An at-sign inside an email address does not introduce a handle.
            if m.start() and text[m.start() - 1].isascii() and text[m.start() - 1].isalnum():
                continue
        elif not (re.fullmatch(r"[A-Za-z0-9_]+", value) and re.search(r"\d{5,}", value)
                  and (any(c.isalpha() for c in value) or text == value)):
            # Avoid ordinary years, version numbers, quantities and short model names.
            continue
        ids.setdefault(value.casefold().lstrip("@"), value)
    if len(ids) > 1:
        return None

    # The subject of a biographical description often precedes its predicate. Use
    # the segmenter's name model and keep ordinary dictionary terms (even ambiguous
    # ones tagged nr) out of this stronger, mandatory identity constraint.
    first_clause = _CLAUSE.split(text, maxsplit=1)[0]
    name = None
    if _HAN.search(first_clause):
        for word, tag in _boundaries(first_clause):
            if tag.startswith(("n", "eng")):
                if tag == "nr" and len(word) >= 2 and word not in jieba.posseg.dt.word_tag_tab:
                    name = word
                break
    if name:
        # Juxtaposed person and organization names can be a relationship search.
        # Keep both anchors available to the ordinary multi-entity verifier.
        if extract_zh_company_info(first_clause):
            return None
        other_names = any(word != name and tag == "nr" and word not in jieba.posseg.dt.word_tag_tab
                          for run in _HAN.findall(text) for word, tag in _boundaries(run))
        if other_names or ids:
            return None
        return LookupSubject(name, "person", _description_clues(text, name))
    return LookupSubject(next(iter(ids.values())), "identifier") if ids else None
