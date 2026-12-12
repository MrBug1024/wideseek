"""Ground query rewrites in literal user spans and aliases verified from results."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

from ..keywords import salient_terms, tokenize_for_match
from .names import _boundaries, extract_zh_company_info, is_compound, short_compounds
from .subject import _OPERATOR_RE, LookupSubject, lookup_subject

_QUOTED_RE = re.compile(r'["“《「]([^"”》」]+)["”》」]')
_CJK_RE = re.compile(r"[\u3400-\u9fff]+")
_LATIN_RE = re.compile(r"(?:[0-9]*[a-zA-Z])[a-zA-Z0-9_.+#-]*")
_SPEC_RE = re.compile(r"(?<![A-Za-z])([A-Z]{2,})[-_ ]+0*(\d+(?:-\d+)?)(?![.\d])")
_VERSION_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]+ +\d+(?:\.\d+)+\b")


def _norm(text: str) -> str:
    return "".join(c for c in text.casefold() if c.isalnum())


@dataclass(frozen=True)
class IntentSpec:
    """The user's actual information need, reduced to mandatory anchors."""

    question: str
    anchors: tuple[str, ...] = ()
    soft_terms: tuple[str, ...] = ()
    quoted: tuple[str, ...] = ()
    source: str = "current"  # "current" | "inherited"
    tokens: tuple[str, ...] = field(default=(), repr=False)
    # Full Chinese company names found in the question (best possible query anchor).
    companies: tuple[dict[str, str], ...] = ()
    # Facet words the user actually asked for ("法人", "注册资本", "价格" ...).
    facets: tuple[str, ...] = ()
    # Verified co-referent entity aliases discovered from live multi-anchor hits (e.g. full legal
    # name "贵州人和致远数据服务有限责任公司" discovered for short brand "人和数据").
    verified_aliases: tuple[str, ...] = ()

    subject: LookupSubject | None = None

    @property
    def primary(self) -> str | None:
        return self.anchors[0] if self.anchors else None

    @property
    def enforceable(self) -> bool:
        """Whether a candidate query can be judged at all (needs at least one anchor/token)."""
        return bool(self.anchors or self.tokens)

    def describe(self) -> str:
        if self.anchors:
            return " / ".join(self.anchors[:4])
        return " / ".join(self.tokens[:4])

    def with_verified_aliases(self, aliases: list[str] | tuple[str, ...]) -> IntentSpec:
        """Return an updated IntentSpec permitting verified co-referent aliases of the user's target."""
        cleaned: list[str] = list(self.verified_aliases)
        seen = {_norm(x) for x in cleaned if _norm(x)}
        for a in aliases:
            v = (a or "").strip()
            n = _norm(v)
            if len(v) >= 2 and n and n not in seen:
                seen.add(n)
                cleaned.append(v)
        if len(cleaned) == len(self.verified_aliases):
            return self
        return replace(self, verified_aliases=tuple(cleaned[:10]))


@dataclass(frozen=True)
class Faithfulness:
    """Verdict of the guard on a candidate query.

    ``ok`` means the query was already safe to execute (anchored AND free of foreign entities).
    Otherwise ``action`` records what the guard did: ``sanitized`` (foreign terms stripped),
    ``rebuilt`` (replaced by an anchor-first query) or ``rejected`` (nothing safe could be built).
    """

    ok: bool
    matched: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    coverage: float = 0.0
    reason: str = ""  # "" | "unrelated" | "anchor_lost" | "foreign_entity" | "empty"
    action: str = "keep"  # keep | sanitized | rebuilt | rejected
    removed: tuple[str, ...] = ()

    @property
    def drifted(self) -> bool:
        return not self.ok


def build_intent(text: str, *, fallback_text: str | None = None) -> IntentSpec:
    """Derive mandatory anchors from the user's own words.

    ``fallback_text`` (e.g. the previous user turn) is only used when the current message
    carries no anchor of its own — a pure follow-up such as "那他的照片呢" — and the resulting
    spec is marked ``source="inherited"``.
    """
    spec = _build_intent_one(text, source="current")
    if spec.anchors or not fallback_text:
        return spec
    inherited = _build_intent_one(fallback_text, source="inherited")
    if not inherited.anchors:
        return spec
    return IntentSpec(
        question=spec.question or inherited.question,
        anchors=inherited.anchors,
        soft_terms=tuple(dict.fromkeys(inherited.soft_terms + spec.soft_terms)),
        quoted=inherited.quoted,
        source="inherited",
        tokens=tuple(dict.fromkeys(spec.tokens + inherited.tokens)),
        companies=inherited.companies,
        subject=inherited.subject,
        facets=tuple(dict.fromkeys(spec.facets + inherited.facets)),
    )


def _build_intent_one(text: str, *, source: str) -> IntentSpec:
    raw = _OPERATOR_RE.sub(" ", text).strip()
    quoted = tuple(m.group(1).strip() for m in _QUOTED_RE.finditer(raw))
    companies = tuple(extract_zh_company_info(raw))
    anchors = list(quoted) + [c["brand"] for c in companies]
    remainder = raw
    for value in (*quoted, *(c["full"] for c in companies)):
        remainder = remainder.replace(value, " ")
    for pattern in (_VERSION_RE, _SPEC_RE):
        anchors.extend(m.group() for m in pattern.finditer(remainder))
        remainder = pattern.sub(" ", remainder)
    for part in remainder.split():
        if len(part) >= 2 and _CJK_RE.fullmatch(part) and len(_boundaries(part)) == 1:
            # A leading standalone name in an otherwise mixed-script query is an explicit anchor.
            if part == remainder.split()[0] and _LATIN_RE.search(remainder):
                anchors.append(part)
    compounds = short_compounds(remainder)
    for term in compounds:
        anchors.append(term)
        remainder = remainder.replace(term, " ")
    latin = _LATIN_RE.findall(remainder)
    # Reserve the bounded anchor budget for informative spans from the whole
    # question. Conversational prefixes can precede every identifying term.
    anchors.extend(salient_terms(latin, max(0, 8 - len(anchors))))
    nouns: list[str] = []
    grammatical_reference = False
    for run in _CJK_RE.findall(remainder):
        for word, tag in _boundaries(run):
            if tag == "r":
                grammatical_reference = True
            if len(word) < 2:
                continue
            if tag.startswith(("nr", "nt")) or (tag == "ns" and not companies and not latin):
                anchors.append(word)
            elif tag.startswith("n"):
                nouns.append(word)
    if not anchors and not grammatical_reference:
        anchors.extend(nouns)
    subject = lookup_subject(raw)
    ordered = [subject.value] if subject else list(dict.fromkeys(anchors))
    terms = tokenize_for_match(raw)
    soft = tuple(t for t in terms if not any(t in a.casefold() for a in ordered))
    return IntentSpec(question=text.strip(), anchors=tuple(ordered[:8]), tokens=terms, quoted=quoted,
                      companies=companies, soft_terms=soft, facets=soft, source=source, subject=subject)


def image_name_in(text: str, span: str) -> bool:
    if span.isascii():
        return re.search(r"(?<![\w])" + re.escape(span) + r"(?![\w])", text, re.I | re.ASCII) is not None
    if span.casefold() in text.casefold():
        return True
    if is_compound(span):
        return re.search(re.escape(span[:2]) + r"[\u3400-\u9fff]{1,4}" + re.escape(span[2:]), text) is not None
    return False


def requested_image_names(intent: IntentSpec) -> set[str]:
    names = {*intent.quoted, *(company["brand"] for company in intent.companies)}
    if intent.subject:
        names.update((intent.subject.value, *intent.subject.clues))
    # Proper names and organizations supplied together disambiguate namesakes.
    # Keep the original spellings, independently of which image index found a page.
    for term in intent.anchors:
        if not term.isascii() and (
            is_compound(term) or any(t.startswith(("nr", "nt", "ns")) for _, t in _boundaries(term))
        ):
            names.add(term)
    for match in re.finditer(r"\b[A-Z][a-z]+(?:[ -][A-Z][a-z]+)+\b", intent.question):
        phrase = match.group()
        # Sentence-initial capitalization alone is weak evidence for the start of a name.
        # The suffix remains a literal anchor; the full question is still reviewed.
        if match.start() == 0 and len(phrase.split()) >= 3:
            phrase = phrase.split(" ", 1)[1]
        names.add(phrase)
    return names


def _anchor_in_query(anchor: str, query_raw: str, qn: str) -> bool:
    if _norm(anchor) in qn:
        return True
    return bool(is_compound(anchor) and re.search(
        rf"{re.escape(anchor[:2])}[\u3400-\u9fff]{{1,4}}{re.escape(anchor[2:])}", query_raw))


def query_faithfulness(query: str, intent: IntentSpec) -> Faithfulness:
    """Judge whether ``query`` still searches for the user's intent."""
    qn = _norm(query)
    if not qn:
        return Faithfulness(ok=False, reason="empty")
    if not intent.enforceable:
        return Faithfulness(ok=True, coverage=1.0)

    if intent.subject:
        # Search operators scope a query and cannot stand in for its subject.
        ok = intent.subject.in_query(query)
        return Faithfulness(ok=ok, matched=intent.anchors if ok else (), missing=() if ok else intent.anchors,
                            coverage=float(ok), reason="" if ok else "anchor_lost")

    matched = tuple(a for a in intent.anchors if _anchor_in_query(a, query, qn))
    if not matched and intent.verified_aliases:
        if any(_norm(va) in qn for va in intent.verified_aliases if _norm(va)):
            matched = (intent.anchors[0],) if intent.anchors else ("verified_alias",)
    missing = tuple(a for a in intent.anchors if a not in matched)
    coverage = (len(matched) / len(intent.anchors)) if intent.anchors else 1.0

    if intent.anchors:
        if matched:
            return Faithfulness(ok=True, matched=matched, missing=missing, coverage=coverage)
        # No anchor survived: either a generic fragment of the question, or a different topic.
        soft_overlap = any(_norm(t) in qn for t in intent.soft_terms if _norm(t))
        return Faithfulness(
            ok=False,
            missing=missing,
            coverage=0.0,
            reason="anchor_lost" if soft_overlap else "unrelated",
        )

    # No hard anchors (fully generic question): require at least one shared token.
    overlap = any(_norm(t) in qn for t in intent.tokens if _norm(t))
    return Faithfulness(ok=overlap, coverage=1.0 if overlap else 0.0, reason="" if overlap else "unrelated")


def _foreign_terms(query: str, intent: IntentSpec) -> list[str]:
    grounded = " ".join((intent.question, *intent.anchors, *intent.verified_aliases)).casefold()
    residual = _OPERATOR_RE.sub(" ", query)
    for known in sorted((*intent.verified_aliases, *(c["full"] for c in intent.companies)), key=len, reverse=True):
        residual = residual.replace(known, " ")
    foreign = [m.group(1) for m in _QUOTED_RE.finditer(residual) if m.group(1).casefold() not in grounded]
    for comp in extract_zh_company_info(residual):
        if comp["brand"].casefold() not in grounded:
            foreign.append(comp["full"])
    words = [pair for run in _CJK_RE.findall(residual) for pair in _boundaries(run)]
    generic_subject = not intent.anchors or all(not a.isascii() and not is_compound(a) for a in intent.anchors) and not intent.companies
    changes_place = any(tag == "ns" and word not in grounded for word, tag in words)
    foreign.extend(word for word, tag in words if len(word) >= 2 and word not in grounded
                   and (tag.startswith(("nr", "ns", "nt")) or ((changes_place or generic_subject) and tag.startswith("n"))))
    if not query_faithfulness(query, intent).ok:
        foreign.extend(w for w in _LATIN_RE.findall(residual) if w.casefold() not in grounded)
    return list(dict.fromkeys(foreign))


def _strip_terms(query: str, terms: list[str]) -> str:
    for term in sorted(terms, key=len, reverse=True):
        query = query.replace(term, " ")
    return " ".join(query.split())


def repair_query(query: str, intent: IntentSpec, *, max_words: int = 16) -> str:
    """Backwards-compatible alias: sanitize, then guarantee the result is anchored."""
    return guard_query(query, intent, max_words=max_words)[0] or fallback_query(intent, max_words=max_words)


def guard_query(query: str, intent: IntentSpec, *, max_words: int = 16) -> tuple[str | None, Faithfulness]:
    """Return ``(query_to_execute, verdict)``.

    Hard invariant: the returned query contains at least one anchor from the user's own question
    and contains **no entity the user did not mention**.  A drifted query is therefore never sent
    to a search engine — it is sanitized down to the user's intent, or rebuilt from it.
    """
    q = " ".join((query or "").split())
    if not q:
        return None, Faithfulness(ok=False, reason="empty", action="rejected")
    if not intent.enforceable:
        return q, Faithfulness(ok=True, coverage=1.0)

    # Only allow an expanded spelling of a compound if a verified result supplied it.
    for anchor in intent.anchors:
        if is_compound(anchor):
            pattern = rf"{re.escape(anchor[:2])}[\u3400-\u9fff]{{1,4}}{re.escape(anchor[2:])}"
            def verified_form(match: re.Match[str], literal: str = anchor) -> str:
                form = match.group()
                return form if form in intent.question or any(form in alias for alias in intent.verified_aliases) else literal

            q = re.sub(pattern, verified_form, q)
    foreign = _foreign_terms(q, intent)
    anchored = query_faithfulness(q, intent)
    if not foreign and anchored.ok:
        return q, Faithfulness(
            ok=True,
            matched=anchored.matched,
            missing=anchored.missing,
            coverage=anchored.coverage,
        )

    # 1. Strip everything the user did not write.
    sanitized = _strip_terms(q, foreign) if foreign else q
    s_faith = query_faithfulness(sanitized, intent) if sanitized else Faithfulness(ok=False, reason="empty")
    if sanitized and s_faith.ok and query_faithfulness(" ".join(sanitized.split()[:max_words]), intent).ok:
        sanitized = " ".join(sanitized.split()[:max_words])
        return sanitized, Faithfulness(
            ok=False,
            matched=s_faith.matched,
            missing=s_faith.missing,
            coverage=s_faith.coverage,
            reason="foreign_entity" if foreign else anchored.reason,
            action="sanitized",
            removed=tuple(foreign),
        )

    # 2. Nothing usable survived -> rebuild an anchor-first query from the user's own words.
    rebuilt = fallback_query(intent, max_words=max_words)
    if intent.subject:
        # Recover the planner's literal clue as a second angle on the same subject.
        context = [t for t in tokenize_for_match(_OPERATOR_RE.sub(" ", sanitized)) if t in intent.soft_terms]
        rebuilt = " ".join([intent.subject.value, *context][:max_words])
    if not rebuilt:
        return None, Faithfulness(ok=False, reason=anchored.reason or "unrelated", action="rejected", removed=tuple(foreign))
    r_faith = query_faithfulness(rebuilt, intent)
    if not r_faith.ok:
        return None, Faithfulness(ok=False, reason=anchored.reason or "unrelated", action="rejected", removed=tuple(foreign))
    return rebuilt, Faithfulness(
        ok=False,
        matched=r_faith.matched,
        missing=r_faith.missing,
        coverage=r_faith.coverage,
        reason="foreign_entity" if foreign else (anchored.reason or "anchor_lost"),
        action="rebuilt",
        removed=tuple(foreign),
    )


def fallback_query(intent: IntentSpec, *, max_words: int = 8) -> str:
    if intent.subject:
        return intent.subject.value
    words = intent.question.split()
    if len(words) <= max_words and intent.source != "inherited":
        return " ".join(words)
    return " ".join(list(dict.fromkeys((*intent.anchors, *words)))[:max_words])
