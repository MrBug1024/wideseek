"""Query understanding: operators, language, 26-category intent/vertical routing, date ranges & remote LLM rewrite."""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re
from functools import lru_cache

from ..config import get_settings
from ..keywords import extract_keywords
from ..models import CATEGORIES, ParsedQuery, normalize_category
from ..utils import detect_lang

log = logging.getLogger("wideseek.qu")

_SITE = re.compile(r"(?<![\w-])(-?)site:([\w.\-/]+)", re.I)
_FILETYPE = re.compile(r"\bfiletype:(\w+)", re.I)
_INURL = re.compile(r"\binurl:(\S+)", re.I)
_YEAR_RANGE = re.compile(r"(20\d{2})\s*(?:年|[-/~到至])\s*(20\d{2})")


@lru_cache(maxsize=2048)
def _relative_start(query: str, language: str, today: dt.date) -> dt.date | None:
    from dateparser import DateDataParser
    from dateparser.search import search_dates

    base = dt.datetime.combine(today, dt.time.min)
    options = {"PARSERS": ["relative-time"], "RELATIVE_BASE": base}
    found = search_dates(query, languages=[language], settings=options)
    if not found:
        return None
    phrase, instant = found[0][0], found[0][1]
    if instant.date() < today:
        return instant.date()
    if instant.date() == today:
        period = DateDataParser(languages=[language], settings=options).get_date_data(phrase).period
        if period == "week":
            return today - dt.timedelta(days=today.weekday())
        if period == "month":
            return today.replace(day=1)
        if period == "year":
            return today.replace(month=1, day=1)
        return today
    return None


def _query_topic(query: str) -> str | None:
    from ..lexicon import code_context, frequencies, infer_topic, topic_scores
    from .intent_guard import _CJK_RE, _SPEC_RE, _VERSION_RE
    from .names import _boundaries, extract_zh_company_info
    from .subject import lookup_subject

    subject = lookup_subject(query)
    focus = re.split(r"[,，;；。]", query)[-1].strip() or query
    if subject and (subject.kind == "identifier" or focus != query):
        # A strongly typed requested object can still route a named lookup to its
        # own vertical. Ambiguous contextual descriptors keep broader coverage.
        nouns = [w for w, tag in _boundaries(focus) if tag == "n" and w != subject.value]
        if nouns:
            scores = [(k, v) for k, v in topic_scores(nouns[-1]) if not k.startswith("provider:")]
            if scores and scores[0][1] > 2 * sum(v for _, v in scores[1:]) and infer_topic(nouns[-1]) == scores[0][0]:
                return scores[0][0]
        return "general" if subject.kind == "identifier" else "people"

    # Distinguish a requested artifact from an organization mentioned as background.
    organizations = extract_zh_company_info(focus)
    for company in organizations:
        rest = focus.replace(company["full"], " ").strip()
        if rest:
            focus = rest
    # In possessive constructions the last noun phrase names the requested object.
    words = _boundaries(focus)
    possessives = [i for i, (_, tag) in enumerate(words) if tag == "uj"]
    object_text = "".join(word for word, _ in words[possessives[-1] + 1:]) if possessives else ""
    topic = (infer_topic(object_text) if object_text else None) or infer_topic(focus)
    if _SPEC_RE.search(query) and _VERSION_RE.search(query):
        return "documentation"
    if re.search(r"\bpdf\b", focus, re.I):  # explicit media format
        return "pdf"
    if topic is None or topic == "social":
        named = any(tag.startswith("nr") for run in _CJK_RE.findall(query) for _, tag in _boundaries(run))
        latin_names = re.findall(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b", query)
        if named or any(any(word.casefold() not in frequencies() for word in name.split()) for name in latin_names):
            return "people"
    if topic is None and code_context(focus):
        return "github"
    return topic or ("company" if organizations else None)


class QueryUnderstanding:
    async def understand(
        self,
        query: str,
        *,
        category: str | None = None,
        use_llm: bool | None = None,
        language: str | None = None,
    ) -> ParsedQuery:
        s = get_settings()
        query = query.strip()
        pq = self.heuristic(query)
        if category:
            norm_cat = normalize_category(category)
            pq.category = norm_cat
            pq.explicit_category = True
            pq.verticals.clear()
            self._sync_vertical_from_category(pq, norm_cat)
            pq.want_repos = norm_cat == "github"
        if language:
            pq.lang = language
        want_llm = s.llm_query_understanding if use_llm is None else use_llm
        if want_llm and s.llm_configured and self._worth_llm(pq, explicit=(use_llm is True)):
            await self._llm_enhance(pq)
        return pq

    @staticmethod
    def _sync_vertical_from_category(pq: ParsedQuery, cat: str | None) -> None:
        if not cat:
            return
        cmap = {
            "research paper": ("academic", "academic"),
            "github": ("code", "code"),
            "documentation": ("docs", "web"),
            "news": ("news", "news"),
            "social": ("social", "social"),
            "people": ("people", "people"),
            "jobs": ("jobs", "jobs"),
            "company": ("company", "company"),
            "finance": ("finance", "finance"),
            "legal": ("legal", "legal"),
            "medical": ("medical", "medical"),
            "image": ("images", "images"),
            "video": ("videos", "web"),
            "encyclopedia": ("encyclopedia", "web"),
        }
        vert, intent = cmap.get(cat, (cat, "web"))
        if vert not in pq.verticals:
            pq.verticals.insert(0, vert)
        pq.intent = intent

    # ------------------------------------------------------------------ heuristics
    def heuristic(self, query: str) -> ParsedQuery:
        pq = ParsedQuery(original=query, search_query=query)
        q = query
        for match in _SITE.finditer(q):
            domains = pq.exclude_domains if match[1] else pq.include_domains
            domains.append(match[2].lower().partition("/")[0])
            pq.is_site_query = True
        if pq.is_site_query:
            q = _SITE.sub(" ", q)
        pq.literal_web_query = " ".join(q.split()) if pq.is_site_query else query
        m = _FILETYPE.search(q)
        if m:
            q = _FILETYPE.sub(" ", q)
            if m.group(1).lower() == "pdf":
                pq.category = "pdf"
                pq.explicit_category = True
        m = _INURL.search(q)
        if m:
            q = _INURL.sub(" ", q)
        q = re.sub(r"\s+", " ", q).strip(" ?？！!，,。")
        pq.search_query = q or query
        pq.lang = detect_lang(q)

        topic = _query_topic(q)
        if topic and not pq.category:
            pq.category = topic
            if topic != "general":
                self._sync_vertical_from_category(pq, topic)
            pq.want_repos = topic == "github"

        today = dt.date.today()
        if pq.lang in {"en", "zh"}:
            pq.start_date = _relative_start(q, pq.lang, today)
        if pq.start_date and not pq.category:
            pq.category = "news"
            self._sync_vertical_from_category(pq, "news")
        m = _YEAR_RANGE.search(q)
        if m:
            pq.start_date = dt.date(int(m.group(1)), 1, 1)
            pq.end_date = dt.date(int(m.group(2)), 12, 31)

        pq.neural_queries = [pq.search_query]
        kw = " ".join(extract_keywords(pq.search_query, 6))
        if kw and kw != pq.search_query.lower():
            pq.neural_queries.append(kw)
        from .intent_guard import build_intent
        from .quality import extract_query_anchors

        named = build_intent(pq.search_query).anchors
        if named:
            subjects = set(extract_query_anchors(pq).distinctive_terms)
            pq.core_entities = [a for a in named if a.casefold() in subjects][:5]
            if not pq.core_entities:
                pq.core_entities = [part for part in pq.search_query.split() if part.casefold() in subjects][:5]
        return pq

    @staticmethod
    def _worth_llm(pq: ParsedQuery, *, explicit: bool = False) -> bool:
        q = pq.search_query
        if pq.is_site_query:
            return False
        if explicit:
            return len(q) >= 6
        if len(q) < 12:
            return False
        if re.search(r"[，,。？！；：?]", q):
            return True
        return len(q.split()) >= 8 or (len(q) > 32 and len(q.split()) < 3)

    async def _llm_enhance(self, pq: ParsedQuery) -> None:
        from ..llm.client import LLMClient

        prompt = f"""Describe the user's information need as strict JSON. Preserve the subject and constraints.
Query: {pq.original}
Use search_query for a concise faithful query, core_entities for literal identifying names,
expansions for up to two faithful alternatives, category for one of {CATEGORIES}, and intent for
web|academic|code|news|company|social|people|jobs|finance|legal|medical|images.
Return language as an ISO code."""
        ck = "qu:v7:" + hashlib.md5(pq.original.encode("utf-8")).hexdigest()
        try:
            client = LLMClient.get()
            data = await client.chat_json(
                [{"role": "system", "content": "You output strict JSON."}, {"role": "user", "content": prompt}],
                cache_key=ck,
                model=getattr(client, "fast_model", None),
                temperature=0.0,
                timeout=6.5,
                max_tokens=300,
                enable_thinking=False,
            )
        except Exception as e:  # noqa: BLE001
            log.debug("query LLM skipped: %s", e)
            return
        if not data:
            return

        # Query faithfulness guard: the rewriter may compress the query, but it must never
        # re-target it at a different subject (that is how "search A" turns into "search B/C").
        from .intent_guard import build_intent, guard_query, query_faithfulness

        intent = build_intent(pq.original)

        def grounded_variant(value: str) -> str | None:
            # Explicit scope has already been parsed. Rewrites cannot introduce
            # additional search operators through a second channel.
            from .subject import _OPERATOR_RE

            candidate = _OPERATOR_RE.sub(" ", value)
            return guard_query(candidate, intent)[0]

        if data.get("search_query") and len(str(data["search_query"])) >= 2:
            cand = str(data["search_query"]).strip()
            run_q = grounded_variant(cand)
            pq.search_query = run_q if run_q else pq.search_query
        ents = [str(x).strip() for x in (data.get("core_entities") or []) if str(x).strip()]
        if ents:
            # Keep only entities that actually occur in the user's question (never invented ones).
            kept_ents = [e for e in ents if query_faithfulness(e, intent).ok or e.lower() in (pq.original or "").lower()]
            if kept_ents:
                pq.core_entities = kept_ents[:4]
        exps: list[str] = []
        for raw_exp in data.get("expansions") or []:
            cand = str(raw_exp).strip()
            if len(cand) < 2:
                continue
            # Variants are sanitized, so an invented entity can never reach a provider.
            run_q = grounded_variant(cand)
            if run_q and run_q != pq.search_query:
                exps.append(run_q)
        pq.neural_queries = list(dict.fromkeys([pq.search_query] + exps))[:4]
        llm_cat = data.get("category")
        if llm_cat and llm_cat != "general" and llm_cat in CATEGORIES and not pq.category:
            # Don't let LLM override a clear people/image intent with company
            if not (llm_cat == "company" and any(v in pq.verticals for v in ("people", "images"))):
                pq.category = llm_cat
        llm_intent = data.get("intent")
        if llm_intent in (
            "web",
            "academic",
            "code",
            "news",
            "company",
            "social",
            "people",
            "jobs",
            "finance",
            "legal",
            "medical",
            "images",
        ):
            pq.intent = llm_intent
            vmap = {
                "academic": "academic",
                "code": "code",
                "news": "news",
                "social": "social",
                "people": "people",
                "jobs": "jobs",
                "finance": "finance",
                "legal": "legal",
                "medical": "medical",
                "images": "images",
            }
            if llm_intent in vmap and vmap[llm_intent] not in pq.verticals:
                pq.verticals.append(vmap[llm_intent])
        if data.get("language"):
            pq.lang = str(data["language"]).split("-")[0]
        # Hard scopes come from the caller and parsed operators. A planner may
        # infer a useful topic, but cannot assert a publication window or host.
        pq.used_llm = True
