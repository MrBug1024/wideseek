"""Query understanding: operators, language, 26-category intent/vertical routing, date ranges & remote LLM rewrite."""
from __future__ import annotations

import datetime as dt
import hashlib
import logging
import re

from ..config import get_settings
from ..keywords import extract_keywords
from ..models import CATEGORIES, ParsedQuery, normalize_category
from ..utils import detect_lang, parse_date

log = logging.getLogger("wideseek.qu")

_SITE = re.compile(r"\bsite:([\w\.\-/]+)", re.I)
_FILETYPE = re.compile(r"\bfiletype:(\w+)", re.I)
_INURL = re.compile(r"\binurl:(\S+)", re.I)
_NOISE = re.compile(
    r"(请问|谢谢|大神|大佬|一下子|帮我|我想|我要|我想知道|我想了解一下|麻烦|跪求|"
    r" urgently| please| can you| could you| help me find| i want to| i need to| tell me)",
    re.I,
)

# (category, vertical, regex) — ordered by specificity so image/people/jobs take priority over generic company mentions
_RULES: list[tuple[str, str, re.Pattern]] = [
    (
        "image",
        "images",
        re.compile(
            r"照片|个人照|工作照|近照|生活照|头像|人脸|高清图|图片|写真|合影|壁纸|"
            r"\b(photo|photos|picture|pictures|portrait|headshot|avatar|image|images|wallpaper)\b",
            re.I,
        ),
    ),
    (
        "jobs",
        "jobs",
        re.compile(
            r"招聘|求职|岗位|职位|校招|社招|内推|实习生|实习岗|薪资|待遇|面经|JD\b|boss直聘|猎聘|拉勾|"
            r"\b(job|jobs|hiring|career|careers|recruiting|recruitment|vacancy|vacancies|job opening|remote job)\b",
            re.I,
        ),
    ),
    (
        "people",
        "people",
        re.compile(
            r"领英|脉脉|个人主页|学者主页|个人履历|个人简历|个人简介|创始人是谁|是谁创立|"
            r"\b(linkedin|linkedin profile|who is|biography|curriculum vitae|scholar profile)\b",
            re.I,
        ),
    ),
    (
        "research paper",
        "academic",
        re.compile(
            r"论文|paper|arxiv|综述|survey|引用|cite|journal|期刊|Conference|benchmark|消融|ablation|"
            r"state[- ]of[- ]the[- ]art|\bSOTA\b| scholar|preprint|实验结果|研究进展|literature|technical report|技术报告",
            re.I,
        ),
    ),
    (
        "github",
        "code",
        re.compile(
            r"github|repo(sitory)?|开源|代码|插件|plugin|\bSDK\b|\bnpm\b|\bpypi\b|pip install|安装|install|"
            r"报错|\berror\b|exception|\bbug\b|调试|debug|\bissue\b|stackoverflow|如何实现|"
            r"how to (implement|fix|install)|\blib(rary)?\b|库|框架|framework|extension|扩展",
            re.I,
        ),
    ),
    (
        "finance",
        "finance",
        re.compile(
            r"财报|年报|季报|招股书|股价|市值|研报|市盈率|营收|净利润|\b(10-K|10-Q|earnings|SEC filing|stock price|IPO|valuation)\b",
            re.I,
        ),
    ),
    (
        "patent",
        "patent",
        re.compile(r"专利|发明人|权利要求|\b(patent|patents|USPTO|prior art)\b", re.I),
    ),
    (
        "legal",
        "legal",
        re.compile(r"法律|法规|法条|判决书|司法解释|合规|\b(statute|lawsuit|court ruling|regulation|GDPR)\b", re.I),
    ),
    (
        "government",
        "government",
        re.compile(r"政务|政策公报|国务院|发改委|工信部|统计公报|\b(government policy|ministry|official gazette)\b", re.I),
    ),
    (
        "medical",
        "medical",
        re.compile(r"临床试验|适应症|不良反应|诊疗指南|药监|\b(clinical trial|medical guideline|FDA approval|dosage)\b", re.I),
    ),
    (
        "news",
        "news",
        re.compile(
            r"新闻|news|头条|今天|今日|最新消息|breaking|announced|刚刚|昨天|昨日|this week|past week|recent(ly)?",
            re.I,
        ),
    ),
    (
        "social",
        "social",
        re.compile(r"twitter|tweet|微博|weibo|小红书|reddit|知乎|quora|论坛|forum|讨论|怎么看|评价|hot|热度|thread", re.I),
    ),
    (
        "company",
        "company",
        re.compile(
            r"公司简介|企业信息|工商信息|工商查询|企查查|天眼查|爱企查|注册资本|股权结构|融资|估值|官网|"
            r"法人|法定代表人|法人代表|实控人|实际控制人|受益所有人|董监高|主要人员|高管|董事长|总经理|监事|"
            r"股东|实缴资本|注册资金|统一社会信用代码|成立日期|营业执照|经营范围|对外投资|分公司|子公司|"
            r"行政处罚|经营异常|被执行人|参保人数|企业年报|股权穿透|上市|股票代码|"
            r"\b(company profile|funding|startup|homepage|crunchbase|legal representative|shareholder)\b",
            re.I,
        ),
    ),
    (
        "documentation",
        "docs",
        re.compile(
            r"文档|docs?|api reference|手册|manual|教程|tutorial|使用说明|how to use|"
            r"\b(?:PEP|RFC|EIP|BIP|JEP)[-\s]?\d{2,5}\b",
            re.I,
        ),
    ),
    (
        "dataset",
        "dataset",
        re.compile(r"数据集|\b(dataset|datasets|benchmark data)\b", re.I),
    ),
]
_REPO_WORDS = re.compile(
    r"github|repo(sitory)?|开源|代码|源码|插件|plugin|框架|framework| lib(rary)? |implementation| SDK | npm | pypi | crates? |包|工具包|sdk",
    re.I,
)
_SUPPRESS = re.compile(r"论文|paper|arxiv|新闻|news|公司简介|工商|融资|funding|招聘|求职|领英|linkedin|照片|头像", re.I)
_DATE_REL = [
    (re.compile(r"(今天|今日|today)"), 1),
    (re.compile(r"(本周|这周|this week|过去一周|last week)"), 7),
    (re.compile(r"(本月|这个月|this month|past month|过去一个月|上个月|last month|最近一个月)"), 31),
    (re.compile(r"(今年|this year|过去一年|past year|最近一年|last year|去年)"), 366),
    (re.compile(r"(最新|最近|latest|recently?|newest)"), 31),
    (re.compile(r"最近(\d+)(天|日)"), 0),
    (re.compile(r"(\d+)\s*days?\s*ago"), 0),
]
_YEAR_RANGE = re.compile(r"(20\d{2})\s*(?:年|[-/~到至])\s*(20\d{2})")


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
            self._sync_vertical_from_category(pq, norm_cat)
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
        if cat in cmap:
            vert, intent = cmap[cat]
            if vert not in pq.verticals:
                pq.verticals.insert(0, vert)
            pq.intent = intent

    # ------------------------------------------------------------------ heuristics
    def heuristic(self, query: str) -> ParsedQuery:
        pq = ParsedQuery(original=query, search_query=query)
        q = query
        sites = [m.group(1).lower().split("/")[0] for m in _SITE.finditer(q)]
        if sites:
            pq.include_domains = sites
            pq.is_site_query = True
            q = _SITE.sub(" ", q)
        m = _FILETYPE.search(q)
        if m:
            q = _FILETYPE.sub(" ", q)
            pq.category = "pdf" if m.group(1).lower() == "pdf" else pq.category
        m = _INURL.search(q)
        if m:
            q = _INURL.sub(" ", q)
        q = _NOISE.sub(" ", q)
        q = re.sub(r"\s+", " ", q).strip(" ?？！!，,。")
        pq.search_query = q or query
        pq.lang = detect_lang(q)

        suppress = bool(_SUPPRESS.search(q))
        for cat, vertical, rx in _RULES:
            if rx.search(q):
                if suppress and vertical == "code" and not re.search(r"github|repo|开源|代码", q, re.I):
                    continue
                # Never hijack a person/photo/job query into "company" just because a company name is mentioned
                if cat == "company" and any(v in pq.verticals for v in ("people", "images", "jobs")):
                    continue
                if vertical not in pq.verticals:
                    pq.verticals.append(vertical)
                if (
                    cat
                    in (
                        "image",
                        "research paper",
                        "news",
                        "company",
                        "people",
                        "jobs",
                        "finance",
                        "patent",
                        "legal",
                        "government",
                        "medical",
                        "dataset",
                    )
                    and not pq.category
                ):
                    pq.category = cat
                if pq.intent == "web" and vertical in (
                    "images",
                    "academic",
                    "code",
                    "news",
                    "people",
                    "jobs",
                    "finance",
                    "legal",
                    "medical",
                ):
                    pq.intent = vertical
                elif vertical == "academic":
                    pq.intent = "academic"
        if _REPO_WORDS.search(q):
            pq.want_repos = True
        if len(pq.verticals) > 2 and "docs" in pq.verticals:
            pq.verticals.remove("docs")
        pq.verticals = pq.verticals[:2]

        today = dt.date.today()
        for rx, days in _DATE_REL:
            m = rx.search(q)
            if m:
                if days == 0 and m.groups() and m.group(1).isdigit():
                    days = int(m.group(1))
                if days:
                    pq.start_date = today - dt.timedelta(days=days)
                    pq.end_date = None
                    break
        m = _YEAR_RANGE.search(q)
        if m:
            pq.start_date = dt.date(int(m.group(1)), 1, 1)
            pq.end_date = dt.date(int(m.group(2)), 12, 31)

        pq.neural_queries = [pq.search_query]
        kw = " ".join(extract_keywords(pq.search_query, 6))
        if kw and kw != pq.search_query.lower():
            pq.neural_queries.append(kw)
        pq.core_entities = self._extract_heuristic_entities(pq.search_query)
        return pq

    @staticmethod
    def _extract_heuristic_entities(query: str) -> list[str]:
        """Fast deterministic extraction of distinctive entities (quoted phrases, Chinese corporate
        brand trade names, compound short brands, person names, spaced specs like PEP 703, model IDs)."""
        from .intent_guard import _COMPOUND_BRAND_SUFFIXES, _PLACE_TOKENS, _SPACED_TECH_ID_RE, _cut
        from .quality import _GENERIC_LOW_IDF, _is_cjk_anchor_token, extract_zh_company_info

        entities: list[str] = []
        seen: set[str] = set()

        def _add(val: str) -> None:
            v = re.sub(r"\s+", " ", val.strip(" '\"“”‘’《》「」")).strip()
            low = v.lower()
            if len(v) >= 2 and low not in _GENERIC_LOW_IDF and low not in seen:
                seen.add(low)
                entities.append(v)

        # 1. Explicit quoted phrases or book/title brackets
        for m in re.finditer(r'["“《「]([^"”》」]{2,40})["”》」]', query):
            _add(m.group(1))

        # 2. Chinese corporate trade names (字号), e.g. 贵阳优创办公商业管理有限公司 -> 优创
        comps = extract_zh_company_info(query)
        comp_fulls = [c["full"] for c in comps]
        for comp in comps:
            _add(comp["brand"])

        # 2b. Compound short Chinese brand names (e.g. "人和数据" in "人和数据江南", "优创办公")
        _brand_bad_chars = set("他她它我你这那哪谁什怎吗呢吧啊的了着过")
        compound_brands: list[str] = []
        for sfx in _COMPOUND_BRAND_SUFFIXES:
            for m_cb in re.finditer(rf"([\u4e00-\u9fff]{{2}}){sfx}", query):
                cb = m_cb.group(0)
                stem = m_cb.group(1)
                if any(cb in full for full in comp_fulls):
                    continue
                if any(ch in _brand_bad_chars for ch in stem) or stem in _PLACE_TOKENS:
                    continue
                if _is_cjk_anchor_token(stem):
                    _add(cb)
                    compound_brands.append(cb)

        # 3. Standalone distinctive 2-4 char CJK tokens (both whitespace-separated & jieba-segmented, e.g. "江南" in "人和数据江南")
        for part in re.split(r"[\s,，。？！\"“”]+", query):
            if any(part in full for full in comp_fulls):
                continue
            if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", part) and _is_cjk_anchor_token(part):
                if not any(part in cb for cb in compound_brands):
                    _add(part)
            elif re.search(r"[\u4e00-\u9fff]{3,}", part):
                work = part
                for cb in compound_brands:
                    work = work.replace(cb, " ")
                for full in comp_fulls:
                    work = work.replace(full, " ")
                for tok in _cut(work):
                    if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", tok) and _is_cjk_anchor_token(tok):
                        _add(tok)

        # 4. Spaced technical specs/versions (e.g. PEP 703, RFC 9110, Python 3.13, Llama 3.1)
        spaced_spans: list[tuple[int, int]] = []
        for m in _SPACED_TECH_ID_RE.finditer(query):
            _add(m.group(0))
            spaced_spans.append(m.span())
        for m in re.finditer(r"\b([A-Za-z][A-Za-z0-9]{1,15}\s+\d+(?:\.\d+)+)\b", query):
            _add(m.group(1))
            spaced_spans.append(m.span())

        # 5. Distinctive Latin/alphanumeric technical identifiers (e.g. vLLM, SGLang, SU7, DeepSeek-R1)
        _generic_en = {
            "how", "what", "why", "when", "where", "who", "which", "the", "and", "for", "with", "from",
            "best", "latest", "new", "news", "paper", "github", "docs", "api", "tutorial", "guide",
            "review", "photo", "image", "video", "install", "error", "fix", "python", "vs", "free",
        }
        for m in re.finditer(r"\b(?:[A-Z][A-Za-z0-9]*(?:[-_.][A-Za-z0-9]+)+|[a-z]*[A-Z][A-Za-z0-9]*|[A-Za-z]+\d+(?:\.\d+)*)\b", query):
            if any(m.start() >= s0 and m.end() <= s1 for s0, s1 in spaced_spans):
                continue
            tok = m.group(0)
            if len(tok) >= 2 and tok.lower() not in _generic_en:
                _add(tok)

        return entities[:5]

    @staticmethod
    def _worth_llm(pq: ParsedQuery, *, explicit: bool = False) -> bool:
        q = pq.search_query
        if pq.is_site_query:
            return False
        if explicit:
            return len(q) >= 6
        if len(q) < 12:
            return False
        # Skip 2-4s LLM rewrite on already-crisp keyword queries without conversational clauses!
        cjk = len(re.findall(r"[\u4e00-\u9fff]", q))
        if cjk > 0:
            has_clause_punct = bool(re.search(r"[，,。？！；：]", q))
            has_conv_cue = bool(
                re.search(r"(怎么|如何|为什么|为何|是什么|有哪些|哪些|请问|帮我|曾经|之前|后来|离职|意思)", q)
            )
            parts = [p for p in q.split() if p]
            # Crisp keyword list or compact comparison ("对比 vLLM、SGLang 与 TensorRT-LLM 核心架构差异")
            # where heuristic already extracted crisp entities needs zero LLM rewrite
            if not has_clause_punct and not has_conv_cue and (
                (len(parts) <= 5 and max((len(p) for p in parts), default=0) <= 18)
                or (len(pq.core_entities) >= 2 and len(q) <= 44)
            ):
                return False
            return cjk >= 10 or (cjk >= 6 and (has_clause_punct or has_conv_cue))
        words = re.findall(r"[A-Za-z0-9_.\-]+", q)
        has_nl_q = bool(re.search(r"\b(how|why|what|which|explain|compare|difference|who|can|should|where)\b", q, re.I))
        return (len(words) >= 6 and has_nl_q) or len(words) >= 9

    async def _llm_enhance(self, pq: ParsedQuery) -> None:
        from ..llm.client import LLMClient

        prompt = f"""You are a search query analyser for a web search engine. Convert the user's query into a crisp, high-precision search query and return strict JSON only.
Query: {pq.original}

Important rules:
1. "search_query": 2-6 compact keywords in the query's language. Drop conversational filler ("请找到/曾经在/后面离职去了/帮我找").
   - When searching for a PERSON (e.g. LinkedIn, bio, photo), lead with the PERSON'S NAME and short company/brand name (drop verbose legal suffixes like "有限责任公司"/"股份有限公司" so business registries like 企查查 don't hijack the results!).
2. "core_entities": 1-3 primary distinctive entity names that MUST appear in relevant results (e.g. ["杨大琼"], ["优创", "白巧"], ["罗磊", "人和致远"], ["vLLM"]). Never put generic city names ("贵阳") or suffixes ("有限公司") alone as core_entities.
3. "expansions": 1-2 alternative concise search queries that ALWAYS preserve the core target entity.
   - CRITICAL: NEVER translate domestic Chinese local SME/company names or domestic Chinese person names into English/Pinyin (e.g. NEVER invent "Guiyang Youchuang Office Commercial Management Co Ltd") unless the user explicitly asks for LinkedIn/overseas/academic info!
   - NEVER generate vague partial fragments that drop the target entity (like "贵阳 创办").
4. "category": one of {CATEGORIES}. Do NOT pick "company" if the user is looking for a PERSON's profile/LinkedIn ("people") or a PERSON's photo ("image")!
5. "intent": one of web|academic|code|news|company|social|people|jobs|finance|legal|medical|images.
6. "language": ISO code (zh/en/...).
7. "start_date": YYYY-MM-DD or null, "end_date": YYYY-MM-DD or null (only if time range implied).
8. "domains": list of domains explicitly requested (or [])."""
        ck = "qu:v5:" + hashlib.md5(pq.original.encode("utf-8")).hexdigest()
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

        if data.get("search_query") and len(str(data["search_query"])) >= 2:
            cand = str(data["search_query"]).strip()
            run_q, _verdict = guard_query(cand, intent)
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
            run_q, _verdict = guard_query(cand, intent)
            if run_q and run_q != pq.search_query:
                exps.append(run_q)
        pq.neural_queries = list(dict.fromkeys([pq.search_query] + exps))[:4]
        llm_cat = normalize_category(data.get("category"))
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
        sd, ed = parse_date(data.get("start_date")), parse_date(data.get("end_date"))
        if sd:
            pq.start_date = sd
        if ed:
            pq.end_date = ed
        doms = [str(d).lower() for d in (data.get("domains") or []) if d]
        for d in doms:
            if d not in pq.include_domains:
                pq.include_domains.append(d)
        pq.used_llm = True
