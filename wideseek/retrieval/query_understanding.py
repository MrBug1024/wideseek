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
            r"\b(company profile|funding|startup|homepage|crunchbase)\b",
            re.I,
        ),
    ),
    (
        "documentation",
        "docs",
        re.compile(r"文档|docs?|api reference|手册|manual|教程|tutorial|使用说明|how to use", re.I),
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
        if want_llm and s.llm_configured and self._worth_llm(pq):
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
        return pq

    @staticmethod
    def _worth_llm(pq: ParsedQuery) -> bool:
        q = pq.search_query
        if pq.is_site_query or len(q) < 12:
            return False
        cjk = len(re.findall(r"[\u4e00-\u9fff]", q))
        if cjk >= 6 or (cjk >= 4 and re.search(r"[，,。？！]", q)):
            return True
        words = re.findall(r"[A-Za-z]+", q)
        return len(words) >= 6 or bool(re.search(r"\b(how|why|what|which|explain|compare|difference|who)\b", q, re.I))

    async def _llm_enhance(self, pq: ParsedQuery) -> None:
        from ..llm.client import LLMClient

        prompt = f"""You are a search query analyser for a web search engine. Convert the user's query into a crisp, high-precision search query and return strict JSON only.
Query: {pq.original}

Important rules:
1. "search_query": 2-6 compact keywords in the query's language. Drop conversational filler ("请找到/曾经在/后面离职去了/帮我找").
   - When searching for a PERSON (e.g. LinkedIn, bio, photo), lead with the PERSON'S NAME and short company/brand name (drop verbose legal suffixes like "有限责任公司"/"股份有限公司" so business registries like 企查查 don't hijack the results!).
2. "core_entities": 1-3 primary target entity names that MUST match relevant results (e.g. ["杨大琼"], ["罗磊", "人和致远"], ["vLLM"]).
3. "expansions": 2-3 alternative concise search queries (include an English or Pinyin+English query if useful, e.g. for LinkedIn/tech/papers).
4. "category": one of {CATEGORIES}. Do NOT pick "company" if the user is looking for a PERSON's profile/LinkedIn ("people") or a PERSON's photo ("image")!
5. "intent": one of web|academic|code|news|company|social|people|jobs|finance|legal|medical|images.
6. "language": ISO code (zh/en/...).
7. "start_date": YYYY-MM-DD or null, "end_date": YYYY-MM-DD or null (only if time range implied).
8. "domains": list of domains explicitly requested (or [])."""
        ck = "qu:v4:" + hashlib.md5(pq.original.encode("utf-8")).hexdigest()
        try:
            data = await LLMClient.get().chat_json(
                [{"role": "system", "content": "You output strict JSON."}, {"role": "user", "content": prompt}],
                cache_key=ck,
                temperature=0.0,
                timeout=10.0,
                max_tokens=340,
                enable_thinking=False,
            )
        except Exception as e:  # noqa: BLE001
            log.debug("query LLM skipped: %s", e)
            return
        if not data:
            return
        if data.get("search_query") and len(str(data["search_query"])) >= 2:
            pq.search_query = str(data["search_query"]).strip()
        ents = [str(x).strip() for x in (data.get("core_entities") or []) if str(x).strip()]
        if ents:
            pq.core_entities = ents[:4]
        exps = [str(x).strip() for x in (data.get("expansions") or []) if str(x).strip()]
        pq.neural_queries = list(dict.fromkeys([pq.search_query] + exps))[:4]
        llm_cat = normalize_category(data.get("category"))
        if llm_cat and llm_cat != "general" and llm_cat in CATEGORIES and not pq.category:
            # Don't let LLM override a clear people/image intent with company
            if not (llm_cat == "company" and any(v in pq.verticals for v in ("people", "images"))):
                pq.category = llm_cat
        intent = data.get("intent")
        if intent in (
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
            pq.intent = intent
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
            if intent in vmap and vmap[intent] not in pq.verticals:
                pq.verticals.append(vmap[intent])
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
