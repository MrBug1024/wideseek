"""Query faithfulness guard — the ONE contract that keeps every generated search query anchored
to the USER'S actual question.

Why this module exists
----------------------
WideSeek generates search queries with LLMs in three places (the Agent tool-call loop, the
query-understanding rewriter/expander, and the deep-search hop-2 planner).  Historically each
of them trusted the LLM blindly, while the whole precision stack (fusion gates, strict noise
filter, graded rerank) was anchored to *whatever query the LLM emitted*.  A single drifted
query therefore did not just return noisy results — it made the entire precision pipeline
optimise for the WRONG target ("search A, get B and C").

This module makes that drift impossible to express:

* :func:`build_intent` derives the mandatory anchors (quoted phrases, Chinese corporate brand
  names, distinctive CJK names, technical identifiers) from the user's own words.
* :func:`query_faithfulness` decides whether a candidate query still targets that intent.
* :func:`guard_query` repairs a query that lost its anchor, or rejects a query that is about
  something else entirely.
* :func:`fallback_query` guarantees that the turn still searches A when the planner keeps
  drifting.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..keywords import tokenize_for_match
from .quality import _GENERIC_LOW_IDF, _NON_ALNUM_CJK_RE, _TYPE_CUE_STRIP_RE, extract_zh_company_info

__all__ = [
    "IntentSpec",
    "Faithfulness",
    "build_intent",
    "query_faithfulness",
    "repair_query",
    "guard_query",
    "fallback_query",
]

# Search operators / conversational filler that must never become an anchor.
_OPERATOR_RE = re.compile(r"\b(?:site|filetype|inurl|intitle|allintitle|author|before|after):\S+", re.I)
_FILLER_RE = re.compile(
    r"(请帮我|帮我|麻烦|请问|一下|谢谢|我想知道|我想了解|我想找|我要找|能不能|可以帮我|帮我查|查一下|找一下|搜索一下|搜一下|"
    r"告诉我|介绍一下|说说|讲讲|聊聊|到底|究竟|请问一下|的相关|有关|关于|对于)",
    re.I,
)

# Chinese function words: a fragment made only of these (or glued onto a noun) is never an anchor.
_ZH_FUNCTION_CHARS = set("的了是在和与及或把被让给从到为以于而但就也都还又很太更最个位名条篇张份次种样里上下中前后左右第")
_ZH_STOPWORDS = {
    # question words
    "什么", "怎么", "如何", "为什么", "为何", "哪些", "哪个", "哪里", "多少", "谁", "是谁", "有没有", "是不是",
    "能否", "可以", "应该", "需要", "想要", "希望", "请问", "谢谢", "一下", "关于", "对于", "以及", "或者",
    "还是", "但是", "因为", "所以", "如果", "这个", "那个", "这些", "那些", "他们", "她们", "我们", "你们",
    "自己", "现在", "最近", "目前", "今天", "昨天", "明天", "今年", "去年", "时候", "地方", "东西", "事情",
    # generic content nouns
    "情况", "问题", "方面", "方式", "方法", "区别", "差异", "对比", "比较", "介绍", "相关信息", "信息", "资料",
    "照片", "图片", "头像", "视频", "新闻", "消息", "文章", "论文", "报告", "教程", "文档", "指南", "推荐",
    "岗位", "职位", "招聘", "求职", "公司", "企业", "有限", "股份", "责任", "集团", "方向", "内容", "部分",
    "意思", "结果", "原因", "影响", "作用", "优势", "缺点", "优点", "价格", "费用", "时间", "地点", "地址",
    "要求", "条件", "标准", "流程", "步骤", "过程", "状态", "水平", "能力", "性能", "速度", "效率",
}

# English question / filler words that must never become an anchor.
_EN_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how", "does", "did", "done",
    "the", "and", "for", "with", "from", "that", "this", "these", "those", "there", "their", "them",
    "then", "than", "into", "over", "under", "about", "after", "before", "between", "please", "help",
    "tell", "explain", "compare", "difference", "versus", "need", "want", "looking", "find", "search",
    "best", "good", "better", "latest", "recent", "new", "news", "guide", "tutorial", "example",
    "examples", "using", "used", "make", "build", "install", "setup", "configure", "fix", "error",
    "issue", "problem", "question", "answer", "info", "information", "details", "summary", "overview",
    "more", "most", "some", "many", "much", "very", "just", "only", "also", "still", "again",
}

# --------------------------------------------------------------------------- neutral facet vocabulary
# Words that only describe *which facet* of the target the user wants (docs / price / errors / ...).
# They can never be the search target, so they may stay in a query even when the user did not say them.
# NOTE: deliberately EXCLUDES place names and corporate generics — "上海" is not neutral, because
# swapping the city silently re-targets the search.
_NEUTRAL_FACETS: set[str] = {
    # Chinese facets
    "官方", "官网", "文档", "手册", "教程", "指南", "说明", "使用", "用法", "示例", "例子", "案例", "实战",
    "论文", "文献", "综述", "报告", "白皮书", "技术报告", "新闻", "报道", "资讯", "消息", "头条", "动态",
    "价格", "报价", "费用", "收费", "定价", "优惠", "折扣", "促销", "性价比", "薪资", "待遇", "工资", "年薪",
    "招聘", "求职", "岗位", "职位", "职位描述", "要求", "条件", "职责", "内推", "校招", "社招", "实习",
    "原理", "架构", "设计", "实现", "源码", "代码", "开源", "库", "框架", "插件", "扩展", "工具", "软件",
    "应用", "平台", "服务", "系统", "方案", "产品", "型号", "参数", "规格", "配置", "安装", "部署", "搭建",
    "报错", "错误", "异常", "问题", "故障", "排查", "解决", "修复", "调试", "兼容", "支持", "版本", "更新",
    "升级", "发布", "上线", "下载", "教程", "入门", "进阶", "学习", "课程", "培训", "视频", "照片", "图片",
    "头像", "简历", "履历", "简介", "介绍", "百科", "评价", "口碑", "评测", "实测", "对比", "比较", "区别",
    "差异", "推荐", "排名", "榜单", "列表", "大全", "汇总", "总结", "分析", "解读", "统计", "数据", "数据集",
    "融资", "估值", "股价", "市值", "财报", "年报", "季报", "招股书", "研报", "专利", "法规", "政策", "合规",
    "临床", "适应症", "副作用", "诊疗", "课程", "电话", "联系方式", "地址", "位置", "哪里", "哪个", "多少",
    "什么时候", "时间", "日期", "历史", "发展", "现状", "趋势", "前景", "优势", "缺点", "优点", "特点",
    "性能", "速度", "效率", "稳定性", "安全性", "漏洞", "补丁", "替代", "迁移", "路线图", "常见问题",
    # English facets
    "official", "docs", "documentation", "manual", "tutorial", "guide", "howto", "usage", "example",
    "examples", "sample", "samples", "template", "templates", "paper", "papers", "arxiv", "preprint",
    "survey", "report", "whitepaper", "news", "article", "articles", "blog", "post", "price", "pricing",
    "cost", "fee", "salary", "compensation", "jobs", "job", "hiring", "career", "careers", "vacancy",
    "requirements", "architecture", "design", "implementation", "source", "code", "opensource", "library",
    "framework", "plugin", "extension", "tool", "tools", "software", "app", "application", "platform",
    "service", "services", "system", "solution", "product", "spec", "specs", "specification", "config",
    "configuration", "setup", "install", "installation", "deploy", "deployment", "error", "errors",
    "exception", "issue", "issues", "bug", "bugs", "troubleshoot", "troubleshooting", "fix", "debug",
    "debugging", "compatibility", "support", "version", "versions", "release", "releases", "changelog",
    "update", "updates", "upgrade", "download", "downloads", "beginner", "advanced", "course", "courses",
    "learning", "video", "videos", "photo", "photos", "image", "images", "picture", "pictures", "avatar",
    "resume", "cv", "bio", "biography", "profile", "about", "review", "reviews", "benchmark", "benchmarks",
    "comparison", "compare", "versus", "vs", "difference", "differences", "recommend", "recommended",
    "ranking", "top", "best", "list", "summary", "analysis", "stats", "statistics", "dataset", "datasets",
    "funding", "valuation", "stock", "earnings", "annual", "quarterly", "patent", "patents", "regulation",
    "policy", "compliance", "clinical", "trial", "trials", "dosage", "side", "effects", "contact",
    "phone", "email", "location", "history", "trend", "trends", "roadmap", "pros", "cons", "performance",
    "speed", "latency", "throughput", "security", "vulnerability", "cve", "patch", "patches", "alternative",
    "alternatives", "replacement", "migration", "faq", "cheatsheet", "reference", "api", "sdk", "cli",
    # corporate registry & executive/document facets: these say WHICH attribute of the target is wanted,
    # never WHICH target - dropping them is what made "法人" or "副总经理" searches fail.
    "法人", "法定代表人", "法人代表", "法定代表", "代表", "股东", "高管", "董监高", "主要人员",
    "董事长", "总经理", "副总经理", "副总", "经理", "总监", "主管", "负责人", "成员", "总裁", "副总裁", "监事", "董事", "实控人", "实际控制人",
    "受益所有人", "创始人", "联合创始人", "合伙人", "执行董事", "党支部书记", "党委书记", "书记",
    "主任", "院长", "教授", "研究员", "博士", "工程师", "架构师", "科学家", "专家", "校友", "专访", "访谈", "演讲", "发言",
    "注册资本", "实缴资本", "注册资金", "经营范围", "统一社会信用代码", "信用代码", "成立日期",
    "工商信息", "工商登记", "工商", "企业信息", "公司简介", "股权结构", "股权穿透", "对外投资",
    "分公司", "子公司", "控股", "参股", "法律诉讼", "行政处罚", "经营异常", "被执行人", "失信",
    "参保人数", "年报", "企业年报", "上市", "股票代码", "证券代码", "融资", "估值", "官网",
    "营业执照", "注册地址", "经营地址", "企业类型", "所属行业", "人员规模", "核准日期",
    "公告", "公示", "批复", "通知", "中标", "招标", "备案", "原文", "全文", "说明书", "规范", "标准",
    "legal", "representative", "shareholder", "shareholders", "registered", "capital", "business",
    "scope", "incorporation", "established", "registry", "registration", "credit", "code",
    "subsidiary", "branch", "lawsuit", "litigation", "penalty", "annual", "report", "ipo", "ticker",
    "officer", "officers", "director", "directors", "executive", "executives", "owner", "beneficial",
    # platforms / sources: they change WHERE we look, never WHAT we look for
    "领英", "脉脉", "知乎", "微博", "小红书", "微信", "公众号", "头条", "抖音", "快手", "哔哩哔哩", "掘金",
    "博客园", "简书", "思否", "开源中国", "百度", "谷歌", "必应", "搜狗", "谷歌学术",
    "linkedin", "facebook", "twitter", "reddit", "hackernews", "youtube", "bilibili", "medium", "substack",
    "stackoverflow", "stackexchange", "zhihu", "weibo", "wechat", "douyin", "tiktok", "instagram",
    "pinterest", "quora", "discord", "slack", "telegram", "wikipedia", "baidu", "google", "bing",
    "duckduckgo", "brave", "npm", "pypi", "crates", "maven", "kaggle", "modelscope", "huggingface",
}

# Places: swapping one for another silently re-targets the search, so a place the user did not
# write is always foreign (unlike a descriptive adjective, which cannot change the subject).
_PLACE_TOKENS: set[str] = {
    "北京", "上海", "深圳", "广州", "杭州", "成都", "重庆", "武汉", "西安", "南京", "苏州", "天津", "长沙",
    "郑州", "青岛", "大连", "厦门", "福州", "合肥", "昆明", "南宁", "海口", "海南", "贵阳", "贵州", "江苏",
    "浙江", "广东", "河南", "四川", "湖南", "湖北", "福建", "山东", "陕西", "广西", "云南", "河北", "山西",
    "辽宁", "吉林", "黑龙江", "安徽", "江西", "甘肃", "青海", "新疆", "西藏", "宁夏", "内蒙古", "香港", "澳门",
    "台湾", "中国", "中华", "美国", "日本", "韩国", "新加坡", "英国", "法国", "德国", "俄罗斯", "印度",
    "加拿大", "澳大利亚", "新西兰", "巴西", "墨西哥", "阿联酋", "以色列", "荷兰", "瑞典", "瑞士", "意大利",
    "西班牙", "越南", "泰国", "马来西亚", "印尼", "菲律宾", "土耳其", "埃及", "南非", "欧洲", "亚洲", "北美",
    "beijing", "shanghai", "shenzhen", "guangzhou", "hangzhou", "chengdu", "chongqing", "wuhan", "xian",
    "nanjing", "suzhou", "tianjin", "changsha", "zhengzhou", "qingdao", "dalian", "xiamen", "fuzhou",
    "hefei", "kunming", "nanning", "haikou", "hainan", "guiyang", "guizhou", "jiangsu", "zhejiang",
    "guangdong", "henan", "sichuan", "hunan", "hubei", "fujian", "shandong", "shaanxi", "guangxi",
    "yunnan", "hebei", "shanxi", "liaoning", "jilin", "heilongjiang", "anhui", "jiangxi", "gansu",
    "qinghai", "xinjiang", "tibet", "ningxia", "mongolia", "hongkong", "macau", "taiwan", "china",
    "chinese", "usa", "america", "japan", "korea", "singapore", "uk", "britain", "france", "germany",
    "russia", "india", "canada", "australia", "brazil", "mexico", "israel", "netherlands", "sweden",
    "switzerland", "italy", "spain", "vietnam", "thailand", "malaysia", "indonesia", "philippines",
    "turkey", "egypt", "europe", "asia",
}

# Distinctive technical identifiers: PEP 703, RFC 9110, vLLM, SGLang, GPT-4, DeepSeek-R1, SU7, Llama 3.1 ...
_SPACED_TECH_ID_RE = re.compile(
    r"\b(?:PEP|RFC|ISO|IEEE|CVE|HIP|EIP|SIP|BIP|JEP|SRFI)[-\s]?\d{1,6}(?:-\d{1,6})?\b",
    re.I,
)
_LATIN_IDENT_RE = re.compile(
    r"\b(?:[A-Za-z][A-Za-z0-9]*(?:[-_.+][A-Za-z0-9]+)+"  # hyphen/dot compounds: GPT-4, DeepSeek-R1
    r"|[a-z]+[A-Z][A-Za-z0-9]*"  # camelCase: vLLM, SGLang, iPhone
    r"|[A-Z][A-Za-z0-9]*[0-9][A-Za-z0-9]*"  # SU7, GPT4, Llama3
    r"|[A-Za-z]{2,}[0-9]+(?:\.[0-9]+)+)\b"  # Python3.13
)
_LATIN_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_]*")
_QUOTED_RE = re.compile(r'["“《「]([^"”》」]{2,40})["”》」]')
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_COMPOUND_BRAND_SUFFIXES = (
    "数据", "科技", "办公", "软件", "集团", "智能", "生物", "医药", "网络", "传媒", "医疗", "资本",
)


def _norm(text: str) -> str:
    """Lower-cased, punctuation-free form used for substring anchor matching."""
    return _NON_ALNUM_CJK_RE.sub("", (text or "").lower())


def _cut(text: str) -> list[str]:
    """Precise CJK segmentation (lazy import keeps module import cheap)."""
    import jieba

    jieba.setLogLevel(60)
    return [t.strip() for t in jieba.cut(text) if t.strip()]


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
        return IntentSpec(
            question=self.question,
            anchors=self.anchors,
            soft_terms=self.soft_terms,
            quoted=self.quoted,
            source=self.source,
            tokens=self.tokens,
            companies=self.companies,
            facets=self.facets,
            verified_aliases=tuple(cleaned[:10]),
        )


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


# Facets that mean the question is about a company (enables brand rescue).
_CORP_FACETS = {
    "法人", "法定代表人", "法人代表", "法定代表", "股东", "高管", "董事长", "总经理", "监事", "董事",
    "实控人", "实际控制人", "受益所有人", "董监高", "主要人员", "注册资本", "实缴资本", "注册资金",
    "经营范围", "统一社会信用代码", "信用代码", "成立日期", "工商信息", "工商登记", "工商", "企业信息",
    "公司简介", "股权结构", "股权穿透", "对外投资", "分公司", "子公司", "控股", "参股", "法律诉讼",
    "行政处罚", "经营异常", "被执行人", "参保人数", "年报", "企业年报", "上市", "股票代码", "营业执照",
    "注册地址", "经营地址", "企业类型", "所属行业", "人员规模", "核准日期", "创始人", "合伙人",
}
# Characters that make a CJK run a sentence fragment rather than a trade name.
_ZH_NON_NAME_CHARS = set("他她它我你这那哪谁什怎吗呢的了是在和与及或把被让给从到为以于而但就也都还又很太更最")


_ZH_PARTICLE_EDGE_CHARS = set("的了着过吗呢吧啊哦嘛")


def _is_cjk_anchor(tok: str) -> bool:
    if len(tok) < 2 or tok in _ZH_STOPWORDS or tok in _GENERIC_LOW_IDF:
        return False
    if tok in _NEUTRAL_FACETS:
        return False  # "法人"/"法定代表" describe an attribute, never the target
    if all(ch in _ZH_FUNCTION_CHARS for ch in tok):
        return False
    # Reject 2-char grammatical particle fragments ("他的", "去了", "好的") without killing real brands ("华为", "阿里", "人和", "中兴")
    if len(tok) == 2 and (tok[0] in _ZH_PARTICLE_EDGE_CHARS or tok[-1] in _ZH_PARTICLE_EDGE_CHARS):
        return False
    # Reject 3+ char fragments that merely glue a function word onto a generic noun ("的照片", "的区别")
    if len(tok) >= 3 and (tok[0] in _ZH_FUNCTION_CHARS or tok[-1] in _ZH_FUNCTION_CHARS):
        core = tok.strip("".join(_ZH_FUNCTION_CHARS))
        if len(core) < 2 or core in _ZH_STOPWORDS or core in _GENERIC_LOW_IDF or core in _NEUTRAL_FACETS:
            return False
    return True


def _is_latin_anchor(tok: str) -> bool:
    low = tok.lower()
    return len(low) >= 2 and low not in _EN_STOPWORDS and low not in _GENERIC_LOW_IDF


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
        facets=tuple(dict.fromkeys(spec.facets + inherited.facets)),
    )


def _build_intent_one(text: str, *, source: str) -> IntentSpec:
    raw = (text or "").strip()
    if not raw:
        return IntentSpec(question="", source=source)

    anchors: list[str] = []
    soft: list[str] = []
    seen: set[str] = set()
    company_full: list[str] = []

    def _add(bucket: list[str], value: str) -> None:
        v = (value or "").strip(" '\"“”‘’《》「」()（）[]【】,，。?!？！:：;；")
        if len(v) < 2:
            return
        key = _norm(v)
        if not key or key in seen:
            return
        seen.add(key)
        bucket.append(v)

    # 1. Explicit quoted phrases are always mandatory anchors.
    quoted: list[str] = []
    for m in _QUOTED_RE.finditer(raw):
        q = m.group(1).strip()
        if len(_norm(q)) >= 2:
            quoted.append(q)
            _add(anchors, q)

    # 2. Chinese corporate brand names (字号) — the #1 hijack vector.
    companies = tuple(extract_zh_company_info(raw))
    for comp in companies:
        company_full.append(comp["full"])
        _add(anchors, comp["brand"])
        if comp.get("city"):
            _add(soft, comp["city"])

    # 2b. Facet words the user asked for (法人 / 注册资本 / 价格 ...). They must survive a
    #     rebuild, otherwise "这家公司的法人是谁" silently degrades into "这家公司".
    facets: list[str] = []
    low_raw = raw.lower()
    for facet in sorted(_NEUTRAL_FACETS, key=len, reverse=True):
        if len(facet) < 2:
            continue
        if facet in raw or facet in low_raw:
            if not any(facet in f for f in facets):
                facets.append(facet)

    # 3. Distinctive technical identifiers / product names (including spaced specs like PEP 703, RFC 9110).
    spaced_spans: list[tuple[int, int]] = []
    for m in _SPACED_TECH_ID_RE.finditer(raw):
        tok = re.sub(r"\s+", " ", m.group(0)).strip()
        if _is_latin_anchor(tok):
            _add(anchors, tok)
            spaced_spans.append(m.span())
    for m in _LATIN_IDENT_RE.finditer(raw):
        if any( m.start() >= s0 and m.end() <= s1 for s0, s1 in spaced_spans):
            continue
        tok = m.group(0)
        if _is_latin_anchor(tok):
            _add(anchors, tok)

    cleaned = _OPERATOR_RE.sub(" ", raw)
    cleaned = _FILLER_RE.sub(" ", cleaned)
    cleaned = _TYPE_CUE_STRIP_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    # 3b. Compound short Chinese brand names (e.g. "人和数据" in "人和数据江南", "优创办公" in "优创办公 法人")
    #     when NOT already part of a full 有限公司 legal name. Prevents jieba from shredding brand+suffix.
    _brand_bad_chars = set("他她它我你这那哪谁什怎吗呢吧啊的了着过")
    compound_spans: list[str] = []
    for sfx in _COMPOUND_BRAND_SUFFIXES:
        for m_cb in re.finditer(rf"([\u4e00-\u9fff]{{2}}){sfx}", raw):
            cand_brand = m_cb.group(0)
            stem = m_cb.group(1)
            if any(cand_brand in full for full in company_full):
                continue
            if any(ch in _brand_bad_chars for ch in stem):
                continue
            if stem in _PLACE_TOKENS or not _is_cjk_anchor(stem):
                continue
            _add(anchors, cand_brand)
            compound_spans.append(cand_brand)

    # 4. Topic nouns and person/brand names from the segmented question.
    spaced_words_low = {w.lower() for s0, s1 in spaced_spans for w in _LATIN_WORD_RE.findall(raw[s0:s1])}
    for tok in _cut(cleaned):
        if _CJK_RE.search(tok):
            if len(tok) < 2:
                continue
            if any(tok in full or full in tok for full in company_full):
                continue  # already captured via the company brand
            if any(tok in cb for cb in compound_spans):
                continue  # already captured via compound brand
            if _is_cjk_anchor(tok):
                _add(anchors, tok)
        else:
            for w in _LATIN_WORD_RE.findall(tok):
                if w.lower() in spaced_words_low:
                    continue
                if _is_latin_anchor(w) and (len(w) >= 3 or w.lower() not in _EN_STOPWORDS):
                    _add(anchors, w)

    # 5. Remaining tokens (incl. generic ones) act as soft context / overlap evidence only.
    for tok in tokenize_for_match(cleaned) or ():
        key = _norm(tok)
        if key and key not in seen:
            seen.add(key)
            soft.append(tok)

    # 5b. Brand rescue: jieba shreds unknown trade names ("优创办公" -> 优/创办/公), which leaves a
    #     company question with NO anchor at all. When the question is clearly about a company,
    #     treat each whitespace-separated CJK run as a name candidate.
    if not anchors and any(f in _CORP_FACETS for f in facets):
        for run in re.split(r"[\s,，。？！、;；:：/\\|]+", raw):
            if not re.fullmatch(r"[\u4e00-\u9fff]{2,12}", run):
                continue
            if run in _NEUTRAL_FACETS or run in _ZH_STOPWORDS or run in _GENERIC_LOW_IDF:
                continue
            # Pronouns / question words mean this run is a sentence fragment, not a trade name.
            if any(ch in _ZH_NON_NAME_CHARS for ch in run):
                continue
            _add(anchors, run)

    # Keep the most specific anchors first, but drop anchors fully contained in a longer one.
    ordered: list[str] = []
    for a in sorted(anchors, key=len, reverse=True):
        if not any(_norm(a) in _norm(b) for b in ordered):
            ordered.append(a)
    ordered = [a for a in anchors if a in ordered]  # restore first-appearance order

    return IntentSpec(
        question=raw,
        anchors=tuple(ordered[:6]),
        soft_terms=tuple(soft[:12]),
        quoted=tuple(quoted[:4]),
        source=source,
        tokens=tuple(dict.fromkeys(list(ordered[:6]) + soft[:12])),
        companies=companies,
        facets=tuple(facets[:6]),
    )


def _anchor_in_query(anchor: str, query_raw: str, qn: str) -> bool:
    an = _norm(anchor)
    if not an:
        return False
    if an in qn:
        return True
    # Allow verified legal-name expansion of a compound short brand: e.g. "人和数据" matches "人和致远数据"
    if len(anchor) == 4 and any(anchor.endswith(sfx) for sfx in _COMPOUND_BRAND_SUFFIXES):
        stem, sfx = anchor[:2], anchor[2:]
        if re.search(rf"{re.escape(stem)}[\u4e00-\u9fff]{{0,4}}{re.escape(sfx)}", query_raw):
            return True
    return False


def query_faithfulness(query: str, intent: IntentSpec) -> Faithfulness:
    """Judge whether ``query`` still searches for the user's intent."""
    qn = _norm(query)
    if not qn:
        return Faithfulness(ok=False, reason="empty")
    if not intent.enforceable:
        return Faithfulness(ok=True, coverage=1.0)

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
    """Terms in ``query`` that the user never wrote AND that would change the SUBJECT."""
    question_norm = _norm(intent.question)
    anchor_norm = _norm(" ".join(intent.anchors))
    alias_norm = _norm(" ".join(intent.verified_aliases))
    q_intent = _build_intent_one(query, source="query")

    foreign: list[str] = []
    seen: set[str] = set()

    def _consider(tok: str) -> None:
        t = (tok or "").strip()
        n = _norm(t)
        if not n or n in seen:
            return
        seen.add(n)
        if n in question_norm or n in anchor_norm or (alias_norm and n in alias_norm):
            return  # the user wrote it or it is an evidence-verified co-referent alias
        if t in _NEUTRAL_FACETS or t.lower() in _NEUTRAL_FACETS:
            return  # only says which facet / platform, never what the target is
        foreign.append(t)

    # 1. quoted phrases the user did not write
    for q in q_intent.quoted:
        _consider(q)

    # 2. Chinese corporate brands from full company names in the query
    for comp in extract_zh_company_info(query):
        _consider(comp["brand"])

    # 3. Chinese topic words the user did not mention
    for tok in list(q_intent.anchors) + list(q_intent.tokens):
        t = (tok or "").strip()
        if not t or not _CJK_RE.search(t):
            continue
        if t in _GENERIC_LOW_IDF or t in _ZH_STOPWORDS:
            continue
        _consider(t)

    # 4. places the user did not mention
    for t in q_intent.tokens:
        if t in _PLACE_TOKENS or t.lower() in _PLACE_TOKENS:
            _consider(t)

    return foreign


_SEG_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-.+#]*|[\u4e00-\u9fff]+|\S")


def _strip_terms(query: str, terms: list[str], intent: IntentSpec | None = None) -> str:
    """Remove foreign terms WITHOUT ever cutting a word in half or inserting spaces inside CJK words."""
    if not terms:
        return query
    foreign = {_norm(t) for t in terms if _norm(t)}
    question_norm = _norm(intent.question) if intent else ""
    anchor_norms = [_norm(a) for a in (intent.anchors if intent else ()) if _norm(a)]
    intent_brands = {_norm(c.get("brand", "")) for c in (intent.companies if intent else ()) if _norm(c.get("brand", ""))}
    intent_fulls = {_norm(c.get("full", "")) for c in (intent.companies if intent else ()) if _norm(c.get("full", ""))}
    alias_norms = {_norm(a) for a in (intent.verified_aliases if intent else ()) if _norm(a)}
    protected = set(intent_fulls) | set(alias_norms) | set(anchor_norms)

    # Protect a full legal company name in the query ONLY if it belongs to the user's target company/alias!
    allowed_query_companies: list[str] = []
    for c in extract_zh_company_info(query):
        fn = _norm(c["full"])
        bn = _norm(c["brand"])
        if fn in intent_fulls or bn in intent_brands or fn in alias_norms or any(bn and bn == a for a in anchor_norms):
            protected.add(fn)
            allowed_query_companies.append(c["full"])

    operators: list[str] = []
    body = query
    for m in _OPERATOR_RE.finditer(query):
        operators.append(m.group(0))
    body = _OPERATOR_RE.sub(" ", body)

    kept_chunks: list[str] = []
    for full in sorted(allowed_query_companies, key=len, reverse=True):
        if full in body:
            body = body.replace(full, " ")
            kept_chunks.append(full)

    # Protect literal anchors & verified aliases before jieba segmentation
    protected_literals = sorted(
        {a for a in ((intent.anchors if intent else ()) + (intent.verified_aliases if intent else ())) if len(a) >= 2 and _CJK_RE.search(a)},
        key=len,
        reverse=True,
    )

    for raw_chunk in body.split():
        cn = _norm(raw_chunk)
        if not cn:
            continue
        if cn in protected or raw_chunk in _NEUTRAL_FACETS or raw_chunk.lower() in _NEUTRAL_FACETS:
            kept_chunks.append(raw_chunk)
            continue
        # Process mixed/CJK chunk while re-joining contiguous CJK survivors WITHOUT spaces
        chunk_parts: list[str] = []
        for m in _SEG_RE.finditer(raw_chunk):
            seg = m.group(0)
            if not _CJK_RE.search(seg):
                sn = _norm(seg)
                if not sn:
                    chunk_parts.append(seg)
                elif sn in foreign or any(f in sn for f in foreign):
                    continue
                else:
                    chunk_parts.append(seg)
                continue

            # Replace protected literals with placeholders so jieba never cuts an anchor apart
            placeholders: dict[str, str] = {}
            work = seg
            for idx_p, lit in enumerate(protected_literals):
                if lit in work:
                    ph = f"\ue000{idx_p}\ue001"
                    placeholders[ph] = lit
                    work = work.replace(lit, f" {ph} ")

            cjk_survivors: list[str] = []
            for sub in work.split():
                if sub in placeholders:
                    cjk_survivors.append(placeholders[sub])
                    continue
                for tok in _cut(sub):
                    n = _norm(tok)
                    if not n:
                        continue
                    user_wrote_it = bool(question_norm and n in question_norm) or any(
                        a in n or (len(n) >= 2 and n in a) for a in anchor_norms
                    )
                    if user_wrote_it and n not in foreign:
                        cjk_survivors.append(tok)
                        continue
                    if any(p in n or (len(n) >= 2 and n in p) for p in intent_fulls | alias_norms if p) and n not in foreign:
                        cjk_survivors.append(tok)
                        continue
                    if n in foreign or any(f in n for f in foreign):
                        continue
                    if len(n) >= 2 and any(n in f for f in foreign):
                        continue
                    cjk_survivors.append(tok)
            if cjk_survivors:
                chunk_parts.append("".join(cjk_survivors))

        rebuilt_chunk = "".join(chunk_parts).strip(" '\"“”")
        if _norm(rebuilt_chunk):
            kept_chunks.append(rebuilt_chunk)

    out = " ".join(kept_chunks + operators)
    return re.sub(r"\s+", " ", out).strip(" ,，。?!？！、;；")


def sanitize_query(query: str, intent: IntentSpec) -> str:
    """Remove every term the user did not write, keeping only their intent + neutral facets."""
    q = " ".join((query or "").split())
    if not q or not intent.enforceable:
        return q
    foreign = _foreign_terms(q, intent)
    if not foreign:
        return q
    return _strip_terms(q, foreign, intent)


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
    sanitized = _strip_terms(q, foreign, intent) if foreign else q
    s_faith = query_faithfulness(sanitized, intent) if sanitized else Faithfulness(ok=False, reason="empty")
    if sanitized and s_faith.ok:
        words = sanitized.split(" ")
        if len(words) > max_words:
            sanitized = " ".join(words[:max_words])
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
    """Anchor-first query built ONLY from the user's own words: guarantees we search A.

    For a company question the full legal name plus the requested facet ("法人") is by far the
    best query, so it is reconstructed verbatim from the question.
    """
    parts: list[str] = []

    def _push(tok: str) -> None:
        t = (tok or "").strip()
        if not t:
            return
        n = _norm(t)
        if not n:
            return
        if any(n in _norm(p) or _norm(p) in n for p in parts):
            return
        parts.append(t)

    # 1. The full legal company name is the strongest possible query.
    for comp in intent.companies:
        _push(comp.get("full", ""))

    # 2. Remaining anchors (brand, person name, technical identifier).
    for a in intent.anchors:
        _push(a)

    # 3. The facet the user explicitly asked for ("法人", "注册资本", "价格" ...).
    for f in intent.facets:
        _push(f)

    # 4. Any remaining informative words from the question.
    for t in intent.soft_terms:
        if len(parts) >= max_words:
            break
        if t in _ZH_STOPWORDS or t.lower() in _EN_STOPWORDS:
            continue
        if t in _GENERIC_LOW_IDF or t.lower() in _GENERIC_LOW_IDF:
            continue
        if t in _NEUTRAL_FACETS or t.lower() in _NEUTRAL_FACETS:
            continue
        _push(t)

    q = " ".join(parts).strip()
    if not q:
        q = " ".join((intent.question or "").split()[:max_words])
    return q or (intent.question or "").strip()
