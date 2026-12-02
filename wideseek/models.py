"""Core data models and comprehensive 26-category taxonomy shared across providers, retrieval and indexing."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any
from urllib.parse import urlsplit

from .utils import normalize_url

# Comprehensive taxonomy covering business/career, academic/dev, public/industry, and media/community verticals.
CATEGORIES: list[str] = [
    "general",
    "news",
    "research paper",
    "github",
    "documentation",
    "people",          # LinkedIn profiles, scholar/executive bios, personal sites, resumes
    "jobs",            # Recruitment, job postings, career portals, hiring boards
    "company",         # Company homepages, corporate profiles, startup databases
    "finance",         # Financial reports, SEC/CNINFO filings, stocks, market research
    "legal",           # Laws, regulations, court rulings, compliance
    "government",      # Government portals, public sector policies & statistics
    "patent",          # Patents & intellectual property
    "medical",         # Healthcare, clinical trials, medical guidelines, pharma
    "education",       # Courses, universities, MOOCs, lecture notes
    "social",          # Social networks & microblogs (X, Weibo, Reddit, Xiaohongshu, HN)
    "qa",              # Q&A communities & technical forums
    "blog",            # Blogs, newsletters, columns, WeChat articles
    "video",           # Video platforms & talks
    "image",           # Photography, design showcases, visual assets
    "audio",           # Podcasts, music, audio episodes
    "product",         # E-commerce products, SaaS/apps, software directories
    "dataset",         # Open datasets & benchmarks
    "encyclopedia",    # Wikis & encyclopedias
    "pdf",             # Standalone PDF reports, whitepapers, manuals
    "event",           # Conferences, meetups,CFPs, hackathons
    "travel",          # Local life, hotels, travel guides & reviews
]

CATEGORY_META: list[dict[str, Any]] = [
    {"id": "general", "label": "综合网页", "group": "core", "description": "全网通用网页结果"},
    {"id": "people", "label": "人物 / 领英", "group": "career", "description": "LinkedIn 领英档案、脉脉、学者主页、创始人/高管履历与个人主页"},
    {"id": "jobs", "label": "招聘 / 求职", "group": "career", "description": "LinkedIn Jobs、BOSS直聘、猎聘、拉勾、牛客、Indeed、Greenhouse 等职位与面经"},
    {"id": "company", "label": "公司 / 机构", "group": "career", "description": "企业官网、领英公司页、企查查/天眼查、Crunchbase、IT桔子等商业信息"},
    {"id": "finance", "label": "金融 / 财报", "group": "career", "description": "上市公司财报、SEC/巨潮公告、雪球、东方财富、投研分析与行情"},
    {"id": "research paper", "label": "学术论文", "group": "tech", "description": "arXiv、OpenAlex、Semantic Scholar、IEEE/ACM/Nature/知网等学术文献"},
    {"id": "github", "label": "开源代码", "group": "tech", "description": "GitHub、GitLab、Gitee、HuggingFace 模型与 PyPI/npm/Crates 包"},
    {"id": "documentation", "label": "技术文档", "group": "tech", "description": "官方开发文档、API 手册、ReadTheDocs、MDN、云厂商文档"},
    {"id": "dataset", "label": "数据集", "group": "tech", "description": "HuggingFace Datasets、Kaggle、OpenDataLab、天池与开放科学数据"},
    {"id": "patent", "label": "专利产权", "group": "tech", "description": "Google Patents、USPTO、EPO、国家知识产权局等专利文献"},
    {"id": "news", "label": "新闻资讯", "group": "public", "description": "科技、财经、时政主流媒体与实时资讯"},
    {"id": "government", "label": "政务政策", "group": "public", "description": "政府官网 (.gov/.gov.cn)、政策公报、统计公报与国际组织文件"},
    {"id": "legal", "label": "法律法规", "group": "public", "description": "法律条文、司法判例、监管合规文本与裁判文书"},
    {"id": "medical", "label": "医疗健康", "group": "public", "description": "医学指南、临床试验 (ClinicalTrials)、丁香园、Mayo Clinic 与药监资料"},
    {"id": "education", "label": "教育课程", "group": "public", "description": "高校主页 (.edu/.edu.cn)、公开课、Coursera/MOOC 与教学讲义"},
    {"id": "social", "label": "社交媒体", "group": "media", "description": "X/Twitter、微博、小红书、Reddit、豆瓣、Hacker News 动态"},
    {"id": "qa", "label": "问答社区", "group": "media", "description": "知乎问答、StackOverflow、V2EX、SegmentFault、Quora 技术与经验讨论"},
    {"id": "blog", "label": "博客专栏", "group": "media", "description": "技术博客、知乎专栏、掘金、少数派、公众号文章、Substack/Medium"},
    {"id": "video", "label": "视频媒体", "group": "media", "description": "Bilibili、YouTube、TED、抖音/TikTok 视频与演讲"},
    {"id": "audio", "label": "播客音频", "group": "media", "description": "小宇宙、Apple Podcasts、Spotify、喜马拉雅播客与音频节目"},
    {"id": "image", "label": "图片设计", "group": "media", "description": "Unsplash、Behance、Dribbble、站酷、花瓣等视觉与设计资源"},
    {"id": "product", "label": "商品与产品", "group": "life", "description": "电商商品、App/SaaS 软件主页、Product Hunt、G2 与评测导购"},
    {"id": "encyclopedia", "label": "百科词条", "group": "life", "description": "Wikipedia 维基百科、百度百科与专业领域 Wiki"},
    {"id": "pdf", "label": "PDF 报告", "group": "life", "description": "行业白皮书、深度研报、电子书与官方 PDF 文档"},
    {"id": "event", "label": "会议活动", "group": "life", "description": "学术会议、技术峰会、活动行、Eventbrite、Luma 与黑客松"},
    {"id": "travel", "label": "出行生活", "group": "life", "description": "旅行攻略、酒店机票、大众点评、携程与 TripAdvisor"},
]

# Flexible aliases (Exa-compatible camel/space names + Chinese terms + developer shorthand) -> canonical category
CATEGORY_ALIASES: dict[str, str] = {
    # papers
    "paper": "research paper",
    "papers": "research paper",
    "research paper": "research paper",
    "research": "research paper",
    "academic": "research paper",
    "scholar": "research paper",
    "论文": "research paper",
    "学术": "research paper",
    "学术论文": "research paper",
    # code / github
    "github": "github",
    "code": "github",
    "repo": "github",
    "repository": "github",
    "open source": "github",
    "代码": "github",
    "开源": "github",
    "代码仓库": "github",
    # docs
    "doc": "documentation",
    "docs": "documentation",
    "documentation": "documentation",
    "文档": "documentation",
    "技术文档": "documentation",
    # people / linkedin
    "people": "people",
    "person": "people",
    "profile": "people",
    "linkedin": "people",
    "linkedin profile": "people",
    "personal site": "people",
    "resume": "people",
    "cv": "people",
    "领英": "people",
    "人物": "people",
    "人才": "people",
    "简历": "people",
    "个人主页": "people",
    # jobs / recruitment
    "job": "jobs",
    "jobs": "jobs",
    "career": "jobs",
    "careers": "jobs",
    "recruitment": "jobs",
    "hiring": "jobs",
    "job posting": "jobs",
    "招聘": "jobs",
    "求职": "jobs",
    "职位": "jobs",
    "岗位": "jobs",
    "校招": "jobs",
    "社招": "jobs",
    "实习": "jobs",
    # company
    "company": "company",
    "companies": "company",
    "enterprise": "company",
    "startup": "company",
    "公司": "company",
    "企业": "company",
    # finance
    "finance": "finance",
    "financial": "finance",
    "financial report": "finance",
    "sec": "finance",
    "stock": "finance",
    "investing": "finance",
    "金融": "finance",
    "财报": "finance",
    "研报": "finance",
    "投研": "finance",
    # legal
    "legal": "legal",
    "law": "legal",
    "regulation": "legal",
    "court": "legal",
    "法律": "legal",
    "法规": "legal",
    "合规": "legal",
    # government
    "government": "government",
    "gov": "government",
    "policy": "government",
    "public sector": "government",
    "政务": "government",
    "政策": "government",
    "政府": "government",
    # patent
    "patent": "patent",
    "patents": "patent",
    "ip": "patent",
    "专利": "patent",
    # medical
    "medical": "medical",
    "health": "medical",
    "healthcare": "medical",
    "biomed": "medical",
    "clinical trial": "medical",
    "医疗": "medical",
    "医学": "medical",
    "健康": "medical",
    # education
    "education": "education",
    "course": "education",
    "courses": "education",
    "university": "education",
    "mooc": "education",
    "教育": "education",
    "课程": "education",
    "公开课": "education",
    # news
    "news": "news",
    "news article": "news",
    "press": "news",
    "新闻": "news",
    "资讯": "news",
    # social
    "social": "social",
    "tweet": "social",
    "twitter": "social",
    "x": "social",
    "weibo": "social",
    "reddit": "social",
    "xiaohongshu": "social",
    "社交": "social",
    "社交媒体": "social",
    "微博": "social",
    "小红书": "social",
    # qa
    "qa": "qa",
    "q&a": "qa",
    "forum": "qa",
    "discussion": "qa",
    "问答": "qa",
    "论坛": "qa",
    # blog
    "blog": "blog",
    "blog post": "blog",
    "newsletter": "blog",
    "article": "blog",
    "博客": "blog",
    "专栏": "blog",
    # media
    "video": "video",
    "videos": "video",
    "视频": "video",
    "image": "image",
    "images": "image",
    "design": "image",
    "图片": "image",
    "设计": "image",
    "audio": "audio",
    "podcast": "audio",
    "music": "audio",
    "音频": "audio",
    "播客": "audio",
    # product / dataset / wiki / pdf / event / travel
    "product": "product",
    "products": "product",
    "shopping": "product",
    "ecommerce": "product",
    "app": "product",
    "商品": "product",
    "产品": "product",
    "电商": "product",
    "dataset": "dataset",
    "datasets": "dataset",
    "数据集": "dataset",
    "encyclopedia": "encyclopedia",
    "wiki": "encyclopedia",
    "wikipedia": "encyclopedia",
    "百科": "encyclopedia",
    "pdf": "pdf",
    "whitepaper": "pdf",
    "report": "pdf",
    "白皮书": "pdf",
    "event": "event",
    "events": "event",
    "conference": "event",
    "meetup": "event",
    "活动": "event",
    "会议": "event",
    "travel": "travel",
    "local": "travel",
    "hotel": "travel",
    "旅游": "travel",
    "出行": "travel",
}


def normalize_category(cat: str | None) -> str | None:
    if not cat:
        return None
    v = cat.strip().lower()
    if not v:
        return None
    if v in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[v]
    return v if v in CATEGORIES else v


# URL prefix/pattern rules checked BEFORE generic domain rules (most specific URL paths win)
URL_PATTERN_RULES: list[tuple[re.Pattern, str]] = [
    # LinkedIn fine-grained disambiguation
    (re.compile(r"linkedin\.com/(in|pub)/", re.I), "people"),
    (re.compile(r"linkedin\.com/jobs", re.I), "jobs"),
    (re.compile(r"linkedin\.com/company/", re.I), "company"),
    (re.compile(r"linkedin\.com/(pulse|posts|feed)/", re.I), "social"),
    # Maimai / Scholar / ORCID / GitHub profiles
    (re.compile(r"maimai\.cn/(contact|profile)/", re.I), "people"),
    (re.compile(r"maimai\.cn/job", re.I), "jobs"),
    (re.compile(r"scholar\.google\.[^/]+/citations", re.I), "people"),
    (re.compile(r"huggingface\.co/datasets/", re.I), "dataset"),
    (re.compile(r"kaggle\.com/datasets/", re.I), "dataset"),
    (re.compile(r"zhihu\.com/question/", re.I), "qa"),
    (re.compile(r"github\.com/[^/]+/[^/]+/discussions", re.I), "qa"),
    (re.compile(r"github\.com/[^/]+/?$", re.I), "people"),
    (re.compile(r"patents\.google\.com/", re.I), "patent"),
    (re.compile(r"clinicaltrials\.gov/", re.I), "medical"),
]

# Domain rules -> canonical category
DOMAIN_RULES: list[tuple[str, str]] = [
    # Academic / Research Papers
    ("arxiv.org", "research paper"),
    ("aclanthology.org", "research paper"),
    ("openreview.net", "research paper"),
    ("ieeexplore.ieee.org", "research paper"),
    ("dl.acm.org", "research paper"),
    ("nature.com", "research paper"),
    ("science.org", "research paper"),
    ("cell.com", "research paper"),
    ("thelancet.com", "research paper"),
    ("sciencedirect.com", "research paper"),
    ("springer.com", "research paper"),
    ("wiley.com", "research paper"),
    ("semanticscholar.org", "research paper"),
    ("scholar.google.com", "research paper"),
    ("openalex.org", "research paper"),
    ("papers.ssrn.com", "research paper"),
    ("researchgate.net", "research paper"),
    ("pubmed.ncbi.nlm.nih.gov", "research paper"),
    ("biorxiv.org", "research paper"),
    ("medrxiv.org", "research paper"),
    ("cnki.net", "research paper"),
    ("wanfangdata.com.cn", "research paper"),
    ("cqvip.com", "research paper"),
    ("doi.org", "research paper"),
    # People / Professional Profiles
    ("orcid.org", "people"),
    ("about.me", "people"),
    ("read.cv", "people"),
    ("linktr.ee", "people"),
    ("maimai.cn", "people"),
    # Jobs / Recruitment / Career Portals
    ("zhipin.com", "jobs"),
    ("lagou.com", "jobs"),
    ("liepin.com", "jobs"),
    ("51job.com", "jobs"),
    ("zhaopin.com", "jobs"),
    ("shixiseng.com", "jobs"),
    ("yupao.com", "jobs"),
    ("kanzhun.com", "jobs"),
    ("indeed.com", "jobs"),
    ("glassdoor.com", "jobs"),
    ("wellfound.com", "jobs"),
    ("monster.com", "jobs"),
    ("ziprecruiter.com", "jobs"),
    ("levels.fyi", "jobs"),
    ("boards.greenhouse.io", "jobs"),
    ("job-boards.greenhouse.io", "jobs"),
    ("jobs.lever.co", "jobs"),
    ("jobs.ashbyhq.com", "jobs"),
    ("myworkdayjobs.com", "jobs"),
    ("smartrecruiters.com", "jobs"),
    ("workable.com", "jobs"),
    ("bamboohr.com", "jobs"),
    # Company / Startup Intelligence / Enterprise Directories
    ("linkedin.com", "company"),
    ("crunchbase.com", "company"),
    ("pitchbook.com", "company"),
    ("qcc.com", "company"),
    ("qichacha.com", "company"),
    ("tianyancha.com", "company"),
    ("tianyancha.cn", "company"),
    ("aiqicha.baidu.com", "company"),
    ("xin.baidu.com", "company"),
    ("qixin.com", "company"),
    ("qixin007.com", "company"),
    ("shuidi.cn", "company"),
    ("shuididp.cn", "company"),
    ("qinainai.com", "company"),
    ("riskbird.com", "company"),
    ("yellowurl.cn", "company"),
    ("huaxiataike.com", "company"),
    ("jobui.com", "company"),
    ("qianzhan.com", "company"),
    ("leshanvc.net", "company"),
    ("11467.com", "company"),
    ("huangye88.com", "company"),
    ("b2b.hc360.com", "company"),
    ("itjuzi.com", "company"),
    ("ycombinator.com/companies", "company"),
    ("cbinsights.com", "company"),
    # Finance / Filings / Market Data
    ("sec.gov", "finance"),
    ("cninfo.com.cn", "finance"),
    ("sse.com.cn", "finance"),
    ("szse.cn", "finance"),
    ("hkexnews.hk", "finance"),
    ("eastmoney.com", "finance"),
    ("xueqiu.com", "finance"),
    ("10jqka.com.cn", "finance"),
    ("wallstreetcn.com", "finance"),
    ("cls.cn", "finance"),
    ("finance.yahoo.com", "finance"),
    ("seekingalpha.com", "finance"),
    ("tradingview.com", "finance"),
    ("morningstar.com", "finance"),
    ("investing.com", "finance"),
    # Legal / Courts / Compliance
    ("wenshu.court.gov.cn", "legal"),
    ("pkulaw.com", "legal"),
    ("flk.npc.gov.cn", "legal"),
    ("law.cornell.edu", "legal"),
    ("justia.com", "legal"),
    ("courtlistener.com", "legal"),
    ("findlaw.com", "legal"),
    ("lexisnexis.com", "legal"),
    # Patents
    ("patents.google.com", "patent"),
    ("uspto.gov", "patent"),
    ("espacenet.com", "patent"),
    ("pss-system.cponline.cnipa.gov.cn", "patent"),
    ("patsnap.com", "patent"),
    ("soopat.com", "patent"),
    # Medical / Healthcare
    ("dxy.cn", "medical"),
    ("msdmanuals.cn", "medical"),
    ("msdmanuals.com", "medical"),
    ("mayoclinic.org", "medical"),
    ("webmd.com", "medical"),
    ("medlineplus.gov", "medical"),
    ("clinicaltrials.gov", "medical"),
    ("fda.gov", "medical"),
    ("nmpa.gov.cn", "medical"),
    ("who.int", "medical"),
    # Education / MOOCs
    ("coursera.org", "education"),
    ("edx.org", "education"),
    ("udemy.com", "education"),
    ("icourse163.org", "education"),
    ("xuetangx.com", "education"),
    ("ocw.mit.edu", "education"),
    ("khanacademy.org", "education"),
    # News
    ("36kr.com", "news"),
    ("huxiu.com", "news"),
    ("tmtpost.com", "news"),
    ("ithome.com", "news"),
    ("pingwest.com", "news"),
    ("jiqizhixin.com", "news"),
    ("qbitai.com", "news"),
    ("sina.com.cn", "news"),
    ("sohu.com", "news"),
    ("163.com", "news"),
    ("people.com.cn", "news"),
    ("xinhuanet.com", "news"),
    ("chinanews.com.cn", "news"),
    ("thepaper.cn", "news"),
    ("caixin.com", "news"),
    ("yicai.com", "news"),
    ("reuters.com", "news"),
    ("apnews.com", "news"),
    ("bloomberg.com", "news"),
    ("techcrunch.com", "news"),
    ("theverge.com", "news"),
    ("arstechnica.com", "news"),
    ("wired.com", "news"),
    ("bbc.com", "news"),
    ("ft.com", "news"),
    # Blogs & Columns
    ("zhuanlan.zhihu.com", "blog"),
    ("mp.weixin.qq.com", "blog"),
    ("csdn.net", "blog"),
    ("juejin.cn", "blog"),
    ("cnblogs.com", "blog"),
    ("jianshu.com", "blog"),
    ("oschina.net", "blog"),
    ("sspai.com", "blog"),
    ("medium.com", "blog"),
    ("substack.com", "blog"),
    ("dev.to", "blog"),
    ("hashnode.dev", "blog"),
    # Q&A / Forums
    ("nowcoder.com", "qa"),
    ("ask.csdn.net", "qa"),
    ("zhihu.com", "qa"),
    ("segmentfault.com", "qa"),
    ("stackoverflow.com", "qa"),
    ("stackexchange.com", "qa"),
    ("quora.com", "qa"),
    ("askubuntu.com", "qa"),
    ("superuser.com", "qa"),
    ("v2ex.com", "qa"),
    ("tieba.baidu.com", "qa"),
    ("discourse.org", "qa"),
    # Social
    ("douban.com", "social"),
    ("weibo.com", "social"),
    ("xiaohongshu.com", "social"),
    ("twitter.com", "social"),
    ("x.com", "social"),
    ("reddit.com", "social"),
    ("news.ycombinator.com", "social"),
    ("bsky.app", "social"),
    ("threads.net", "social"),
    # Open Source / Code / Packages
    ("github.com", "github"),
    ("gitee.com", "github"),
    ("gitlab.com", "github"),
    ("bitbucket.org", "github"),
    ("huggingface.co", "github"),
    ("modelscope.cn", "github"),
    ("pypi.org", "github"),
    ("npmjs.com", "github"),
    ("crates.io", "github"),
    ("pkg.go.dev", "github"),
    ("hub.docker.com", "github"),
    # Documentation
    ("developer.mozilla.org", "documentation"),
    ("docs.python.org", "documentation"),
    ("readthedocs.io", "documentation"),
    ("readthedocs.org", "documentation"),
    ("learn.microsoft.com", "documentation"),
    ("cloud.google.com", "documentation"),
    ("docs.aws.amazon.com", "documentation"),
    ("help.aliyun.com", "documentation"),
    ("cloud.tencent.com/document", "documentation"),
    ("gitbook.io", "documentation"),
    # Encyclopedia
    ("wikipedia.org", "encyclopedia"),
    ("baike.baidu.com", "encyclopedia"),
    ("baike.sogou.com", "encyclopedia"),
    ("wiki.mbalib.com", "encyclopedia"),
    ("fandom.com", "encyclopedia"),
    # Video
    ("youtube.com", "video"),
    ("youtu.be", "video"),
    ("bilibili.com", "video"),
    ("youku.com", "video"),
    ("vimeo.com", "video"),
    ("ted.com", "video"),
    ("douyin.com", "video"),
    ("tiktok.com", "video"),
    # Audio / Podcast
    ("xiaoyuzhoufm.com", "audio"),
    ("podcasts.apple.com", "audio"),
    ("open.spotify.com", "audio"),
    ("soundcloud.com", "audio"),
    ("ximalaya.com", "audio"),
    ("music.163.com", "audio"),
    # Image / Design
    ("unsplash.com", "image"),
    ("pexels.com", "image"),
    ("pixabay.com", "image"),
    ("behance.net", "image"),
    ("dribbble.com", "image"),
    ("huaban.com", "image"),
    ("zcool.com.cn", "image"),
    # Datasets
    ("kaggle.com", "dataset"),
    ("opendatalab.com", "dataset"),
    ("tianchi.aliyun.com", "dataset"),
    ("zenodo.org", "dataset"),
    ("data.gov", "dataset"),
    # Products / E-commerce / Software Directories
    ("taobao.com", "product"),
    ("tmall.com", "product"),
    ("jd.com", "product"),
    ("pinduoduo.com", "product"),
    ("smzdm.com", "product"),
    ("amazon.com", "product"),
    ("amazon.cn", "product"),
    ("dewu.com", "product"),
    ("producthunt.com", "product"),
    ("g2.com", "product"),
    ("capterra.com", "product"),
    ("apps.apple.com", "product"),
    ("play.google.com", "product"),
    ("store.steampowered.com", "product"),
    # Events / Conferences
    ("huodongxing.com", "event"),
    ("eventbrite.com", "event"),
    ("meetup.com", "event"),
    ("lu.ma", "event"),
    ("wikicfp.com", "event"),
    # Travel / Local Life
    ("dianping.com", "travel"),
    ("ctrip.com", "travel"),
    ("mafengwo.cn", "travel"),
    ("qunar.com", "travel"),
    ("tripadvisor.com", "travel"),
    ("booking.com", "travel"),
    ("airbnb.com", "travel"),
]
DOMAIN_RULES.sort(key=lambda t: -len(t[0]))


def guess_category(url: str, title: str = "", snippet: str = "", is_pdf: bool = False) -> str:
    norm = normalize_url(url)
    low = norm.lower()
    if is_pdf or low.endswith(".pdf") or ".pdf?" in low:
        return "pdf"
    for rx, cat in URL_PATTERN_RULES:
        if rx.search(norm):
            return cat
    for dom, cat in DOMAIN_RULES:
        if dom in low:
            return cat
    host = urlsplit(norm).netloc.lower()
    if host.endswith(".gov") or host.endswith(".gov.cn") or ".gov." in host:
        return "government"
    if host.endswith(".edu") or host.endswith(".edu.cn") or host.endswith(".ac.uk") or host.endswith(".ac.jp"):
        return "education"
    return "general"


@dataclass
class SearchHit:
    url: str
    title: str = ""
    snippet: str = ""
    source: str = ""  # provider id, e.g. "searxng:bing", "arxiv", "neural"
    score: float = 0.0
    rank: int = 0
    published_date: date | None = None
    category: str | None = None
    lang: str | None = None
    author: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    text: str | None = None
    highlights: list[str] | None = None
    media: dict[str, list[dict[str, Any]]] | None = None  # images / videos / audios / files
    links: dict[str, list[dict[str, Any]]] | None = None  # citations (external) / subpages (internal)
    outline: list[dict[str, Any]] | None = None           # heading hierarchy
    subpages: list[dict[str, Any]] | None = None          # crawled subpage contents when requested
    # filled by fusion
    sources: list[str] = field(default_factory=list)
    fused_score: float = 0.0
    rerank_score: float | None = None
    final_score: float = 0.0
    from_cache: bool = False
    indexed: bool = False

    @property
    def norm_url(self) -> str:
        return normalize_url(self.url)

    def merge(self, other: "SearchHit") -> None:
        """Merge duplicate hits (same normalised URL) coming from different providers."""
        if not self.title and other.title:
            self.title = other.title
        if len(other.snippet) > len(self.snippet):
            self.snippet = other.snippet
        if not self.published_date and other.published_date:
            self.published_date = other.published_date
        if not self.author and other.author:
            self.author = other.author
        if not self.lang and other.lang:
            self.lang = other.lang
        if (not self.category or self.category == "general") and other.category:
            self.category = other.category
        if not self.text and other.text:
            self.text = other.text
        if not self.media and other.media:
            self.media = other.media
        if not self.links and other.links:
            self.links = other.links
        if not self.outline and other.outline:
            self.outline = other.outline
        if self.score < other.score:
            self.score = other.score
        self.extra.update({k: v for k, v in other.extra.items() if k not in self.extra})


@dataclass
class ParsedQuery:
    original: str
    search_query: str
    neural_queries: list[str] = field(default_factory=list)
    category: str | None = None
    explicit_category: bool = False  # True when caller explicitly filtered by category
    lang: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    include_domains: list[str] = field(default_factory=list)
    exclude_domains: list[str] = field(default_factory=list)
    verticals: list[str] = field(default_factory=list)
    intent: str = "web"  # web | academic | code | news | qa | company | people | jobs | finance | legal | medical | images
    core_entities: list[str] = field(default_factory=list)
    is_site_query: bool = False
    want_repos: bool = False
    used_llm: bool = False
