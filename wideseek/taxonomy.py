"""Public category identifiers, discovery metadata and legacy request spellings.

Only an explicit category parameter is decoded with the alias table. Search text
and documents are classified independently of the published API vocabulary.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Category:
    id: str
    label: str
    group: str
    description: str
    aliases: tuple[str, ...] = ()


# Order is the public /categories display order.
CATALOG = (
    Category("general", "综合网页", "core",
             "全网通用网页结果"),
    Category("people", "人物 / 领英", "career",
             "LinkedIn 领英档案、脉脉、学者主页、创始人/高管履历与个人主页",
             ("person", "profile", "linkedin", "linkedin profile", "personal site", "resume", "cv", "领英", "人物", "人才", "简历", "个人主页",)),
    Category("jobs", "招聘 / 求职", "career",
             "LinkedIn Jobs、BOSS直聘、猎聘、拉勾、牛客、Indeed、Greenhouse 等职位与面经",
             ("job", "career", "careers", "recruitment", "hiring", "job posting", "招聘", "求职", "职位", "岗位", "校招", "社招", "实习",)),
    Category("company", "公司 / 机构", "career",
             "企业官网、领英公司页、企查查/天眼查、Crunchbase、IT桔子等商业信息",
             ("companies", "enterprise", "startup", "公司", "企业",)),
    Category("finance", "金融 / 财报", "career",
             "上市公司财报、SEC/巨潮公告、雪球、东方财富、投研分析与行情",
             ("financial", "financial report", "sec", "stock", "investing", "金融", "财报", "研报", "投研",)),
    Category("research paper", "学术论文", "tech",
             "arXiv、OpenAlex、Semantic Scholar、IEEE/ACM/Nature/知网等学术文献",
             ("paper", "papers", "research", "academic", "scholar", "论文", "学术", "学术论文",)),
    Category("github", "开源代码", "tech",
             "GitHub、GitLab、Gitee、HuggingFace 模型与 PyPI/npm/Crates 包",
             ("code", "repo", "repository", "open source", "代码", "开源", "代码仓库",)),
    Category("documentation", "技术文档", "tech",
             "官方开发文档、API 手册、ReadTheDocs、MDN、云厂商文档",
             ("doc", "docs", "文档", "技术文档",)),
    Category("dataset", "数据集", "tech",
             "HuggingFace Datasets、Kaggle、OpenDataLab、天池与开放科学数据",
             ("datasets", "数据集",)),
    Category("patent", "专利产权", "tech",
             "Google Patents、USPTO、EPO、国家知识产权局等专利文献",
             ("patents", "ip", "专利",)),
    Category("news", "新闻资讯", "public",
             "科技、财经、时政主流媒体与实时资讯",
             ("news article", "press", "新闻", "资讯",)),
    Category("government", "政务政策", "public",
             "政府官网 (.gov/.gov.cn)、政策公报、统计公报与国际组织文件",
             ("gov", "policy", "public sector", "政务", "政策", "政府",)),
    Category("legal", "法律法规", "public",
             "法律条文、司法判例、监管合规文本与裁判文书",
             ("law", "regulation", "court", "法律", "法规", "合规",)),
    Category("medical", "医疗健康", "public",
             "医学指南、临床试验 (ClinicalTrials)、丁香园、Mayo Clinic 与药监资料",
             ("health", "healthcare", "biomed", "clinical trial", "医疗", "医学", "健康",)),
    Category("education", "教育课程", "public",
             "高校主页 (.edu/.edu.cn)、公开课、Coursera/MOOC 与教学讲义",
             ("course", "courses", "university", "mooc", "教育", "课程", "公开课",)),
    Category("social", "社交媒体", "media",
             "X/Twitter、微博、小红书、Reddit、豆瓣、Hacker News 动态",
             ("tweet", "twitter", "x", "weibo", "reddit", "xiaohongshu", "社交", "社交媒体", "微博", "小红书",)),
    Category("qa", "问答社区", "media",
             "知乎问答、StackOverflow、V2EX、SegmentFault、Quora 技术与经验讨论",
             ("q&a", "forum", "discussion", "问答", "论坛",)),
    Category("blog", "博客专栏", "media",
             "技术博客、知乎专栏、掘金、少数派、公众号文章、Substack/Medium",
             ("blog post", "newsletter", "article", "博客", "专栏",)),
    Category("video", "视频媒体", "media",
             "Bilibili、YouTube、TED、抖音/TikTok 视频与演讲",
             ("videos", "视频",)),
    Category("audio", "播客音频", "media",
             "小宇宙、Apple Podcasts、Spotify、喜马拉雅播客与音频节目",
             ("podcast", "music", "音频", "播客",)),
    Category("image", "图片设计", "media",
             "Unsplash、Behance、Dribbble、站酷、花瓣等视觉与设计资源",
             ("images", "design", "图片", "设计",)),
    Category("product", "商品与产品", "life",
             "电商商品、App/SaaS 软件主页、Product Hunt、G2 与评测导购",
             ("products", "shopping", "ecommerce", "app", "商品", "产品", "电商",)),
    Category("encyclopedia", "百科词条", "life",
             "Wikipedia 维基百科、百度百科与专业领域 Wiki",
             ("wiki", "wikipedia", "百科",)),
    Category("pdf", "PDF 报告", "life",
             "行业白皮书、深度研报、电子书与官方 PDF 文档",
             ("whitepaper", "report", "白皮书",)),
    Category("event", "会议活动", "life",
             "学术会议、技术峰会、活动行、Eventbrite、Luma 与黑客松",
             ("events", "conference", "meetup", "活动", "会议",)),
    Category("travel", "出行生活", "life",
             "旅行攻略、酒店机票、大众点评、携程与 TripAdvisor",
             ("local", "hotel", "旅游", "出行",)),
)

CATEGORIES = [entry.id for entry in CATALOG]
CATEGORY_META = [
    {"id": entry.id, "label": entry.label, "group": entry.group, "description": entry.description}
    for entry in CATALOG
]
# /categories historically includes the identity mapping for each aliased ID.
CATEGORY_ALIASES = {key: entry.id for entry in CATALOG if entry.aliases for key in (entry.id, *entry.aliases)}


def normalize_category(cat: str | None) -> str | None:
    """Decode a client-supplied category. Preserve unknown IDs for forward compatibility."""
    value = (cat or "").strip().lower()
    return CATEGORY_ALIASES.get(value, value) or None
