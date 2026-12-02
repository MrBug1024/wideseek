"""Page category classification across all 26 categories using domain rules, URL paths, and bilingual lexical cues.

Zero local AI models: executes deterministically in <0.1 ms per page.
"""
from __future__ import annotations

import re
from urllib.parse import urlsplit

from ..models import guess_category

_PATH_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r"/(jobs?|careers?|positions?|openings?|join-us|hiring|campus|recruit)(/|$)", re.I), "jobs"),
    (re.compile(r"/(people|team|leadership|authors?|speakers?|faculty|staff|bio|profile|in)(/|$)", re.I), "people"),
    (re.compile(r"/(docs?|documentation|reference|manual|api-reference|guide|guides|tutorial)(/|$)", re.I), "documentation"),
    (re.compile(r"/(ir|investor-relations|investors|filings|earnings|annual-reports?)(/|$)", re.I), "finance"),
    (re.compile(r"/(legal|terms|privacy|compliance|policies|laws?|regulations?)(/|$)", re.I), "legal"),
    (re.compile(r"/(patents?)(/|$)", re.I), "patent"),
    (re.compile(r"/(health|medical|diseases?|conditions?|treatments?|clinical-trials?)(/|$)", re.I), "medical"),
    (re.compile(r"/(courses?|syllabus|lectures?|curriculum|classes)(/|$)", re.I), "education"),
    (re.compile(r"/(events?|conferences?|webinars?|summit|meetup)(/|$)", re.I), "event"),
    (re.compile(r"/(blog|posts?|articles?|insights|columns?)(/|$)", re.I), "blog"),
    (re.compile(r"/(news|press|announcements?|releases)(/|$)", re.I), "news"),
    (re.compile(r"/(questions?|qna|discussions?|ask|forum)(/|$)", re.I), "qa"),
    (re.compile(r"/(datasets?|data-catalog|benchmarks?)(/|$)", re.I), "dataset"),
    (re.compile(r"/(products?|shop|store|pricing|item)(/|$)", re.I), "product"),
    (re.compile(r"/(about|about-us|company)(/|$)", re.I), "company"),
    (re.compile(r"/(watch|videos?)(/|$)", re.I), "video"),
    (re.compile(r"/(podcasts?|episodes?|audio)(/|$)", re.I), "audio"),
    (re.compile(r"/(gallery|photos?|illustrations?|shots)(/|$)", re.I), "image"),
    (re.compile(r"/(hotels?|flights?|destinations?|travel)(/|$)", re.I), "travel"),
    (re.compile(r"/(wiki)(/|$)", re.I), "encyclopedia"),
]

_LEXICAL_SIGNALS: list[tuple[str, re.Pattern, float]] = [
    ("jobs", re.compile(r"\b(job description|responsibilities|qualifications|apply now|full-time|remote|salary|compensation|we are hiring|equal opportunity employer)\b|岗位职责|任职要求|职位描述|薪资待遇|投递简历|全职|实习生招聘|校招|社招|五险一金|年终奖", re.I), 1.4),
    ("people", re.compile(r"\b(linkedin|curriculum vitae|work experience|education background|co-founder &|chief executive|associate professor|phd in|google scholar)\b|个人简介|工作经历|教育背景|领英主页|研究方向|博士生导师|联合创始人|个人履历", re.I), 1.35),
    ("research paper", re.compile(r"\b(abstract|arxiv|preprint|doi|et al\.|neurips|icml|iclr|cvpr|acl|ieee|proceedings|ablation)\b|论文摘要|实验结果|消融实验|基线模型|参考文献", re.I), 1.4),
    ("finance", re.compile(r"\b(form 10-k|form 10-q|earnings call|ebitda|revenue grew|eps|market cap|balance sheet|cash flow|dividend|sec filing)\b|年度报告|营业收入|归母净利润|资产负债表|现金流量表|市盈率|证券代码|研报|招股说明书", re.I), 1.35),
    ("legal", re.compile(r"\b(plaintiff|defendant|supreme court|statute|pursuant to|hereby|jurisdiction|arbitration|civil code)\b|中华人民共和国|第一条|判决如下|原告|被告|本院认为|司法解释|行政处罚|合规要求", re.I), 1.35),
    ("government", re.compile(r"\b(ministry of|official gazette|public notice|executive order|federal register)\b|国务院|发改委|工信部|通知如下|各省、自治区|政务公开|统计公报|指导意见", re.I), 1.3),
    ("patent", re.compile(r"\b(patent no|inventors?|assignee|claims|prior art|patent application|us\d{7,}|wo\d{4}/\d+)\b|发明专利|权利要求书|专利权人|发明人|申请公布号|实用新型", re.I), 1.4),
    ("medical", re.compile(r"\b(clinical trial|randomized|placebo|dosage|adverse reactions|contraindications|diagnosis|pathology)\b|临床试验|适应症|不良反应|禁忌症|用法用量|诊疗指南|随机对照", re.I), 1.35),
    ("education", re.compile(r"\b(course syllabus|lecture notes|prerequisites|enrolled students|semester|certificate of completion)\b|课程大纲|授课教师|学分|先修课程|公开课|课后习题|精品课程", re.I), 1.25),
    ("github", re.compile(r"\b(github|git clone|pip install|npm install|cargo add|mit license|apache-2\.0|stars|forks|pull requests?)\b|开源仓库|源码安装|克隆仓库", re.I), 1.3),
    ("documentation", re.compile(r"\b(api reference|getting started|quickstart|parameters|return value|configuration|cli reference|sdk)\b|开发文档|接口说明|请求参数|返回值|配置说明|快速入门", re.I), 1.2),
    ("news", re.compile(r"\b(breaking news|reuters|associated press|correspondent|reported today|press release|officials said)\b|记者报道|本报讯|消息人士|快讯|今日宣布|新华社|财经讯", re.I), 1.2),
    ("qa", re.compile(r"\b(accepted answer|upvotes?|asked \d+|answered \d+|stack overflow)\b|最佳回答|已采纳|提问者|楼主|高赞回答", re.I), 1.3),
    ("company", re.compile(r"\b(contact sales|our leadership|founded in|headquartered in|series [a-d]|enterprise solutions)\b|公司简介|关于我们|联系商务|企业文化|融资历程|核心业务", re.I), 1.2),
    ("encyclopedia", re.compile(r"\b(from wikipedia|free encyclopedia|etymology|see also|external links)\b|百科词条|历史沿革|基本信息栏|中文名|外文名", re.I), 1.3),
    ("dataset", re.compile(r"\b(dataset card|train split|test split|parquet|csv download|benchmark dataset)\b|数据集下载|标注数据|训练集|测试集", re.I), 1.3),
    ("product", re.compile(r"\b(add to cart|buy now|in stock|free shipping|customer reviews)\b|加入购物车|立即购买|包邮|商品评价|规格参数", re.I), 1.3),
    ("video", re.compile(r"\b(watch full video|subscribers|views \d+|transcript)\b|在线观看|播放量|弹幕|关注UP主", re.I), 1.3),
    ("audio", re.compile(r"\b(listen on apple podcasts|spotify|episode \d+|show notes|podcast host)\b|收听播客|本期嘉宾|时间轴|小宇宙|音频节目", re.I), 1.3),
    ("image", re.compile(r"\b(high resolution photo|royalty-free images|download wallpaper|dribbble shot|behance project)\b|高清大图|设计作品集|免费商用图片|插画作品", re.I), 1.25),
    ("event", re.compile(r"\b(register now|call for papers|keynote speakers|venue & hotel|ticket price|conference schedule)\b|大会议程|立即报名|征稿启事|参会指南|举办地点", re.I), 1.25),
    ("travel", re.compile(r"\b(check-in|check-out|book a room|things to do in|itinerary|tripadvisor)\b|旅游攻略|酒店预订|景点门票|人均消费|必去景点", re.I), 1.25),
    ("social", re.compile(r"\b(retweets?|reposts?|followers|replying to)\b|转发微博|点赞|评论区|热搜|小红书笔记", re.I), 1.2),
    ("blog", re.compile(r"\b(posted by|min read|personal blog|lessons learned)\b|个人博客|技术随笔|阅读全文|原创文章", re.I), 1.0),
]


class CategoryClassifier:
    _inst: CategoryClassifier | None = None

    @classmethod
    def get(cls) -> CategoryClassifier:
        if cls._inst is None:
            cls._inst = CategoryClassifier()
        return cls._inst

    def classify_one(self, url: str, title: str = "", summary: str = "") -> str:
        rule = guess_category(url, title, summary)
        if rule != "general":
            return rule
        path = urlsplit(url).path if url else ""
        if path:
            for rx, cat in _PATH_RULES:
                if rx.search(path):
                    return cat
        blob = f"{title}\n{summary[:600]}"
        best_cat, best_score = "general", 0.0
        for cat, rx, weight in _LEXICAL_SIGNALS:
            matches = len(rx.findall(blob))
            if matches:
                sc = matches * weight
                if sc > best_score:
                    best_cat, best_score = cat, sc
        return best_cat if best_score >= 1.2 else "general"

    def classify_batch(self, items: list[tuple[str, str, str]]) -> list[str]:
        """items: (url, title, summary) -> category labels."""
        return [self.classify_one(u, t, s) for u, t, s in items]
