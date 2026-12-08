"""Keyword extraction for keyword-based engines (arXiv, GitHub, ...) given a natural-language query.

Uses jieba's TF-IDF analyser for Chinese and a simple tokenizer for Latin text, plus a stop-word list.
"""
from __future__ import annotations

import re
from functools import lru_cache

import jieba.analyse

_STOP_ZH = set(
    ["的", "了", "和", "是", "就", "都", "而", "及", "与", "着", "或", "一个", "没有", "我们", "你们", "他们", "它们", "这个", "那个", "这些", "那些", "什么", "怎么", "如何", "为什么", "哪些", "可以", "应该", "是否", "有", "没有", "进行", "通过", "使用", "利用", "实现", "方法", "方式", "方面", "问题", "情况", "东西", "时候", "现在", "最近", "目前", "推荐", "一下", "请问", "大佬", "请问", "谢谢", "想要", "希望", "需要", "能够", "关于", "对于", "之间", "还是", "并且", "而且", "但是", "因为", "所以", "如果", "这样", "那样", "以及", "等", "等等"]
)
_STOP_EN = set(
    ["the", "a", "an", "of", "in", "on", "at", "to", "for", "from", "by", "with", "and", "or", "not", "is", "are", "was", "were", "be", "been", "being", "this", "that", "these", "those", "it", "its", "as", "how", "what", "why", "when", "where", "which", "who", "whom", "can", "could", "should", "would", "may", "might", "best", "good", "great", "way", "ways", "method", "methods", "about", "into", "over", "after", "before", "between", "more", "most", "some", "any", "all", "each", "do", "does", "did", "doing", "have", "has", "had", "i", "me", "my", "we", "our", "you", "your", "please", "recommend", "vs", "versus", "like", "get", "make", "find", "learn", "tutorial", "explained", "need", "needs", "just", "but", "will", "won", "us", "our", "their", "there", "using", "use", "used", "based", "via", "new", "latest", "recent", "also", "only", "up", "out", "so", "if", "then", "than", "too", "very", "no", "nor", "own", "same", "s", "t", "don", "now", "paper", "论文", "文章", "一下", "哪些", "什么", "怎么", "如何", "推荐", "相关", "介绍", "关于", "资料", "大全"]
)
_TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_\-\+\.#]*|[\u4e00-\u9fff]+")
_operators = re.compile(r"\b(site|filetype|inurl|intitle|author):(\S+)")


@lru_cache(maxsize=2048)
def english_part(query: str) -> tuple[str, str]:
    """(phrase, terms) built from the Latin-script words of the query, with filler words removed.

    phrase keeps the original word order (good for exact-phrase search, e.g. titles like
    "attention is all you need"); terms are the remaining informative keywords."""
    q = _operators.sub(" ", query)
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9_\-\+\.#]*", q) if not re.search(r"[\u4e00-\u9fff]", w)]
    phrase = " ".join(words)  # keep the original word order: exact-phrase search for title-like queries
    terms = [w.lower() for w in words if w.lower() not in _STOP_EN and len(w) > 1]
    terms = list(dict.fromkeys(terms))
    return phrase, " ".join(terms[:6])


@lru_cache(maxsize=2048)
def extract_keywords(query: str, topk: int = 6) -> tuple[str, ...]:
    q = _operators.sub(" ", query)
    jieba.setLogLevel(60)
    # Preserve high-signal Latin technical identifiers alongside Chinese TF-IDF keywords so
    # mixed queries ("Python 3.13 大模型推理优化框架推荐 PEP 703") never lose version/model IDs.
    zh_tags = [t for t in jieba.analyse.extract_tags(q, topK=topk * 2, withWeight=False) if re.search(r"[\u4e00-\u9fff]", t)]
    zh_tags = [t for t in zh_tags if t not in _STOP_ZH and len(t) > 1]
    en_tokens = [t.lower() for t in _TOKEN.findall(q) if not re.search(r"[\u4e00-\u9fff]", t)]
    en_tokens = [t for t in en_tokens if t not in _STOP_EN and len(t) > 1]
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


# Chinese intent / type words -> English.  Lets keyword engines serve an English
# variant of mixed queries ("docker compose 安装" -> "docker compose install").
_ZH_EN = [
    ("是什么", "what is"), ("什么叫", "what is"), ("原理", "how it works"), ("怎么回事", "what happens"),
    ("怎么", "how to"), ("如何", "how to"), ("怎样", "how to"), ("怎么办", "how to fix"),
    ("安装", "install"), ("教程", "tutorial"), ("文档", "documentation"), ("配置", "configuration"),
    ("报错", "error"), ("使用方法", "usage"), ("使用", "usage"), ("示例", "example"), ("例子", "example"),
    ("对比", "comparison"), ("比较", "vs"), ("区别", "difference"), ("优化", "optimization"), ("性能", "performance"),
    ("推荐", "best"), ("最新", "latest"), ("下载", "download"), ("部署", "deploy"), ("源码", "source code"),
    ("论文", "paper"), ("综述", "survey"), ("实验", "experiment"), ("入门", "getting started"), ("指南", "guide"),
    ("最佳实践", "best practices"), ("详解", "explained"), ("图解", "illustrated"), ("总结", "summary"),
    ("注意事项", "precautions"), ("副作用", "side effects"), ("治疗", "treatment"), ("症状", "symptoms"),
    ("价格", "price"), ("评测", "review"), ("官网", "official website"), ("公司简介", "company profile"),
    ("融资", "funding"), ("估值", "valuation"), ("开源", "open source"), ("框架", "framework"), ("库", "library"),
    ("插件", "plugin"), ("工具", "tool"), ("支持", "support"), ("兼容", "compatible"), ("版本", "version"),
    ("最新消息", "latest news"), ("新闻", "news"), ("今天", "today"), ("上市", "launch"), ("发布", "release"),
    ("读取", "read"), ("写入", "write"), ("文件", "file"), ("处理", "process"), ("解析", "parse"), ("转换", "convert"),
]
_PLATFORM_WORDS = {"github", "huggingface", "hf", "hn", "news.ycombinator.com", "arxiv", "arxiv.org", "gitlab", "gitee", "npm", "pypi", "twitter", "weibo", "reddit", "youtube", "bilibili", "zhihu", "csdn", "blog", "blogs"}


@lru_cache(maxsize=4096)
def english_variant(query: str) -> str:
    """English-flavoured variant of a (mixed) query: intent words translated, platform words dropped."""
    q = _operators.sub(" ", query)
    for zh, en in _ZH_EN:
        q = q.replace(zh, f" {en} ")
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_\-\+\.#]*", q) if w.lower() not in _STOP_EN and w.lower() not in _PLATFORM_WORDS]
    return " ".join(dict.fromkeys(words))


@lru_cache(maxsize=4096)
def content_terms(query: str, max_terms: int = 3) -> str:
    """Up to max_terms informative English terms with platform words removed (for GitHub / HN search)."""
    q = _operators.sub(" ", query)
    words = [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z0-9_\-\+\.#]*", q) if w.lower() not in _STOP_EN and w.lower() not in _PLATFORM_WORDS]
    return " ".join(list(dict.fromkeys(words))[:max_terms])


_FILLER = re.compile(r"\b(how (do|to|can|does)|what is|what are|what's|whats|best way to|the best|way to|ways to|can i|could you|please|i want to|i need to|i'd like to|looking for|recommend|recommended|any good|is there)\b", re.IGNORECASE)
_ZH_FILLER = re.compile(
    r"(请帮我|帮我找一下|帮我找|请找到|请搜索|搜索一下|查一下|找一下|我想知道|我想找|"
    r"曾经在|之前在|后来又去了|后面离职去了|后面去了|后来去了|任职过|工作过|离职后|"
    r"请问一下|请问|麻烦|谢谢|能不能|可以帮我|的相关信息|的信息|的资料)"
)
_LEADING_LEARN = re.compile(r"^(learn|learning|study|studying)\b\s*(.*)", re.IGNORECASE)


@lru_cache(maxsize=4096)
def web_query(query: str, max_words: int = 8) -> str:
    """Keyword-engine friendly query: natural-language filler removed (Bing(cn) hijacks 'how to learn X'),
    long Chinese conversational prompts compressed into crisp terms, operators kept."""
    q = _FILLER.sub(" ", query)
    # Compress long conversational Chinese sentences (e.g. >24 chars with punctuation/clauses)
    cjk_cnt = len(re.findall(r"[\u4e00-\u9fff]", q))
    if cjk_cnt >= 16 and re.search(r"[，,。？！；、]", q):
        q = _ZH_FILLER.sub(" ", q)
        q = re.sub(r"[，,。？！；、]+", " ", q)
        # Drop overly verbose legal company suffixes in long conversational prompts so enterprise directories don't hijack
        if re.search(r"领英|linkedin|照片|头像|简历|履历|个人|找人", q, re.I):
            q = re.sub(r"(有限责任公司|股份有限公司|有限公司)", "", q)
        q = re.sub(r"\b(他的|她的|它的|这个|那个|这里|那里)\b", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    # Bing(cn) hijacks queries that START with 'learn/learning' to Microsoft Learn; move the verb to the end
    m = _LEADING_LEARN.match(q)
    if m and m.group(2).strip():
        q = f"{m.group(2).strip()} {m.group(1).lower()}"
    words = [w for w in q.split(" ") if w]
    if len(words) > max_words:
        q = " ".join(words[:max_words])
    return q or query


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
                        if len(pair) <= 4 and pair not in _STOP_ZH:
                            out.append(pair)
                    singles.clear()
                    if w not in _STOP_ZH:
                        out.append(w)
                elif re.match(r"[\u4e00-\u9fff]", w):
                    singles.append(w)
            if len(singles) >= 2:
                pair = "".join(singles)
                if len(pair) <= 4 and pair not in _STOP_ZH:
                    out.append(pair)
        else:
            t = part.lower()
            if len(t) > 1 and t not in _STOP_EN:
                out.append(t)
    return tuple(dict.fromkeys(out))
