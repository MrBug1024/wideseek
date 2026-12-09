"""Precision quality engine: domain authority/originality scoring, canonical content
deduplication (collapsing syndicated reposts to the single most authoritative/original
source), and strict relevance noise gating for AI Agents."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date
from urllib.parse import parse_qs, urlsplit

from ..keywords import tokenize_for_match
from ..models import ParsedQuery, SearchHit
from ..utils import normalize_url, parse_date, url_domain

log = logging.getLogger("wideseek.quality")

# --------------------------------------------------------------------------- Domain Authority Tiers

# Tier 1: Primary official sources, academic archives, standards, code origins, filings
_PRIMARY_EXACT_OR_SUFFIX = {
    "arxiv.org",
    "openreview.net",
    "aclanthology.org",
    "nature.com",
    "science.org",
    "cell.com",
    "thelancet.com",
    "nejm.org",
    "ieeexplore.ieee.org",
    "ieee.org",
    "dl.acm.org",
    "acm.org",
    "pubmed.ncbi.nlm.nih.gov",
    "ncbi.nlm.nih.gov",
    "biorxiv.org",
    "medrxiv.org",
    "proceedings.neurips.cc",
    "proceedings.mlr.press",
    "github.com",
    "gitlab.com",
    "huggingface.co",
    "pypi.org",
    "npmjs.com",
    "crates.io",
    "pkg.go.dev",
    "peps.python.org",
    "docs.python.org",
    "python.org",
    "rfc-editor.org",
    "developer.mozilla.org",
    "learn.microsoft.com",
    "cloud.google.com",
    "docs.aws.amazon.com",
    "readthedocs.io",
    "readthedocs.org",
    "sec.gov",
    "cninfo.com.cn",
    "hkexnews.hk",
    "sse.com.cn",
    "szse.cn",
    "patents.google.com",
    "uspto.gov",
    "who.int",
    "un.org",
    "worldbank.org",
    "imf.org",
    "oecd.org",
    "fda.gov",
    "nmpa.gov.cn",
    "clinicaltrials.gov",
    "flk.npc.gov.cn",
    "court.gov.cn",
    "gov.cn",
    "wikipedia.org",
}

# Tier 2: Authoritative original journalism, technical publications & scholarly indexes
_AUTHORITATIVE_DOMAINS = {
    "reuters.com",
    "apnews.com",
    "bloomberg.com",
    "ft.com",
    "wsj.com",
    "nytimes.com",
    "economist.com",
    "bbc.com",
    "bbc.co.uk",
    "theguardian.com",
    "cnbc.com",
    "washingtonpost.com",
    "techcrunch.com",
    "theverge.com",
    "arstechnica.com",
    "wired.com",
    "technologyreview.com",
    "spectrum.ieee.org",
    "lwn.net",
    "infoq.com",
    "infoq.cn",
    "semanticscholar.org",
    "openalex.org",
    "springer.com",
    "sciencedirect.com",
    "wiley.com",
    "xinhuanet.com",
    "news.cn",
    "people.com.cn",
    "caixin.com",
    "thepaper.cn",
    "yicai.com",
    "jiemian.com",
    "cctv.com",
    "chinanews.com.cn",
    "chinadaily.com.cn",
    "jiqizhixin.com",
    "qbitai.com",
    "36kr.com",
    "huxiu.com",
    "tmtpost.com",
    "ithome.com",
    "sspai.com",
    "pingwest.com",
    "wallstreetcn.com",
    "cls.cn",
    "dxy.cn",
    "mayoclinic.org",
    "msdmanuals.com",
    "msdmanuals.cn",
}

# Tier 3: Original developer / research / social communities
_COMMUNITY_DOMAINS = {
    "stackoverflow.com",
    "stackexchange.com",
    "news.ycombinator.com",
    "reddit.com",
    "v2ex.com",
    "juejin.cn",
    "segmentfault.com",
    "zhihu.com",
    "zhuanlan.zhihu.com",
    "medium.com",
    "substack.com",
    "dev.to",
    "hashnode.dev",
    "cnblogs.com",
    "oschina.net",
    "mp.weixin.qq.com",
    "linkedin.com",
    "youtube.com",
    "bilibili.com",
    "x.com",
    "twitter.com",
    "kaggle.com",
    "gitee.com",
    "modelscope.cn",
}

# Tier 4: Heavy syndication / repost / content-farm / redirect aggregator portals
_AGGREGATOR_DOMAINS = {
    "baijiahao.baidu.com",
    "mbd.baidu.com",
    "sohu.com",
    "m.sohu.com",
    "163.com",
    "dy.163.com",
    "c.m.163.com",
    "sina.com.cn",
    "k.sina.com.cn",
    "cj.sina.com.cn",
    "news.qq.com",
    "new.qq.com",
    "view.inews.qq.com",
    "toutiao.com",
    "m.toutiao.com",
    "ifeng.com",
    "msn.com",
    "news.yahoo.com",
    "news.google.com",
    "csdn.net",
    "blog.csdn.net",
    "jianshu.com",
    "360doc.com",
    "doc88.com",
    "docin.com",
    "wenku.baidu.com",
    "kknews.cc",
    "xuehua.us",
    "read01.com",
    "daydaynews.cc",
    "inf.news",
    "min.news",
    "twgreatdaily.com",
    "eastmoney.com",
    "xueqiu.com",
    "51cto.com",
}

_REPOST_URL_RE = re.compile(
    r"(developer\.aliyun\.com/article/|cloud\.tencent\.com/developer/article/|"
    r"bbs\.huaweicloud\.com/blogs/|news\.google\.com/rss/articles/|baijiahao\.baidu\.com|"
    r"link\.zhihu\.com|baidu\.com/link\?)",
    re.I,
)

_REPOST_TEXT_RE = re.compile(
    r"((?:本文)?(?:转载自|转自|原文链接|原文地址|原载于|摘自)|来源[:：]\s*[\u4e00-\u9fffA-Za-z0-9]{2,20}|"
    r"\b(?:reposted from|originally published (?:at|on|in)|syndicated from|cross-?posted from)\b)",
    re.I,
)

_DOCS_SUBDOMAIN_RE = re.compile(r"^(docs|doc|developer|developers|api|spec|specs|wiki|help|learn|support|research|blog|engineering)\.", re.I)

_SITE_SUFFIX_RE = re.compile(
    r"\s*[-_|–—·•]\s*(?:知乎|知乎专栏|百度百科|百家号|搜狐|搜狐网|搜狐新闻|搜狐科技|搜狐财经|"
    r"网易|网易新闻|网易号|新浪|新浪新闻|新浪科技|新浪财经|腾讯网|腾讯新闻|今日头条|头条|"
    r"凤凰网|凤凰新闻|澎湃新闻|澎湃|财新网|36氪|虎嗅|IT之家|机器之心|量子位|极客公园|"
    r"CSDN博客|CSDN|掘金|稀土掘金|博客园|简书|思否|开源中国|阿里云开发者社区|腾讯云开发者社区|"
    r"华为云社区|51CTO博客|维基百科|Wikipedia|GitHub|Stack Overflow|Medium|Substack|"
    r"Reuters|Bloomberg|TechCrunch|The Verge|Ars Technica|Hacker News|YouTube|哔哩哔哩|bilibili)\s*$",
    re.I,
)
_BRACKET_PREFIX_RE = re.compile(r"^(?:【[^】]{1,16}】|\[[^\]]{1,16}\]|「[^」]{1,16}」)\s*")
_NON_ALNUM_CJK_RE = re.compile(r"[^a-z0-9\u4e00-\u9fff]+")

_ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf|html)/|ar5iv\.labs\.arxiv\.org/html/)(\d{4}\.\d{4,5})(?:v\d+)?", re.I)
_DOI_RE = re.compile(r"(10\.\d{4,9}/[^\s&?#\"'<>]+)", re.I)
_GH_REPO_RE = re.compile(r"^https?://(?:www\.)?github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", re.I)
_BILI_BV_RE = re.compile(r"bilibili\.com/video/(BV[0-9A-Za-z]+)", re.I)


@dataclass(frozen=True)
class AuthorityProfile:
    score: float
    tier: str       # primary | authoritative | community | standard | aggregator | low
    label: str      # UI badge label
    is_repost: bool = False
    is_official_entity: bool = False
    is_redirect_wrapper: bool = False


def _dom_matches(dom: str, dom_set: set[str]) -> bool:
    return any(dom == d or dom.endswith("." + d) for d in dom_set)


def _domain_matches_query_entity(dom: str, url: str, pq: ParsedQuery | None) -> bool:
    """Detect whether ``dom`` / ``url`` is the official website or canonical standard origin of the query."""
    if not dom or not pq:
        return False
    q_blob = f"{pq.original or ''} {pq.search_query or ''}"
    # Official specification registries (PEP -> peps.python.org, RFC -> rfc-editor.org / datatracker.ietf.org)
    if dom == "peps.python.org" and re.search(r"\bpep[-\s]?\d+\b", q_blob, re.I):
        return True
    if dom in ("rfc-editor.org", "datatracker.ietf.org") and re.search(r"\brfc[-\s]?\d+\b", q_blob, re.I):
        return True
    # Ignore aggregator / huge multi-tenant platforms
    if _dom_matches(dom, _AGGREGATOR_DOMAINS) or _dom_matches(dom, _COMMUNITY_DOMAINS):
        return False
    parts = dom.split(".")
    sld = parts[-2] if len(parts) >= 2 else parts[0]
    if len(sld) < 3 or sld in ("com", "org", "net", "gov", "edu", "news", "blog", "info", "tech"):
        return False
    candidates: list[str] = []
    for e in pq.core_entities or []:
        candidates.extend(re.findall(r"[a-z0-9]{3,}", e.lower()))
    candidates.extend(re.findall(r"[a-z0-9]{3,}", (pq.search_query or "").lower()))
    for tok in candidates:
        clean_tok = tok.replace("-", "")
        if len(clean_tok) >= 3 and (clean_tok == sld or (len(sld) >= 4 and clean_tok in sld and len(clean_tok) / len(sld) >= 0.65)):
            return True
    return False


def authority_profile(h: SearchHit, pq: ParsedQuery | None = None) -> AuthorityProfile:
    """Estimate source authority & originality tier for canonical selection and ranking."""
    from .fusion import is_corp_directory_domain, wants_corp_registry

    url = h.url or ""
    dom = url_domain(url)
    snippet_head = f"{h.title or ''} {(h.snippet or '')[:350]} {(h.text or '')[:350]}"
    is_repost = bool(_REPOST_TEXT_RE.search(snippet_head)) or bool(_REPOST_URL_RE.search(url))
    is_redirect = "news.google.com/rss/articles/" in url.lower() or "baidu.com/link?" in url.lower()

    if pq is not None and not wants_corp_registry(pq) and is_corp_directory_domain(url):
        return AuthorityProfile(0.16, "low", "目录页", is_repost=True, is_redirect_wrapper=is_redirect)

    is_official_ent = _domain_matches_query_entity(dom, url, pq)
    if is_official_ent and not is_repost:
        return AuthorityProfile(0.98, "primary", "官方来源", is_repost=False, is_official_entity=True)

    # GitHub issues/discussions/PRs are community Q&A threads, not Tier-1 official docs/repos
    if dom == "github.com" and re.search(r"/(?:issues|discussions|pull)/\d+", url, re.I):
        return AuthorityProfile(0.64, "community", "技术/社区", is_repost=is_repost)

    if _REPOST_URL_RE.search(url):
        sc = 0.24 if is_redirect else 0.28
        return AuthorityProfile(sc, "aggregator", "聚合/转载", is_repost=True, is_redirect_wrapper=is_redirect)

    # Academic / gov / edu / primary technical origins
    if (
        dom.endswith((".gov", ".gov.cn", ".edu", ".edu.cn", ".ac.uk", ".ac.jp", ".mil"))
        or ".gov." in dom
        or _dom_matches(dom, _PRIMARY_EXACT_OR_SUFFIX)
        or (_DOCS_SUBDOMAIN_RE.match(dom) and not _dom_matches(dom, _AGGREGATOR_DOMAINS))
    ):
        sc = 0.92 if not is_repost else 0.72
        return AuthorityProfile(sc, "primary", "官方/原发", is_repost=is_repost, is_official_entity=is_official_ent)

    if _dom_matches(dom, _AUTHORITATIVE_DOMAINS):
        sc = 0.80 if not is_repost else 0.60
        return AuthorityProfile(sc, "authoritative", "权威媒体", is_repost=is_repost)

    if _dom_matches(dom, _AGGREGATOR_DOMAINS) or _REPOST_URL_RE.search(url):
        sc = 0.24 if is_redirect else (0.28 if is_repost else 0.34)
        return AuthorityProfile(sc, "aggregator", "聚合/转载", is_repost=True, is_redirect_wrapper=is_redirect)

    if _dom_matches(dom, _COMMUNITY_DOMAINS):
        sc = 0.62 if not is_repost else 0.44
        return AuthorityProfile(sc, "community", "技术/社区", is_repost=is_repost)

    sc = 0.54 if not is_repost else 0.38
    return AuthorityProfile(sc, "standard", "原网页", is_repost=is_repost)


# --------------------------------------------------------------------------- Canonical Content Deduplication

def _canonical_entity_key(h: SearchHit) -> str | None:
    """Stable identifier for identical canonical objects across mirrors/indexes."""
    url = h.url or ""
    ex = h.extra or {}

    arxiv_id = ex.get("arxiv_id")
    if not arxiv_id:
        m = _ARXIV_ID_RE.search(url)
        if m:
            arxiv_id = m.group(1)
    if arxiv_id:
        clean_id = re.sub(r"v\d+$", "", str(arxiv_id).strip().lower())
        if clean_id:
            return f"arxiv:{clean_id}"

    doi = ex.get("doi")
    if not doi and "doi.org/" in url.lower():
        m = _DOI_RE.search(url)
        if m:
            doi = m.group(1)
    if doi:
        m = _DOI_RE.search(str(doi))
        if m:
            return f"doi:{m.group(1).lower().rstrip('.')}"

    m = _GH_REPO_RE.match(url.split("?", 1)[0])
    if m:
        return f"github:{m.group(1).lower()}"

    if "youtube.com/watch" in url.lower() or "youtu.be/" in url.lower():
        parts = urlsplit(url)
        if "youtube.com" in parts.netloc:
            v_vals = parse_qs(parts.query).get("v")
            vid = v_vals[0] if v_vals else ""
        else:
            vid = parts.path.strip("/")
        if vid and len(vid) >= 8:
            return f"yt:{vid}"

    m = _BILI_BV_RE.search(url)
    if m:
        return f"bili:{m.group(1)}"

    return None


def normalize_title_for_dedup(title: str) -> str:
    """Strip site suffixes, repost tags, and punctuation to compare underlying article titles."""
    t = (title or "").strip()
    if not t:
        return ""
    for _ in range(2):
        t = _BRACKET_PREFIX_RE.sub("", t).strip()
        t = _SITE_SUFFIX_RE.sub("", t).strip()
    t = _NON_ALNUM_CJK_RE.sub("", t.lower())
    return t


def _char_ngrams(norm_text: str, n: int = 3, stride: int = 1, max_items: int = 400) -> set[str]:
    if not norm_text:
        return set()
    if len(norm_text) <= n:
        return {norm_text}
    out: set[str] = set()
    for i in range(0, len(norm_text) - n + 1, stride):
        out.add(norm_text[i : i + n])
        if len(out) >= max_items:
            break
    return out


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


def _overlap_coeff(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / min(len(a), len(b))


def _body_fingerprint(h: SearchHit) -> tuple[str, set[str]]:
    raw = (h.text or "")[:900] if h.text and len(h.text) >= 120 else (h.snippet or "")[:600]
    norm = _NON_ALNUM_CJK_RE.sub("", raw.lower())
    return norm, _char_ngrams(norm, n=5, stride=2, max_items=350)


def _is_content_duplicate(
    a_key: str | None,
    a_title: str,
    a_tgrams: set[str],
    a_bnorm: str,
    a_bgrams: set[str],
    b_key: str | None,
    b_title: str,
    b_tgrams: set[str],
    b_bnorm: str,
    b_bgrams: set[str],
) -> bool:
    # 1. Exact canonical identifier (arXiv ID, DOI, GitHub repo, Video ID)
    if a_key and b_key and a_key == b_key:
        return True

    # 2. Normalized title identity / near-duplicate headline (syndicated news & reposts)
    if a_title and b_title:
        if a_title == b_title and len(a_title) >= 6:
            return True
        shorter, longer = (a_title, b_title) if len(a_title) <= len(b_title) else (b_title, a_title)
        if len(shorter) >= 11 and shorter in longer and (len(shorter) / len(longer)) >= 0.62:
            return True
        if len(shorter) >= 8 and _jaccard(a_tgrams, b_tgrams) >= 0.66:
            return True

    # 3. Body / snippet shingle overlap (catches rewritten clickbait headlines wrapping the same article!)
    if len(a_bnorm) >= 48 and len(b_bnorm) >= 48:
        jac = _jaccard(a_bgrams, b_bgrams)
        if jac >= 0.42:
            return True
        if len(a_bnorm) >= 75 and len(b_bnorm) >= 75 and _overlap_coeff(a_bgrams, b_bgrams) >= 0.64:
            return True

    return False


def _hit_pub_date(h: SearchHit) -> date | None:
    if isinstance(h.published_date, date):
        return h.published_date
    if isinstance(h.published_date, str):
        return parse_date(h.published_date[:10])
    return None


def _origin_rank_key(
    h: SearchHit,
    prof: AuthorityProfile,
    earliest_date: date | None,
) -> tuple[float, float]:
    """Higher score wins canonical representation within a duplicate cluster."""
    sc = 0.46 * prof.score
    if prof.is_official_entity:
        sc += 0.16
    if not prof.is_repost:
        sc += 0.12
    if prof.is_redirect_wrapper:
        sc -= 0.22

    # Prefer original / earliest publication date (reposts come after the original!)
    pd = _hit_pub_date(h)
    if pd is not None and earliest_date is not None:
        delta_days = max(0, (pd - earliest_date).days)
        if delta_days == 0:
            sc += 0.12
        elif delta_days <= 2:
            sc += 0.06
        elif delta_days <= 7:
            sc += 0.02

    # Prefer direct arXiv/publisher landing over aggregator pages
    dom = url_domain(h.url)
    if dom == "arxiv.org" and "/abs/" in (h.url or ""):
        sc += 0.06

    # Richness & relevance tie-breaker
    rel = h.final_score if h.final_score > 0 else (h.rerank_score if h.rerank_score is not None else min(1.0, h.fused_score))
    sc += 0.14 * min(1.0, max(0.0, float(rel)))
    if h.text and len(h.text) >= 200:
        sc += 0.04
    if (h.extra or {}).get("pdf_url") or (h.extra or {}).get("citations") or (h.extra or {}).get("stars"):
        sc += 0.03
    return (round(sc, 6), float(rel))


def deduplicate_canonical(
    hits: list[SearchHit],
    pq: ParsedQuery | None = None,
) -> tuple[list[SearchHit], int]:
    """Cluster exact/near-duplicate content across URLs & domains, retaining ONLY the single
    most authoritative/original canonical source per cluster.

    Returns ``(canonical_hits, collapsed_duplicate_count)``.
    """
    if not hits:
        return [], 0

    profiles = [authority_profile(h, pq) for h in hits]
    sigs = []
    for h in hits:
        ckey = _canonical_entity_key(h)
        ntitle = normalize_title_for_dedup(h.title)
        tgrams = _char_ngrams(ntitle, n=3, stride=1, max_items=150)
        bnorm, bgrams = _body_fingerprint(h)
        sigs.append((ckey, ntitle, tgrams, bnorm, bgrams))

    clusters: list[list[int]] = []
    for idx in range(len(hits)):
        a_sig = sigs[idx]
        placed = False
        for cl in clusters:
            # Compare against cluster anchor and up to 2 recent members
            for member_idx in cl[:3]:
                if _is_content_duplicate(*a_sig, *sigs[member_idx]):
                    cl.append(idx)
                    placed = True
                    break
            if placed:
                break
        if not placed:
            clusters.append([idx])

    out: list[SearchHit] = []
    collapsed = 0
    for cl in clusters:
        if len(cl) == 1:
            idx = cl[0]
            h = hits[idx]
            prof = profiles[idx]
            h.extra["authority_tier"] = prof.tier
            h.extra["authority_label"] = prof.label
            h.extra["authority_score"] = round(prof.score, 3)
            out.append(h)
            continue

        collapsed += len(cl) - 1
        dates = [d for i in cl if (d := _hit_pub_date(hits[i])) is not None]
        earliest = min(dates) if dates else None

        best_idx = max(cl, key=lambda i: _origin_rank_key(hits[i], profiles[i], earliest))
        winner = hits[best_idx]
        w_prof = profiles[best_idx]
        w_dom = url_domain(winner.url)

        also_seen: list[str] = []
        seen_doms = {w_dom}
        best_score = winner.final_score
        best_fused = winner.fused_score
        best_rerank = winner.rerank_score

        for i in cl:
            if i == best_idx:
                continue
            other = hits[i]
            odom = url_domain(other.url)
            if odom and odom not in seen_doms:
                seen_doms.add(odom)
                also_seen.append(odom)
            # Merge useful metadata & cross-provider consensus without overwriting winner's canonical URL
            winner.merge(other)
            for s_name in other.sources or [other.source]:
                if s_name and s_name not in winner.sources:
                    winner.sources.append(s_name)
            if other.final_score > best_score:
                best_score = other.final_score
            if other.fused_score > best_fused:
                best_fused = other.fused_score
            if other.rerank_score is not None and (best_rerank is None or other.rerank_score > best_rerank):
                best_rerank = other.rerank_score

        # Preserve earliest publication date if known
        if earliest and (_hit_pub_date(winner) is None or (_hit_pub_date(winner) or earliest) > earliest):
            winner.published_date = earliest

        # Slight multi-outlet corroboration bonus (capped) while keeping winner's authority intact
        corrob_bonus = min(0.04, 0.012 * (len(cl) - 1))
        winner.fused_score = best_fused + corrob_bonus
        if best_score > 0:
            winner.final_score = min(1.0, best_score + corrob_bonus)
        if best_rerank is not None:
            winner.rerank_score = best_rerank

        winner.extra["authority_tier"] = w_prof.tier
        winner.extra["authority_label"] = w_prof.label
        winner.extra["authority_score"] = round(w_prof.score, 3)
        winner.extra["duplicate_count"] = int(winner.extra.get("duplicate_count") or 0) + (len(cl) - 1)
        prev_seen = list(winner.extra.get("also_seen_on") or [])
        for seen_url in also_seen:
            if seen_url not in prev_seen:
                prev_seen.append(seen_url)
        if prev_seen:
            winner.extra["also_seen_on"] = prev_seen[:4]

        out.append(winner)

    # Preserve best ranking order after collapsing duplicates
    if any(h.final_score > 0 for h in out):
        out.sort(key=lambda h: (-h.final_score, -h.fused_score))
    else:
        out.sort(key=lambda h: -h.fused_score)

    for i, h in enumerate(out):
        h.rank = i
    return out, collapsed


# --------------------------------------------------------------------------- Strict Precision Relevance Gate

_TYPE_CUE_STRIP_RE = re.compile(
    r"\b(paper|papers|arxiv|preprint|news|article|repository|repo|repos|recommend|recommended|"
    r"photo|photos|picture|pictures|image|images|video|videos|tutorial|docs|documentation)\b"
    r"|(论文|文献|新闻|资讯|推荐|一下|请问|谢谢|开源|代码库|最新消息|综述|照片|图片|视频|教程|官方文档|文档)",
    re.I,
)

# High-frequency geographic / corporate / generic intent tokens that MUST NOT satisfy a query
# by themselves when distinctive proper-noun / brand / technical anchors exist.
_GENERIC_LOW_IDF: set[str] = {
    # Chinese provinces, major cities & region suffixes
    "中国", "全国", "国内", "北京", "上海", "深圳", "广州", "贵阳", "贵州", "杭州", "成都", "重庆",
    "武汉", "西安", "南京", "苏州", "天津", "长沙", "郑州", "青岛", "大连", "厦门", "福州", "合肥",
    "昆明", "南宁", "海口", "海南", "江苏", "浙江", "广东", "河南", "四川", "湖南", "湖北", "福建",
    "山东", "陕西", "广西", "云南", "河北", "山西", "辽宁", "吉林", "黑龙江", "安徽", "江西", "甘肃",
    "青海", "新疆", "西藏", "宁夏", "内蒙古", "香港", "澳门", "台湾", "高新区", "新区", "开发区",
    # Chinese corporate / industry / legal / search-intent generics
    "有限", "责任", "公司", "有限公司", "有限责任公司", "股份有限公司", "集团有限公司", "集团", "企业",
    "办公", "商业", "管理", "商业管理", "服务", "数据", "科技", "信息", "贸易", "商贸", "咨询",
    "文化", "传媒", "发展", "实业", "投资", "工程", "建筑", "网络", "电子", "软件", "技术", "中心",
    "厂家", "工厂", "门店", "连锁", "品牌", "平台", "机构", "单位", "学校", "大学", "医院",
    "法定", "代表", "代表人", "法定代表人", "法人", "注册", "资本", "注册资本", "地址", "电话", "官网",
    "官方网站", "简介", "介绍", "工商", "工商信息", "工商注册", "企查查", "天眼查", "爱企查", "启信宝",
    "水滴信用", "年报", "股东", "高管", "总经理", "董事长", "总裁", "创始人", "创办", "成立", "日期",
    "成立日期", "经营", "范围", "经营范围", "统一", "社会", "信用", "代码", "统一社会信用代码", "信用代码",
    "任职", "履历", "简历", "招聘", "求职", "职位", "岗位", "资料", "查询", "搜索", "最新", "消息",
    "新闻", "报道", "文章", "评测", "实测", "对比", "比较", "推荐", "教程", "指南", "文档", "问题",
    "方法", "原理", "特点", "区别", "差异", "架构", "方案", "报告", "论文", "开源", "项目",
    "框架", "工具", "系统", "模型", "照片", "图片", "视频", "头像", "怎么", "如何", "什么", "哪些",
    "开启", "使用", "模式", "安装", "配置", "详解", "总结", "简短", "背景", "情况", "核心", "吞吐", "性能",
    # English corporate / geographic / generic modifiers
    "co", "ltd", "limited", "inc", "llc", "corp", "corporation", "company", "companies", "group",
    "office", "commercial", "management", "service", "services", "technology", "technologies", "tech",
    "data", "info", "information", "profile", "about", "home", "homepage", "official", "website", "site",
    "china", "chinese", "guiyang", "guizhou", "beijing", "shanghai", "shenzhen", "guangzhou", "hangzhou",
    "chengdu", "chongqing", "wuhan", "nanjing", "tianjin", "suzhou", "xian", "changsha", "zhengzhou",
    "news", "latest", "report", "search", "find", "guide", "tutorial", "docs", "documentation", "paper",
    "github", "repo", "architecture", "comparison", "review", "photo", "image", "video", "founder", "ceo",
    "legal", "representative", "registration", "enable", "build", "mode", "summary", "how", "what", "who",
}

_ZH_REGION_PREFIXES = (
    "贵州省", "贵阳市", "北京市", "上海市", "深圳市", "广州市", "杭州市", "成都市", "重庆市",
    "武汉市", "西安市", "南京市", "苏州市", "天津市", "长沙市", "郑州市", "江苏省", "浙江省",
    "广东省", "河南省", "四川省", "湖南省", "湖北省", "福建省", "山东省", "陕西省", "海南省",
    "贵州", "贵阳", "北京", "上海", "深圳", "广州", "杭州", "成都", "重庆", "武汉", "西安",
    "南京", "苏州", "天津", "长沙", "郑州", "江苏", "浙江", "广东", "河南", "四川", "湖南",
    "湖北", "福建", "山东", "陕西", "海南", "中国", "中华",
)
_ZH_INDUSTRY_SUFFIXES = (
    "电子商务", "商业管理", "信息咨询", "企业管理", "物业管理", "物业服务", "数据服务", "信息技术",
    "科技发展", "文化传媒", "供应链管理", "供应链", "新材料", "商业", "办公", "管理", "数据", "服务",
    "科技", "信息", "网络", "电子", "贸易", "商贸", "投资", "咨询", "文化", "传媒", "教育", "医疗",
    "能源", "工程", "建筑", "制造", "汽车", "物流", "餐饮", "食品", "实业", "农业", "环保", "金融",
    "软件", "智能", "生物", "医药", "物业", "装饰", "设计", "材料",
)
_ZH_COMPANY_RE = re.compile(
    r"([\u4e00-\u9fff（）()·]{4,24}?(?:有限责任公司|股份有限公司|集团有限公司|有限公司))"
)
_QUOTED_RE = re.compile(r'["“]([^"”]{2,48})["”]')

# Culinary / tourism decoy guards for polysemous short CJK names (e.g. 白巧 vs 白巧克力 / 抹茶甜品)
_CULINARY_QUERY_RE = re.compile(r"(巧克力|甜品|奶茶|蛋糕|抹茶|烘焙|零食|美食|餐厅|菜系|小吃|冰淇淋|粽子|饮品|咖啡)")
_CULINARY_PAGE_RE = re.compile(r"(巧克力|抹茶|甜品节|甜品|奶茶|冰淇淋|粽子|菜系|餐厅|零食连锁|蛋糕|烘焙|商超|十大景点|旅游攻略)")
_COMPARISON_QUERY_RE = re.compile(
    r"(\bvs\.?\b|\bversus\b|\bcompare\b|\bcomparison\b|\bdifferences?\b|对比|比较|区别|差异|优缺点|横向评测)",
    re.I,
)
_COMPOUND_BRAND_SUFFIXES_Q = (
    "数据", "科技", "办公", "软件", "集团", "智能", "生物", "医药", "网络", "传媒", "医疗", "资本",
)
_SPACED_SPEC_RE = re.compile(r"\b(pep|rfc|iso|ieee|cve|eip|bip|jep)[-\s_]*0*(\d{1,6}(?:-\d{1,6})?)\b", re.I)
_FALSE_SUBSTRING_COMPOUNDS: dict[str, re.Pattern] = {
    "白巧": re.compile(r"白巧(?:克力|克|抹茶|慕斯|拿铁|酱|脆|味|莓|饼|甜品|蛋糕|奶茶|芝士|布丁|冰|卷|派|酥)"),
}


@dataclass
class QueryAnchorSpec:
    quoted_phrases: list[str]
    companies: list[dict[str, str]]
    distinctive_terms: list[str]
    context_terms: list[str]
    all_terms: tuple[str, ...]
    is_culinary_query: bool = False
    is_comparison_query: bool = False


_ZH_COMP_LEADING_NOISE_RE = re.compile(
    r"^.*?(?:的|与|和|在|由|从|对|访|是|为|向|称|据|看|关于|加入|创办|创立|旗下|来自|位于)"
)


def extract_zh_company_info(text: str) -> list[dict[str, str]]:
    """Decompose Chinese corporate names into ``{full, city, brand, industry}``."""
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for m in _ZH_COMPANY_RE.finditer(text or ""):
        full = m.group(1)
        # Trim sentence verbs/particles that regex accidentally swallowed before a province/city prefix
        # e.g. "访贵州人和致远数据服务有限责任公司" -> "贵州人和致远数据服务有限责任公司"
        if not any(full.startswith(pfx) for pfx in _ZH_REGION_PREFIXES):
            best_pos = -1
            for pfx in _ZH_REGION_PREFIXES:
                idx = full.find(pfx)
                if 0 < idx < len(full) - 6 and (best_pos == -1 or idx < best_pos):
                    best_pos = idx
            if best_pos > 0:
                full = full[best_pos:]
            else:
                trimmed = _ZH_COMP_LEADING_NOISE_RE.sub("", full)
                if len(trimmed) >= 6:
                    full = trimmed
        if full in seen or len(full) < 6:
            continue
        seen.add(full)
        body = re.sub(r"(有限责任公司|股份有限公司|集团有限公司|有限公司)$", "", full)
        city = ""
        for pfx in _ZH_REGION_PREFIXES:
            if body.startswith(pfx) and len(body) - len(pfx) >= 2:
                city = pfx.rstrip("省市")
                body = body[len(pfx) :]
                break
        industries: list[str] = []
        changed = True
        while changed and len(body) > 2:
            changed = False
            for ind in _ZH_INDUSTRY_SUFFIXES:
                if body.endswith(ind) and len(body) - len(ind) >= 2:
                    industries.insert(0, ind)
                    body = body[: -len(ind)]
                    changed = True
                    break
        brand = body.strip()
        if len(brand) >= 2:
            out.append(
                {
                    "full": full,
                    "city": city,
                    "brand": brand,
                    "brand_plus": (brand + industries[0]) if industries else brand,
                    "industry": "".join(industries),
                }
            )
    return out


def has_zh_full_company_name(text: str) -> bool:
    return bool(_ZH_COMPANY_RE.search(text or ""))


# Chinese function words / question words: never valid as a standalone distinctive anchor.
_ZH_FUNCTION_CHARS = set("的了是在和与及或把被让给从到为以于而但就也都还又很太更最个位名条篇张份次种样里上下中前后左右第")
_ZH_NON_ENTITY_TOKENS = {
    "什么", "怎么", "如何", "为什么", "为何", "哪些", "哪个", "哪里", "多少", "是谁", "有没有", "是不是",
    "能否", "可以", "应该", "需要", "想要", "希望", "请问", "谢谢", "一下", "关于", "对于", "以及", "或者",
    "还是", "但是", "因为", "所以", "如果", "这个", "那个", "这些", "那些", "他们", "她们", "我们", "你们",
    "自己", "现在", "最近", "目前", "今天", "昨天", "明天", "今年", "去年", "时候", "地方", "东西", "事情",
    "方向", "内容", "部分", "意思", "结果", "原因", "影响", "作用", "优势", "缺点", "优点", "要求", "条件",
    "标准", "流程", "步骤", "过程", "状态", "水平", "能力", "性能", "速度", "效率", "情况", "方面", "方式",
}


# Substrings that disqualify a token from being an entity anchor. A token containing a question
# word ("法人是谁") or a corporate attribute ("法定代表人") describes the request, not the target,
# and as a mandatory anchor it silently rejects genuine hits.
_ZH_QUESTION_SUBSTRINGS = (
    "谁", "什么", "怎么", "如何", "哪些", "哪个", "哪里", "多少", "吗", "呢", "是不是", "有没有", "能否",
)
_ZH_FACET_SUBSTRINGS = (
    "法人", "法定代表", "股东", "高管", "董事长", "总经理", "监事", "董事", "注册资本", "实缴", "经营范围",
    "信用代码", "成立日期", "工商", "企查查", "天眼查", "爱企查", "启信宝", "水滴信用", "股权", "年报",
    "参保", "对外投资", "分支机构", "实控人", "实际控制人", "受益所有人", "董监高", "主要人员",
)


_ZH_PARTICLE_EDGE_CHARS = set("的了着过吗呢吧啊哦嘛")


def _is_cjk_anchor_token(tok: str) -> bool:
    """True when a short CJK token is a genuine entity/name rather than a function-word fragment."""
    if len(tok) < 2 or tok in _ZH_NON_ENTITY_TOKENS or tok in _GENERIC_LOW_IDF:
        return False
    if any(w in tok for w in _ZH_QUESTION_SUBSTRINGS):
        return False
    if any(w in tok for w in _ZH_FACET_SUBSTRINGS):
        return False
    if all(ch in _ZH_FUNCTION_CHARS for ch in tok):
        return False
    # Reject 2-char particle fragments ("他的", "去了") without killing proper brands ("华为", "阿里", "人和", "中兴")
    if len(tok) == 2 and (tok[0] in _ZH_PARTICLE_EDGE_CHARS or tok[-1] in _ZH_PARTICLE_EDGE_CHARS):
        return False
    # Reject 3+ char fragments that merely glue a function word onto a generic noun ("的照片", "的区别")
    if len(tok) >= 3 and (tok[0] in _ZH_FUNCTION_CHARS or tok[-1] in _ZH_FUNCTION_CHARS):
        core = tok.strip("".join(_ZH_FUNCTION_CHARS))
        if len(core) < 2 or core in _ZH_NON_ENTITY_TOKENS or core in _GENERIC_LOW_IDF:
            return False
    return True


def _clean_terms(q: str) -> tuple[str, ...]:
    cleaned = re.sub(r"\s+", " ", _TYPE_CUE_STRIP_RE.sub(" ", q or "")).strip(" ?？!！,，。") or (q or "")
    toks = tokenize_for_match(cleaned)
    if toks:
        return toks
    return tokenize_for_match(q or "")


def _query_term_sets(pq: ParsedQuery) -> list[tuple[str, ...]]:
    sets: list[tuple[str, ...]] = []
    seen: set[tuple[str, ...]] = set()
    for cand in [pq.search_query] + list(pq.neural_queries or []):
        t = _clean_terms(cand)
        if t and t not in seen:
            seen.add(t)
            sets.append(t)
    return sets


def extract_query_anchors(pq: ParsedQuery) -> QueryAnchorSpec:
    """Identify mandatory quoted phrases, Chinese corporate trade names, and high-IDF distinctive anchors."""
    raw_blob = f"{pq.original or ''} {pq.search_query or ''}"
    quoted: list[str] = []
    seen_q: set[str] = set()
    for m in _QUOTED_RE.finditer(raw_blob):
        qstr = m.group(1).strip()
        nq = _NON_ALNUM_CJK_RE.sub("", qstr.lower())
        if len(nq) >= 2 and nq not in seen_q:
            seen_q.add(nq)
            quoted.append(qstr)

    companies = extract_zh_company_info(raw_blob)
    all_terms = _clean_terms(pq.search_query or pq.original or "")

    distinctive: list[str] = []
    context: list[str] = []
    seen_d: set[str] = set()

    def _add_dist(tok: str) -> None:
        t = tok.strip().lower()
        if len(t) >= 2 and t not in _GENERIC_LOW_IDF and t not in seen_d:
            seen_d.add(t)
            distinctive.append(t)

    # 1. Corporate brand trade names (字号) have top anchor priority
    comp_fulls = [c["full"] for c in companies]
    for comp in companies:
        _add_dist(comp["brand"])
        if comp["city"]:
            context.append(comp["city"].lower())
        for ind in _ZH_INDUSTRY_SUFFIXES:
            if ind in comp["industry"]:
                context.append(ind)

    # 1b. Compound short Chinese brands (e.g. "人和数据" in "人和数据江南", "优创办公") & spaced specs ("PEP 703")
    _brand_bad_chars = set("他她它我你这那哪谁什怎吗呢吧啊的了着过")
    compound_brands: list[str] = []
    for sfx in _COMPOUND_BRAND_SUFFIXES_Q:
        for m_cb in re.finditer(rf"([\u4e00-\u9fff]{{2}}){sfx}", raw_blob):
            cb = m_cb.group(0)
            stem = m_cb.group(1)
            if any(cb in full for full in comp_fulls):
                continue
            if any(ch in _brand_bad_chars for ch in stem) or not _is_cjk_anchor_token(stem):
                continue
            _add_dist(cb)
            compound_brands.append(cb)

    spaced_spec_words: set[str] = set()
    for m_sp in _SPACED_SPEC_RE.finditer(raw_blob):
        spec_id = f"{m_sp.group(1).lower()} {m_sp.group(2).lower()}"
        _add_dist(spec_id)
        spaced_spec_words.add(m_sp.group(1).lower())
        spaced_spec_words.add(m_sp.group(2).lower())

    # 2. Explicit core entities (decomposing any Chinese company names inside core_entities too!)
    for ent in pq.core_entities or []:
        ent_s = ent.strip()
        if not ent_s:
            continue
        m_ent = _SPACED_SPEC_RE.fullmatch(ent_s)
        if m_ent:
            _add_dist(f"{m_ent.group(1).lower()} {m_ent.group(2).lower()}")
            continue
        if len(ent_s) == 4 and any(ent_s.endswith(sfx) for sfx in _COMPOUND_BRAND_SUFFIXES_Q):
            if not any(ent_s in full for full in comp_fulls) and _is_cjk_anchor_token(ent_s[:2]):
                _add_dist(ent_s)
                if ent_s not in compound_brands:
                    compound_brands.append(ent_s)
                continue
        ent_comps = extract_zh_company_info(ent_s)
        if ent_comps:
            for c in ent_comps:
                _add_dist(c["brand"])
        else:
            for tok in tokenize_for_match(ent_s) or (ent_s.lower(),):
                if any(tok in cb for cb in compound_brands) or tok in spaced_spec_words:
                    continue
                if _is_cjk_anchor_token(tok):
                    _add_dist(tok)
                else:
                    if tok not in context:
                        context.append(tok)

    # 3. Remaining non-generic query tokens
    for tok in all_terms:
        if any(tok in cb for cb in compound_brands) or tok in spaced_spec_words:
            continue
        if tok in _GENERIC_LOW_IDF or not _is_cjk_anchor_token(tok):
            if tok not in context:
                context.append(tok)
        else:
            if any(comp["full"] == tok for comp in companies):
                continue
            _add_dist(tok)

    # Also capture standalone 2-4 char CJK tokens separated by spaces in search_query (e.g. "白巧 贵阳")
    for part in re.split(r"[\s,，。？！\"“”]+", pq.search_query or ""):
        if any(part in cb or cb in part for cb in compound_brands) or any(part in full for full in comp_fulls):
            continue
        if re.fullmatch(r"[\u4e00-\u9fff]{2,4}", part) and part not in _GENERIC_LOW_IDF:
            if _is_cjk_anchor_token(part):
                _add_dist(part)

    return QueryAnchorSpec(
        quoted_phrases=quoted,
        companies=companies,
        distinctive_terms=distinctive,
        context_terms=list(dict.fromkeys(context)),
        all_terms=all_terms,
        is_culinary_query=bool(_CULINARY_QUERY_RE.search(raw_blob)),
        is_comparison_query=bool(_COMPARISON_QUERY_RE.search(raw_blob)),
    )


def _anchor_matches_text(anchor: str, text_low: str, norm_text: str, is_culinary_query: bool) -> bool:
    """Check whether ``anchor`` genuinely matches ``text_low`` (guarding polysemous false substrings)."""
    a = anchor.lower()
    if a in _FALSE_SUBSTRING_COMPOUNDS and not is_culinary_query:
        cleaned = _FALSE_SUBSTRING_COMPOUNDS[a].sub(" ", text_low)
        if a not in cleaned:
            return False
        return True
    # Spaced specification IDs: "pep 703" matches "pep 703", "pep-703", "pep-0703", "pep0703"
    m_sp = _SPACED_SPEC_RE.fullmatch(a)
    if m_sp:
        prefix, num = m_sp.group(1).lower(), m_sp.group(2).lower()
        if re.search(rf"\b{re.escape(prefix)}[-\s_]*0*{re.escape(num)}\b", text_low):
            return True
        return False
    # Compound Chinese short brand ("人和数据" -> matches "人和数据" OR "人和致远数据服务" within 0..4 CJK chars)
    if len(a) == 4 and any(a.endswith(sfx) for sfx in _COMPOUND_BRAND_SUFFIXES_Q) and re.fullmatch(r"[\u4e00-\u9fff]{4}", a):
        if a in text_low:
            return True
        stem, sfx = a[:2], a[2:]
        return bool(re.search(rf"{re.escape(stem)}[\u4e00-\u9fff]{{0,4}}{re.escape(sfx)}", text_low))
    if a in text_low:
        return True
    na = _NON_ALNUM_CJK_RE.sub("", a)
    return len(na) >= 3 and na in norm_text


def _is_wrong_chinese_company(h: SearchHit, companies: list[dict[str, str]]) -> bool:
    """Reject pages that are positively about a DIFFERENT Chinese company.

    Only positive evidence counts: a page that merely omits the city (very common on 爱企查 /
    企查查 / news titles) is NOT a different company — the previous version rejected those and
    made company lookups return nothing.
    """
    if not companies:
        return False
    title = h.title or ""
    blob = f"{title} {h.snippet or ''} {(h.text or '')[:800]}"

    # 1. Positive match with the target company -> definitely not wrong.
    for comp in companies:
        if comp["full"] in blob:
            return False
        if comp["brand"] in blob:
            if comp["city"] and comp["city"] in blob:
                return False  # brand + city
            if any(ind in blob for ind in _ZH_INDUSTRY_SUFFIXES if ind and ind in comp["industry"]):
                return False  # brand + industry (city simply not repeated on this page)

    # 2. Positive evidence of a DIFFERENT company in the title.
    for tc in extract_zh_company_info(title):
        for comp in companies:
            if tc["full"] == comp["full"]:
                return False
            if tc["brand"] != comp["brand"]:
                return True  # a different brand altogether
            if comp["city"] and tc["city"] and tc["city"] != comp["city"]:
                return True  # same brand, explicitly different city

    # 3. The brand appears with a DIFFERENT industry and without the target city
    #    (e.g. "优创科技(中国)有限公司" when searching "贵阳优创办公商业管理有限公司").
    for comp in companies:
        if comp["brand"] not in blob:
            continue
        if comp["city"] and comp["city"] in blob:
            continue  # city matches -> same company
        if any(ind in blob for ind in _ZH_INDUSTRY_SUFFIXES if ind and ind in comp["industry"]):
            continue  # target industry present -> same company
        other_industry = any(
            ind in blob and ind not in comp["industry"] for ind in _ZH_INDUSTRY_SUFFIXES
        )
        if other_industry or _ZH_COMPANY_RE.search(blob):
            return True
    return False


def _anchor_only_inside_other_company(h: SearchHit, spec: QueryAnchorSpec) -> bool:
    """True when a distinctive anchor occurs ONLY inside a different company's legal name.

    "广州白巧志贸易有限公司" matches the person-name anchor "白巧" purely by accident; the old
    city/industry heuristic caught it but also rejected correct pages that omit the city.
    """
    if not spec.distinctive_terms or not spec.companies:
        # Without a known target company we cannot call any page company "another" one.
        return False
    blob = f"{h.title or ''} {h.snippet or ''} {(h.text or '')[:800]}"
    target_brands = {c["brand"] for c in spec.companies}
    target_fulls = {c["full"] for c in spec.companies}

    stripped = blob
    for tc in extract_zh_company_info(blob):
        if tc["full"] in target_fulls or tc["brand"] in target_brands:
            continue  # the target company itself
        forms = [tc["full"], tc["brand"]]
        if tc.get("city"):
            forms.append(tc["city"] + tc["brand"])
        for form in forms:
            if form:
                stripped = stripped.replace(form, " ")

    for d in spec.distinctive_terms:
        if d in blob and d not in stripped:
            return True
    return False


def compute_precision_score(h: SearchHit, pq: ParsedQuery) -> tuple[float, float, float]:
    """Return ``(relevance_score, best_term_coverage, entity_coverage)`` in 0..1."""
    term_sets = _query_term_sets(pq)
    spec = extract_query_anchors(pq)
    title_low = (h.title or "").lower()
    url_low = (h.url or "").lower()
    body_low = f"{h.snippet or ''} {(h.text or '')[:1500]}".lower()
    joined = f"{title_low} {body_low} {url_low}"
    norm_joined = _NON_ALNUM_CJK_RE.sub("", joined)

    # Prioritize distinctive anchors in coverage so generic words ("贵阳"/"公司"/"Co"/"Ltd") don't inflate score
    eval_terms = tuple(spec.distinctive_terms) if spec.distinctive_terms else (term_sets[0] if term_sets else ())
    best_cov = 0.0
    best_title_cov = 0.0
    best_bg = 0.0
    if eval_terms:
        t_hits = sum(1 for t in eval_terms if _anchor_matches_text(t, title_low, _NON_ALNUM_CJK_RE.sub("", title_low), spec.is_culinary_query))
        j_hits = sum(1 for t in eval_terms if _anchor_matches_text(t, joined, norm_joined, spec.is_culinary_query))
        denom = 1 if (spec.is_comparison_query and len(eval_terms) >= 2 and j_hits >= 1) else len(eval_terms)
        best_title_cov = min(1.0, t_hits / denom)
        best_cov = min(1.0, j_hits / denom)
    for terms in term_sets:
        j_all = sum(1 for t in terms if t in joined) / len(terms)
        if not spec.distinctive_terms and j_all > best_cov:
            best_cov = j_all
            best_title_cov = sum(1 for t in terms if t in title_low) / len(terms)
        if len(terms) >= 2:
            bgs = [f"{terms[i]} {terms[i + 1]}" for i in range(len(terms) - 1)]
            bg_c = sum(1 for bg in bgs if bg in joined or bg.replace(" ", "") in joined) / len(bgs)
            if bg_c > best_bg:
                best_bg = bg_c

    # Context modifier bonus (e.g., matching city/industry IN ADDITION to distinctive anchor)
    ctx_bonus = 0.0
    if spec.context_terms and best_cov > 0:
        ctx_hits = sum(1 for c in spec.context_terms if c in joined)
        ctx_bonus = 0.12 * (ctx_hits / len(spec.context_terms))

    ent_cov = 1.0
    if spec.distinctive_terms:
        ent_matched = sum(1 for e in spec.distinctive_terms if _anchor_matches_text(e, joined, norm_joined, spec.is_culinary_query))
        ent_cov = ent_matched / len(spec.distinctive_terms)

    score = 0.42 * best_title_cov + 0.36 * best_cov + 0.10 * best_bg + ctx_bonus
    nq = _NON_ALNUM_CJK_RE.sub("", (pq.search_query or "").lower())
    nt = _NON_ALNUM_CJK_RE.sub("", title_low)
    if nq and len(nq) >= 3 and nq in nt:
        score += 0.22
    # Exact full Chinese company name match bonus
    if any(comp["full"] in (h.title or "") or comp["full"] in joined for comp in spec.companies):
        score += 0.25

    if spec.distinctive_terms:
        if ent_cov == 1.0:
            score += 0.12
        elif ent_cov == 0.0:
            score *= 0.10

    prof = authority_profile(h, pq)
    # Authority is a calibration tie-breaker among RELEVANT hits (never rescues 0-anchor hits!)
    if best_cov > 0:
        score = score * (0.86 + 0.20 * prof.score)
        if prof.is_official_entity:
            score += 0.16
    if prof.tier == "low":
        score *= 0.30
    elif prof.is_repost and prof.tier == "aggregator":
        score *= 0.78

    if (pq.category == "image" or "images" in (pq.verticals or [])) and (h.media or {}).get("images"):
        score += 0.16

    return float(min(1.0, max(0.0, score))), float(best_cov), float(ent_cov)


def filter_irrelevant_hits(
    hits: list[SearchHit],
    pq: ParsedQuery,
    *,
    strict: bool = True,
) -> tuple[list[SearchHit], int]:
    """Strict relevance precision gate: enforces quoted phrases, distinctive high-IDF anchors,
    polysemy/culinary decoy guards, and cross-company disambiguation BEFORE returning to the Agent.

    Returns ``(clean_hits, dropped_noise_count)``.
    """
    if not hits:
        return [], 0
    term_sets = _query_term_sets(pq)
    if not term_sets:
        return hits, 0

    spec = extract_query_anchors(pq)
    primary_terms = term_sets[0]
    has_distinctive = bool(spec.distinctive_terms)
    scored_rows: list[tuple[SearchHit, float, float, float, AuthorityProfile, str, str, list[str]]] = []
    entity_hit_count = 0
    multi_anchor_hit_count = 0

    for h in hits:
        title_low = (h.title or "").lower()
        body_low = f"{h.snippet or ''} {(h.text or '')[:1500]}".lower()
        joined = f"{title_low} {body_low} {(h.url or '').lower()}"
        norm_joined = _NON_ALNUM_CJK_RE.sub("", joined)
        rel, cov, ecov = compute_precision_score(h, pq)
        prof = authority_profile(h, pq)
        matched_dist = [
            d for d in spec.distinctive_terms if _anchor_matches_text(d, joined, norm_joined, spec.is_culinary_query)
        ]
        if has_distinctive and ecov > 0:
            entity_hit_count += 1
        if len(matched_dist) >= 2:
            multi_anchor_hit_count += 1
        scored_rows.append((h, rel, cov, ecov, prof, joined, norm_joined, matched_dist))

    kept: list[SearchHit] = []
    dropped = 0
    for h, rel, cov, ecov, prof, joined, norm_joined, matched_dist in scored_rows:
        is_image_verified = (
            (pq.category == "image" or "images" in (pq.verticals or []))
            and bool((h.media or {}).get("images"))
            and h.source in ("so360_images", "wikimedia_images")
        )
        is_neural_only = (h.sources == ["neural"]) or (not h.sources and h.source == "neural")

        # 1. Exact quoted phrase enforcement: if caller wrote "优创办公", hits MUST contain it!
        if spec.quoted_phrases and not is_image_verified:
            missing_quote = False
            for qp in spec.quoted_phrases:
                if not _anchor_matches_text(qp, joined, norm_joined, spec.is_culinary_query):
                    missing_quote = True
                    break
            if missing_quote:
                dropped += 1
                continue

        # 2. Culinary / tourism decoy rejection on non-culinary entity/company queries
        if not spec.is_culinary_query and (spec.companies or any(k in _FALSE_SUBSTRING_COMPOUNDS for k in spec.distinctive_terms)):
            if _CULINARY_PAGE_RE.search(h.title or ""):
                dropped += 1
                continue

        # 3. Mandatory distinctive anchor gate: NEVER accept pages matching only generic words
        #    (e.g. "贵阳", "公司", "Co", "Ltd", "管理") when high-IDF anchors ("优创", "白巧", "vLLM") exist!
        if has_distinctive and ecov == 0.0 and not is_image_verified:
            dropped += 1
            continue

        # 4. Zero substantive overlap -> hard noise drop
        if cov == 0.0 and not is_image_verified:
            dropped += 1
            continue

        # 5. Cross-company disambiguation: drop pages clearly about a DIFFERENT Chinese company
        if strict and spec.companies and _is_wrong_chinese_company(h, spec.companies):
            dropped += 1
            continue

        # 5b. An anchor that only survives inside ANOTHER company's legal name is a false match
        if strict and not is_image_verified and _anchor_only_inside_other_company(h, spec):
            dropped += 1
            continue

        # 6. Coupled Multi-Anchor Co-Occurrence Gate ("搜A+B绝不返回只含A或只含B的噪音"):
        #    a) When >=2 distinctive anchors exist (non-comparison query) and at least one candidate
        #       genuinely matches >=2 anchors (e.g. "人和数据" + "江南", or "vLLM" + "PagedAttention"),
        #       reject single-anchor decoys ("江南百景图", "中科江南", "江南吐鲁番", unrelated vLLM papers)
        #       unless the hit matches an exact full legal company name or quoted phrase from the query.
        has_exact_full_company = any(comp["full"].lower() in joined for comp in spec.companies)
        if (
            strict
            and not is_image_verified
            and not spec.is_comparison_query
            and len(spec.distinctive_terms) >= 2
            and len(matched_dist) < 2
            and not has_exact_full_company
            and not spec.quoted_phrases
        ):
            if multi_anchor_hit_count >= 1:
                dropped += 1
                continue
            # Even when 0 full-co-occurrence surface snippets exist yet, NEVER accept a bare 2-char
            # polysemous CJK token ("江南", "白巧", "人和") alone with zero other anchor or context match!
            if len(matched_dist) == 1 and re.fullmatch(r"[\u4e00-\u9fff]{2}", matched_dist[0]):
                meaningful_ctx = [c for c in spec.context_terms if len(c) >= 2 and c not in ("公司", "企业", "数据", "科技", "信息")]
                if not meaningful_ctx or not any(c in joined for c in meaningful_ctx):
                    dropped += 1
                    continue

        #    b) Single-anchor + context guard (e.g. "白巧 贵阳 公司"): short 2-char name without context is dropped
        if strict and not is_image_verified and len(spec.distinctive_terms) >= 1 and spec.context_terms:
            ctx_matched = any(c in joined for c in spec.context_terms)
            if len(matched_dist) == 1 and len(matched_dist[0]) <= 2 and re.fullmatch(r"[\u4e00-\u9fff]{2}", matched_dist[0]):
                if not ctx_matched:
                    dropped += 1
                    continue

        # 7. Local Qdrant index strict guard (never let stale unrelated cached pages hijack fresh queries)
        if is_neural_only:
            min_neural_cov = 0.45 if len(primary_terms) >= 2 else 0.5
            if cov < min_neural_cov or (has_distinctive and ecov == 0.0):
                dropped += 1
                continue
            if len(spec.distinctive_terms) >= 2 and not spec.is_comparison_query and len(matched_dist) < 2 and not has_exact_full_company:
                dropped += 1
                continue

        if strict:
            # 8. Core entity dominance gate
            if has_distinctive and entity_hit_count >= 2 and ecov == 0.0:
                dropped += 1
                continue

            # 9. Multi-term incidental single-word match gate (comparison queries allow matching any 1 compared entity)
            if (
                not spec.is_comparison_query
                and len(primary_terms) >= 3
                and cov < 0.28
                and (not has_distinctive or ecov < 0.34)
            ):
                dropped += 1
                continue

            # 10. Low-tier directory/aggregator with weak match
            if prof.tier == "low" and rel < 0.35:
                dropped += 1
                continue

            # 11. Absolute minimum relevance floor (rejects accidental deep-body/URL substring hits)
            if rel < 0.16 and not is_image_verified:
                dropped += 1
                continue

        # Populate fast precision baseline if rerank hasn't set scores yet
        h.extra["authority_tier"] = prof.tier
        h.extra["authority_label"] = prof.label
        h.extra["authority_score"] = round(prof.score, 3)
        h.extra["relevance_cov"] = round(cov, 3)
        if has_distinctive:
            h.extra["anchor_coverage"] = round(ecov, 3)
        if matched_dist:
            h.extra["matched_anchors"] = matched_dist[:5]
        if h.rerank_score is None:
            h.rerank_score = round(rel, 4)
        kept.append(h)

    if kept:
        max_fused = max((h.fused_score for h in kept), default=0.0) or 1.0
        for h in kept:
            if h.final_score <= 0:
                rel_s = h.rerank_score if h.rerank_score is not None else 0.5
                fused_norm = min(1.0, h.fused_score / max_fused) if h.fused_score > 0 else 0.0
                # Multiplicatively gate fused_norm by relevance so low-relevance rank-1 provider hits
                # never get artificially inflated above 0.35+.
                eff_fused = fused_norm * min(1.0, rel_s / 0.45)
                h.final_score = round(min(1.0, 0.76 * rel_s + 0.24 * eff_fused), 4)

    return kept, dropped


def normalize_url_safe(u: str) -> str:
    try:
        return normalize_url(u)
    except Exception:
        return u
