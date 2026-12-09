"""Small shared helpers: logging, URL normalisation, hashing, language, dates."""
from __future__ import annotations

import hashlib
import html
import logging
import re
import sys
import uuid
import warnings
from datetime import UTC, date, datetime, timedelta
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import orjson

# --------------------------------------------------------------------------- logging & warnings
warnings.filterwarnings("ignore", message=".*SOCKS support in urllib3.*")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
for _tlog in ("trafilatura", "trafilatura.core", "trafilatura.utils", "courlan", "htmldate"):
    logging.getLogger(_tlog).setLevel(logging.CRITICAL)
logging.getLogger("jieba").setLevel(logging.ERROR)

_log = logging.getLogger("wideseek.utils")


def setup_logging(level: str = "INFO") -> None:
    root = logging.getLogger()
    if root.handlers:
        root.setLevel(level.upper())
        return
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S"))
    root.addHandler(handler)
    root.setLevel(level.upper())


def log(name: str) -> logging.Logger:
    return logging.getLogger(name)


# --------------------------------------------------------------------------- json
def json_dumps(obj) -> bytes:
    return orjson.dumps(obj, default=str)


# --------------------------------------------------------------------------- URLs
_UTM = re.compile(r"^utm_|^spm$|^from$|^ref$|^source$|^fbclid$|^gclid$|^share_|^vd_source$|^spm_id_from$", re.IGNORECASE)
_MOBILE_PREFIX = re.compile(r"^(m|mobile|wap)\.", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Canonical form used for de-duplication (strips tracking params, fragments, trailing slash)."""
    if not url:
        return url
    url = html.unescape(url.strip())
    parts = urlsplit(url)
    scheme = parts.scheme.lower() or "http"
    netloc = parts.netloc.lower()
    netloc = netloc.removeprefix("www.")
    path = parts.path
    if path.endswith("/") and len(path) > 1:
        path = path[:-1]
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _UTM.match(k)]
    query.sort()
    return urlunsplit((scheme, netloc, path, urlencode(query), ""))


def url_domain(url: str) -> str:
    try:
        netloc = urlsplit(url).netloc.lower()
    except ValueError:
        return ""
    netloc = netloc.removeprefix("www.")
    return netloc


def stable_uuid(*parts: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, "\x1f".join(parts)))


def sha1_hex(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", "ignore")).hexdigest()


# --------------------------------------------------------------------------- text
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def strip_html(s: str) -> str:
    if not s:
        return ""
    s = _TAG_RE.sub(" ", s)
    s = html.unescape(s)
    return _WS_RE.sub(" ", s).strip()


def truncate_chars(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    cut = s[:n]
    # prefer cutting at a sentence/paragraph boundary in the last 20%
    window = cut[int(n * 0.8) :]
    m = max(window.rfind("。"), window.rfind(". "), window.rfind("\n"), window.rfind("！"), window.rfind("？"))
    if m > 0:
        return cut[: int(n * 0.8) + m + 1].strip()
    return cut.rstrip() + "…"


def detect_lang(text: str) -> str | None:
    """Returns 'zh', 'en', ... (ISO-639-1 lowercase) or None.

    CJK scripts are decided by a unicode-range heuristic (fast, deterministic); Latin/
    Cyrillic etc. fall back to langdetect."""
    text = text.strip()
    if not text:
        return None
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return None
    cjk = sum(1 for ch in letters if "\u4e00" <= ch <= "\u9fff")
    kana = sum(1 for ch in letters if "\u3040" <= ch <= "\u30ff")
    hangul = sum(1 for ch in letters if "\uac00" <= ch <= "\ud7af")
    if kana > len(letters) * 0.2:
        return "ja"
    if hangul > len(letters) * 0.2:
        return "ko"
    if cjk > len(letters) * 0.15:
        return "zh"
    if cjk == 0 and len(text) < 8:
        return "en" if all(ch.isascii() for ch in letters) else None
    # Short pure-ASCII technical queries ("Python 3.13 PEP 703", "vLLM SGLang") get misclassified
    # as Welsh ("cy") / Afrikaans ("af") / Dutch ("nl") by character-ngram langdetect.
    if cjk == 0 and all(ch.isascii() for ch in letters) and len(text) <= 56:
        return "en"
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        code = detect(text)
        base = code.split("-")[0]
        if all(ch.isascii() for ch in letters) and base in {"cy", "af", "nl", "ro", "so", "tl", "sw", "ca", "da", "no", "sv"}:
            return "en"
        return base
    except Exception:
        return "en" if all(ch.isascii() for ch in letters) else None


# --------------------------------------------------------------------------- dates
_MONTHS = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12,
    "january": 1, "february": 2, "march": 3, "april": 4, "june": 6, "july": 7, "august": 8, "september": 9,
    "october": 10, "november": 11, "december": 12,
}


def parse_date(s: str | None) -> date | None:
    """Best-effort parse of the many date formats search engines emit."""
    if not s:
        return None
    s = s.strip()
    try:  # ISO first (handles 'Z', offsets, 'YYYY-MM-DD')
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
            return date.fromisoformat(s)
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt.date()
    except ValueError:
        _log.debug("date %r is not ISO formatted; trying CJK formats", s)
    m = re.match(r"(\d{4})[/.年](\d{1,2})[/.月](\d{1,2})", s)
    if m:
        try:
            return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
        except ValueError:
            return None
    m = re.match(r"(\d{1,2})[/.月](\d{1,2})[/.日]?[,/ ]*(\d{4})?", s)
    if m and len(s) <= 12:
        y = int(m.group(3)) if m.group(3) else date.today().year
        try:
            return date(y, int(m.group(1)), int(m.group(2)))
        except ValueError:
            return None
    m = re.search(r"([A-Za-z]+)\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})", s)
    if m and m.group(1).lower() in _MONTHS:
        try:
            return date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
        except ValueError:
            return None
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\.?\s+(\d{4})", s)
    if m and m.group(2).lower() in _MONTHS:
        try:
            return date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
        except ValueError:
            return None
    # relative ("2 hours ago", "3天前")
    rel = re.match(r"(\d+)\s*(second|minute|hour|day|week|month|year)s?\s*ago", s, re.IGNORECASE)
    zh = re.match(r"(\d+)\s*(秒|分钟|小时|天|日|周|星期|个月|月|年)前", s)
    try:
        if rel:
            n, unit = int(rel.group(1)), rel.group(2).lower()
            days = {"second": 0, "minute": 0, "hour": 0, "day": 1, "week": 7, "month": 30, "year": 365}[unit]
            return date.today() - timedelta(days=days * n)
        if zh:
            n, unit = int(zh.group(1)), zh.group(2)
            days = {"秒": 0, "分钟": 0, "小时": 0, "天": 1, "日": 1, "周": 7, "星期": 7, "个月": 30, "月": 30, "年": 365}[unit]
            return date.today() - timedelta(days=days * n)
    except Exception:
        return None
    return None


def to_iso(d: date | datetime | str | None) -> str | None:
    if d is None or d == "":
        return None
    if isinstance(d, str):
        return d[:10] if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", d) else d
    if isinstance(d, datetime):
        if d.tzinfo is None:
            d = d.replace(tzinfo=UTC)
        return d.isoformat()
    return d.isoformat()


def now_ts() -> int:
    return int(datetime.now(UTC).timestamp())
