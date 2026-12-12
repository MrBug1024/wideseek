"""Main-text, metadata, media assets, citation/subpage links & outline extraction (HTML + PDF)."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urljoin, urlsplit

from ..media import ranked_images
from ..models import guess_category
from ..utils import detect_lang, normalize_url, parse_date, strip_html, url_domain
from .fetcher import FetchedPage

log = logging.getLogger("wideseek.extractor")

_VIDEO_EMBED_RE = re.compile(
    r"(youtube\.com/embed/|youtube-nocookie\.com/embed/|player\.bilibili\.com/|bilibili\.com/video/|player\.vimeo\.com/|v\.qq\.com/|player\.youku\.com/|ted\.com/talks/|loom\.com/embed/)",
    re.I,
)
_VIDEO_EXT_RE = re.compile(r"\.(mp4|webm|m3u8|mov)(\?|$)", re.I)
_AUDIO_EXT_RE = re.compile(r"\.(mp3|m4a|wav|ogg|flac|aac)(\?|$)", re.I)
_FILE_EXT_RE = re.compile(r"\.(pdf|docx?|xlsx?|pptx?|csv|tsv|parquet|jsonl|zip|tar\.gz)(\?|$)", re.I)
@dataclass
class Extracted:
    url: str
    title: str = ""
    text: str = ""
    author: str | None = None
    published_date: str | None = None
    lang: str | None = None
    image: str | None = None
    site_name: str | None = None
    description: str | None = None
    media: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"images": [], "videos": [], "audios": [], "files": []}
    )
    links: dict[str, list[dict[str, Any]]] = field(
        default_factory=lambda: {"citations": [], "subpages": []}
    )
    outline: list[dict[str, Any]] = field(default_factory=list)
    extra: dict = field(default_factory=dict)
    method: str = ""

    @property
    def ok(self) -> bool:
        return (bool(self.extra.get("work")) or len(self.text.strip()) >= 80
                or any(im.get("caption") or (im.get("type") == "article" and im.get("alt"))
                       for im in self.media.get("images", [])))

    def compact_media(self, query: str = "") -> dict[str, list[dict[str, Any]]]:
        media = {k: v for k, v in self.media.items() if v}
        if images := media.get("images"):
            media["images"] = (ranked_images(images, self.url, query) if query else images)[:15]
        return media

    def compact_links(self, max_citations: int = 12, max_subpages: int = 12) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        if self.links.get("citations"):
            out["citations"] = self.links["citations"][:max_citations]
        if self.links.get("subpages"):
            out["subpages"] = self.links["subpages"][:max_subpages]
        return out


def _meta(html: str, *names: str) -> str | None:
    for n in names:
        m = re.search(
            rf'<meta[^>]+(?:name|property)=["\']{re.escape(n)}["\'][^>]*content=["\']([^"\']+)["\']',
            html,
            re.I,
        ) or re.search(
            rf'<meta[^>]+content=["\']([^"\']+)["\'][^>]*(?:name|property)=["\']{re.escape(n)}["\']',
            html,
            re.I,
        )
        if m:
            return strip_html(m.group(1))[:500]
    return None


def _work_attribution(node: dict) -> dict:
    """Keep the byline and dates on the work that supplied them."""
    byline = node.get("author") or node.get("creator")
    title = node.get("headline") or node.get("name")
    if not isinstance(title, str) or not byline:
        return {}
    authors = byline if isinstance(byline, list) else [byline]
    credits = []
    for author in authors:
        name = _clean_author(author)
        credit = {"name": name} if name else {}
        if isinstance(author, dict):
            identifier = author.get("identifier")
            if isinstance(identifier, dict):
                identifier = identifier.get("value")
            for key, val in (("identifier", identifier), ("alternateName", author.get("alternateName"))):
                if isinstance(val, (str, int)) and val:
                    credit[key] = str(val)[:200]
        if credit:
            credits.append(credit)
    if not credits:
        return {}
    work = {"title": title[:300], "authors": credits}
    for key in ("datePublished", "uploadDate"):
        raw = node.get(key)
        if isinstance(raw, str) and (day := parse_date(raw)):
            work[key] = day.isoformat()
    return work


def _jsonld(html: str, page_url: str) -> dict:
    out: dict = {}
    videos: list[dict[str, Any]] = []
    typed_nodes = 0
    linked_works = []
    standalone_work = None
    for m in re.finditer(r'<script[^>]+type=["\']application/ld\+json["\'][^>]*>(.*?)</script>', html, re.S | re.I):
        try:
            data = json.loads(m.group(1).strip())
        except Exception:
            log.debug("skipping invalid ld+json block", exc_info=True)
            continue
        items = data if isinstance(data, list) else [data]
        if isinstance(data, dict) and "@graph" in data and isinstance(data["@graph"], list):
            items = data["@graph"]
        for it in items:
            if not isinstance(it, dict):
                continue
            t = it.get("@type")
            if isinstance(t, list):
                t = next(
                    (
                        x
                        for x in t
                        if x in ("Article", "NewsArticle", "ScholarlyArticle", "BlogPosting", "TechArticle", "Report", "WebPage", "JobPosting", "Person", "VideoObject")
                    ),
                    t[0] if t else None,
                )
            t_str = str(t or "")
            typed_nodes += bool(t_str)
            if t_str.endswith(("Article", "Posting")) or t_str in ("VideoObject", "AudioObject", "CreativeWork", "Report"):
                location = it.get("mainEntityOfPage") or it.get("url") or it.get("@id")
                if isinstance(location, dict):
                    location = location.get("@id")
                if isinstance(location, str):
                    try:
                        if normalize_url(urljoin(page_url, location)) == normalize_url(page_url):
                            linked_works.append(it)
                    except ValueError:
                        log.debug("ignoring malformed structured work address")
                elif location is None:
                    standalone_work = it
            if t_str == "VideoObject":
                v_url = it.get("contentUrl") or it.get("embedUrl")
                if isinstance(v_url, str) and v_url.startswith("http"):
                    videos.append({"url": v_url, "title": strip_html(str(it.get("name") or ""))[:140], "platform": url_domain(v_url)})
            if any(k in t_str for k in ("Article", "Report", "WebPage", "JobPosting", "Person", "Dataset", "SoftwareSourceCode")):
                out.setdefault("@type", t_str)
                for k in ("headline", "name", "description", "datePublished", "dateModified", "image", "author", "publisher", "keywords", "hiringOrganization", "jobLocation"):
                    if k in it and k not in out:
                        out[k] = it[k]
    primary = linked_works[0] if len(linked_works) == 1 else standalone_work if typed_nodes == 1 else None
    if primary and (work := _work_attribution(primary)):
        out["_work"] = work
    if videos:
        out["_videos"] = videos
    return out


def _clean_author(a) -> str | None:
    if not a:
        return None
    if isinstance(a, list):
        names = [_clean_author(x) for x in a]
        return ", ".join(n for n in names if n)[:200] or None
    if isinstance(a, dict):
        return _clean_author(a.get("name") or a.get("given"))
    s = strip_html(str(a))[:100].strip()
    toks = s.split()
    if re.search(r"(?:https?://|[^\s@]+@[^\s@]+\.[^\s@]+)", s, re.I):
        return None
    if len(toks) > 6 or (len(set(toks)) < len(toks) * 0.6 and len(toks) > 1) or len(s) < 2:
        return None
    return s or None


def _abs_http(base_url: str, raw: str | None) -> str | None:
    if not raw:
        return None
    raw = raw.strip()
    if not raw or raw.startswith(("data:", "javascript:", "mailto:", "tel:", "blob:")):
        return None
    full = urljoin(base_url, raw)
    return full if full.startswith(("http://", "https://")) else None


def _video_platform(u: str) -> str:
    dom = url_domain(u)
    for k, name in (
        ("youtube", "youtube"),
        ("youtu.be", "youtube"),
        ("bilibili", "bilibili"),
        ("vimeo", "vimeo"),
        ("ted.com", "ted"),
        ("qq.com", "tencent_video"),
        ("youku", "youku"),
        ("douyin", "douyin"),
        ("tiktok", "tiktok"),
    ):
        if k in dom:
            return name
    return dom or "video"


def _extract_dom_assets(html: str, page_url: str, ld: dict, og_image: str | None) -> tuple[dict[str, list[dict]], dict[str, list[dict]], list[dict]]:
    """Extract structured media (images/videos/audios/files), links (citations/subpages) & heading outline."""
    images: list[dict[str, Any]] = []
    videos: list[dict[str, Any]] = []
    audios: list[dict[str, Any]] = []
    files: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    subpages: list[dict[str, Any]] = []
    outline: list[dict[str, Any]] = []

    seen_img: dict[str, dict[str, Any]] = {}
    seen_vid: set[str] = set()
    seen_aud: set[str] = set()
    seen_file: set[str] = set()
    seen_cite: set[str] = set()
    seen_sub: set[str] = set()

    base_dom = url_domain(page_url)
    norm_self = normalize_url(page_url)

    def add_img(u: str | None, *, kind: str, alt: str = "", caption: str = "", title: str = "", adjacent: str = "") -> None:
        ab = _abs_http(page_url, u)
        if not ab:
            return
        # Keep the full address. Query parameters can select distinct pictures.
        item = seen_img.get(ab)
        if item is None:
            if len(images) >= 128:
                return
            item = {"url": ab, "type": kind, "source_url": page_url, "evidence_origin": "page"}
            seen_img[ab] = item
            images.append(item)
        for key, value in (("alt", alt), ("caption", caption), ("title", title), ("adjacent_text", adjacent)):
            if value:
                item.setdefault(key, value[:400])

    def add_video(u: str | None, title: str = "") -> None:
        ab = _abs_http(page_url, u)
        if not ab or len(videos) >= 10:
            return
        nu = normalize_url(ab)
        if nu in seen_vid:
            return
        seen_vid.add(nu)
        item: dict[str, Any] = {"url": ab, "platform": _video_platform(ab)}
        if title:
            item["title"] = title[:140]
        videos.append(item)

    def add_audio(u: str | None, title: str = "") -> None:
        ab = _abs_http(page_url, u)
        if not ab or len(audios) >= 8:
            return
        nu = normalize_url(ab)
        if nu in seen_aud:
            return
        seen_aud.add(nu)
        item: dict[str, Any] = {"url": ab}
        if title:
            item["title"] = title[:140]
        audios.append(item)

    def add_file(u: str | None, title: str = "", ext: str = "") -> None:
        ab = _abs_http(page_url, u)
        if not ab or len(files) >= 12:
            return
        nu = normalize_url(ab)
        if nu in seen_file:
            return
        seen_file.add(nu)
        if not ext:
            m = _FILE_EXT_RE.search(ab)
            ext = m.group(1).lower() if m else ("pdf" if "/pdf/" in ab.lower() else "file")
        item: dict[str, Any] = {"url": ab, "type": ext}
        if title:
            item["title"] = title[:160]
        files.append(item)

    if og_image:
        add_img(og_image, kind="cover")
    ld_img = ld.get("image")
    if isinstance(ld_img, str):
        add_img(ld_img, kind="cover")
    else:
        for obj in ld_img if isinstance(ld_img, list) else [ld_img]:
            if isinstance(obj, dict):
                asset = obj.get("contentUrl") or obj.get("url")
                caption = obj.get("caption")
                if isinstance(asset, str):
                    add_img(asset, kind="cover", caption=strip_html(caption) if isinstance(caption, str) else "")
    for v in ld.get("_videos") or []:
        add_video(v.get("url"), v.get("title", ""))

    og_vid = _meta(html, "og:video", "og:video:secure_url", "og:video:url", "twitter:player")
    if og_vid:
        add_video(og_vid)
    og_aud = _meta(html, "og:audio", "og:audio:secure_url")
    if og_aud:
        add_audio(og_aud)

    try:
        from lxml import html as lhtml

        tree = lhtml.fromstring(html)
        # Landmarks and visibility describe page chrome across sites and languages.
        for node in tree.xpath("//nav | //footer | //aside | //form | //header[not(ancestor::article or ancestor::main)]"
                               " | //*[@hidden or @aria-hidden='true' or @role='navigation' or @role='banner' or @role='contentinfo']"):
            parent = node.getparent()
            if parent is not None:
                parent.remove(node)
        main_nodes = tree.xpath("//article") or tree.xpath("//main")
        main_set = set()
        if main_nodes:
            for root_el in main_nodes:
                for desc in root_el.iter():
                    main_set.add(desc)

        # 1. Heading outline
        h_scope = main_nodes[0] if main_nodes else tree
        for h_el in h_scope.xpath(".//h1 | .//h2 | .//h3"):
            htxt = strip_html(h_el.text_content())
            if 2 <= len(htxt) <= 140 and len(outline) < 24:
                lvl = int(h_el.tag[1])
                if not outline or outline[-1]["title"] != htxt:
                    outline.append({"level": lvl, "title": htxt})

        # 2. Images (prioritize main/article content)
        img_els = sorted(tree.xpath("//img"), key=lambda el: 0 if el in main_set else 1)
        for img in img_els:
            w = img.get("width") or ""
            h = img.get("height") or ""
            if (w.isdigit() and int(w) < 80) or (h.isdigit() and int(h) < 80):
                continue
            raw_src = next((v for key in ("data-original", "data-src", "data-lazy-src", "src")
                            if (v := img.get(key)) and _abs_http(page_url, v)), None)
            caption = ""
            figures = img.xpath("ancestor::figure[1]")
            if figures and len(figures[0].xpath(".//img")) == 1:
                caps = figures[0].xpath("./figcaption")
                if len(caps) == 1:
                    # Creator/credit fields describe authorship, not the pictured subject.
                    words = caps[0].xpath(".//text()[not(ancestor::*[@itemprop='creator' or @itemprop='creditText' or @itemprop='copyrightNotice' or @rel='author'])]")
                    caption = " ".join(" ".join(words).split())
            adjacent = ""
            if not figures and img in main_set:
                # Some articles put a short, unmarked caption below a standalone
                # picture. Keep its weaker provenance for semantic review.
                blocks = img.xpath("ancestor::p[1]")
                if blocks and len(blocks[0].xpath(".//img")) == 1 and not blocks[0].text_content().strip():
                    following = blocks[0].getnext()
                    if following is not None and following.tag == "p" and not following.xpath(".//img|.//a|.//video"):
                        line = following.text_content().strip()
                        if 0 < len(line) <= 180:
                            adjacent = line
            add_img(raw_src, adjacent=adjacent, alt=strip_html(img.get("alt") or ""), title=strip_html(img.get("title") or ""),
                    caption=caption, kind="article" if img in main_set else "page")

        # 3. Video & Audio tags + Embed iframes
        for v_el in tree.xpath("//video"):
            add_video(v_el.get("src"), strip_html(v_el.get("title") or ""))
            for s_el in v_el.xpath(".//source"):
                add_video(s_el.get("src"))
        for a_el in tree.xpath("//audio"):
            add_audio(a_el.get("src"), strip_html(a_el.get("title") or ""))
            for s_el in a_el.xpath(".//source"):
                add_audio(s_el.get("src"))
        for ifr in tree.xpath("//iframe[@src]"):
            isrc = ifr.get("src") or ""
            if _VIDEO_EMBED_RE.search(isrc):
                add_video(isrc, strip_html(ifr.get("title") or ""))

        # 4. Anchor links: downloadable files, media links, external citations, internal subpages
        a_els = sorted(tree.xpath("//a[@href]"), key=lambda el: 0 if el in main_set else 1)
        for a in a_els:
            raw_href = (a.get("href") or "").strip()
            if not raw_href or raw_href.startswith("#"):
                continue
            ab = _abs_http(page_url, raw_href)
            if not ab:
                continue
            nu = normalize_url(ab)
            if nu == norm_self:
                continue
            anchor = strip_html(a.text_content() or a.get("title") or "")[:160]

            if _VIDEO_EXT_RE.search(ab) or _VIDEO_EMBED_RE.search(ab):
                add_video(ab, anchor)
            if _AUDIO_EXT_RE.search(ab):
                add_audio(ab, anchor)
            if _FILE_EXT_RE.search(ab) or ("arxiv.org/pdf/" in ab.lower()):
                add_file(ab, anchor)

            if re.search(r"\.(jpg|jpeg|png|gif|webp|svg|css|js|ico|woff2?)(\?|$)", ab, re.I):
                continue

            dom = url_domain(ab)
            in_body = a in main_set
            if dom and dom != base_dom:
                if nu not in seen_cite and len(citations) < 20 and (anchor or in_body):
                    seen_cite.add(nu)
                    citations.append(
                        {
                            "url": ab,
                            "title": anchor or dom,
                            "domain": dom,
                            "category": guess_category(ab, anchor),
                            "in_body": in_body,
                        }
                    )
            elif dom == base_dom:
                if nu not in seen_sub and len(subpages) < 25 and len(anchor) >= 2:
                    seen_sub.add(nu)
                    subpages.append(
                        {
                            "url": ab,
                            "title": anchor,
                            "path": urlsplit(ab).path or "/",
                            "in_body": in_body,
                        }
                    )
    except Exception as e:  # noqa: BLE001
        log.debug("dom asset extraction fallback on %s: %s", page_url, e)

    return (
        {"images": images, "videos": videos, "audios": audios, "files": files},
        {"citations": citations, "subpages": subpages},
        outline,
    )


def extract_pdf(fp: FetchedPage) -> Extracted:
    url = fp.final_url or fp.url
    ex = Extracted(url=url, method="pdf")
    ex.media["files"].append({"url": url, "title": "Original PDF", "type": "pdf"})
    try:
        import io

        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(fp.body))
        meta: Any = reader.metadata or {}
        ex.title = str(meta.get("/Title") or "").strip()
        ex.author = _clean_author(meta.author) if hasattr(meta, "author") else _clean_author(meta.get("/Author"))
        ex.extra["pdf_pages"] = len(reader.pages)
        pages = []
        seen_cite: set[str] = set()
        base_dom = url_domain(url)
        for p in reader.pages:
            try:
                pages.append(p.extract_text() or "")
            except Exception:
                pages.append("")
            # Extract embedded PDF URI annotations (references / dataset / repo links)
            try:
                annots = p.get("/Annots") or []
                for annot_ref in annots:
                    obj = annot_ref.get_object() if hasattr(annot_ref, "get_object") else annot_ref
                    act = obj.get("/A") if isinstance(obj, dict) else None
                    uri = str(act.get("/URI") or "").strip() if isinstance(act, dict) else ""
                    if uri.startswith(("http://", "https://")) and len(ex.links["citations"]) < 20:
                        nu = normalize_url(uri)
                        if nu not in seen_cite:
                            seen_cite.add(nu)
                            dom = url_domain(uri)
                            target_list = ex.links["subpages"] if dom == base_dom else ex.links["citations"]
                            target_list.append({"url": uri, "title": uri, "domain": dom, "category": guess_category(uri)})
            except Exception:
                log.debug("failed to collect a citation link", exc_info=True)
            if sum(len(x) for x in pages) > 60_000:
                break
        ex.text = re.sub(r"[ \t]+", " ", "\n".join(pages)).strip()
        if not ex.title:
            first = ex.text.strip().splitlines()[0][:120] if ex.text.strip() else ""
            ex.title = first
    except Exception as e:  # noqa: BLE001
        log.debug("pdf extraction failed %s: %s", fp.url, e)
    return ex


def extract_html(fp: FetchedPage) -> Extracted:
    html = fp.text()
    url = fp.final_url or fp.url
    ex = Extracted(url=url)
    ld = _jsonld(html, url)
    if work := ld.get("_work"):
        ex.extra["work"] = work
    try:
        import trafilatura

        doc = trafilatura.bare_extraction(
            html,
            url=url,
            no_fallback=False,
            favor_precision=False,
            include_comments=False,
            include_tables=True,
            include_links=False,
            with_metadata=True,
            output_format="python",
            deduplicate=True,
            target_language=None,
        )
        if doc is not None and not isinstance(doc, dict):
            ex.title = (doc.title or "").strip()
            ex.text = (doc.text or "").strip()
            ex.author = doc.author
            ex.published_date = doc.date
            ex.lang = doc.language
            ex.description = (doc.description or "").strip() or None
            ex.image = doc.image
            ex.site_name = doc.sitename
            ex.method = "trafilatura"
            if doc.categories:
                ex.extra["categories"] = list(doc.categories)[:10]
            if doc.tags:
                ex.extra["tags"] = list(doc.tags)[:20]
    except Exception as e:  # noqa: BLE001
        log.debug("trafilatura failed %s: %s", url, e)
    if len(ex.text) < 200:
        try:
            from lxml import html as lhtml

            tree = lhtml.fromstring(html)
            for bad in tree.xpath("//script|//style|//noscript|//svg|//nav|//footer|//header|//form|//iframe|//aside"):
                bad.getparent().remove(bad) if bad.getparent() is not None else None
            body = tree.xpath("//article") or tree.xpath("//main") or tree.xpath("//body")
            if body:
                txt = strip_html(body[0].text_content())
                if len(txt) > len(ex.text):
                    ex.text = txt
                    ex.method = "lxml"
        except Exception:
            log.debug("lxml body extraction failed", exc_info=True)
        if len(ex.text) < 200:
            txt = strip_html(re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I))
            if len(txt) > 200:
                ex.text = txt
                ex.method = "strip"

    if not ex.title:
        m = re.search(r"<title[^>]*>(.*?)</title>", html, re.S | re.I)
        ex.title = strip_html(m.group(1)) if m else ""
    if not ex.description:
        ex.description = _meta(html, "og:description", "description", "twitter:description")
    if work:
        ex.title = ex.title or work["title"]
        ex.author = ", ".join(a["name"] for a in work["authors"] if a.get("name")) or ex.author
        ex.published_date = work.get("datePublished") or work.get("uploadDate") or ex.published_date
    if not ex.author:
        ex.author = _clean_author(ld.get("author")) or _meta(html, "author", "article:author", "parsely-author")
    if not ex.published_date:
        d = (
            ld.get("datePublished")
            or _meta(
                html,
                "article:published_time",
                "datePublished",
                "date",
                "pubdate",
                "publishdate",
                "publish_time",
                "dc.date",
                "parsely-pub-date",
                "sailthru.date",
            )
        )
        pd = parse_date(d) if isinstance(d, str) else None
        if pd:
            ex.published_date = pd.isoformat()
    if not ex.image:
        ex.image = _meta(html, "og:image", "twitter:image")
    if not ex.site_name:
        ex.site_name = _meta(html, "og:site_name", "application-name")
    if ld.get("@type"):
        ex.extra["jsonld_type"] = ld.get("@type")
    if ld.get("keywords"):
        kw = ld["keywords"]
        ex.extra["keywords"] = [k.strip() for k in (kw.split(",") if isinstance(kw, str) else kw)][:20]

    # Rich media, citation/subpage links & heading outline
    ex.media, ex.links, ex.outline = _extract_dom_assets(html, url, ld, ex.image)
    if not ex.image and ex.media["images"]:
        ex.image = ex.media["images"][0]["url"]

    if not ex.lang:
        ex.lang = detect_lang(ex.title + "\n" + ex.text[:400])
    ex.title = re.sub(r"\s+", " ", ex.title or "").strip()[:300]
    return ex


def extract_page(fp: FetchedPage) -> Extracted:
    if not fp.ok:
        return Extracted(url=fp.url, method="failed")
    if fp.is_pdf:
        ex = extract_pdf(fp)
        if not ex.ok and fp.is_html:
            ex = extract_html(fp)
    else:
        ex = extract_html(fp)
    if ex.ok and not ex.lang:
        ex.lang = detect_lang(ex.title + "\n" + ex.text[:400])
    return ex
