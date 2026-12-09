"""Visual / Photo Deep Search: extract binary EXIF/XMP/PNG metadata + multimodal VLM forensic
analysis (OCR, entities, logos, landmarks, watermarks, clues) -> multi-angle deep web retrieval
-> canonical deduplication & authoritative intelligence assembly."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import re
import struct
import time
import zlib
from typing import Any

from ..config import get_settings
from ..http import get_client
from ..llm.client import LLMClient
from ..models import ParsedQuery, SearchHit
from ..net_guard import safe_get
from ..utils import normalize_url

log = logging.getLogger("wideseek.visual")

_MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB

_DATA_URL_RE = re.compile(r"^data:(image/[a-zA-Z0-9.+-]+);base64,(.+)$", re.S)


def _detect_mime(raw: bytes) -> str:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if raw.startswith(b"RIFF") and raw[8:12] == b"WEBP":
        return "image/webp"
    return "image/jpeg"


def _parse_dimensions(raw: bytes, mime: str) -> tuple[int | None, int | None]:
    try:
        if mime == "image/png" and len(raw) >= 24:
            w, h = struct.unpack(">II", raw[16:24])
            return int(w), int(h)
        if mime == "image/gif" and len(raw) >= 10:
            w, h = struct.unpack("<HH", raw[6:10])
            return int(w), int(h)
        if mime == "image/jpeg":
            i = 2
            n = len(raw)
            while i + 4 < n:
                if raw[i] != 0xFF:
                    break
                while i < n and raw[i] == 0xFF:
                    i += 1
                if i >= n:
                    break
                marker = raw[i]
                i += 1
                if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
                    continue
                if i + 2 > n:
                    break
                seg_len = struct.unpack(">H", raw[i : i + 2])[0]
                if marker in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB):
                    if i + 7 <= n:
                        h, w = struct.unpack(">HH", raw[i + 3 : i + 7])
                        return int(w), int(h)
                    break
                i += max(2, seg_len)
        if mime == "image/webp" and len(raw) >= 30:
            chunk = raw[12:16]
            if chunk == b"VP8X" and len(raw) >= 30:
                w = 1 + int.from_bytes(raw[24:27], "little")
                h = 1 + int.from_bytes(raw[27:30], "little")
                return w, h
            if chunk == b"VP8 " and len(raw) >= 30:
                w = struct.unpack("<H", raw[26:28])[0] & 0x3FFF
                h = struct.unpack("<H", raw[28:30])[0] & 0x3FFF
                return int(w), int(h)
    except Exception:
        log.debug("cannot parse webp dimensions", exc_info=True)
    return None, None


def _parse_png_text_chunks(raw: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return out
    pos = 8
    n = len(raw)
    while pos + 12 <= n:
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        ctype = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IEND":
            break
        if ctype == b"tEXt" and b"\x00" in data:
            k, v = data.split(b"\x00", 1)
            ks = k.decode("latin-1", "ignore").strip()
            vs = v.decode("utf-8", "ignore").strip()
            if ks and vs and len(out) < 12:
                out[ks] = vs[:300]
        elif ctype == b"zTXt" and b"\x00" in data:
            k, rest = data.split(b"\x00", 1)
            if len(rest) >= 2:
                try:
                    vs = zlib.decompress(rest[1:]).decode("utf-8", "ignore").strip()
                    ks = k.decode("latin-1", "ignore").strip()
                    if ks and vs and len(out) < 12:
                        out[ks] = vs[:300]
                except Exception:
                    log.debug("cannot decode an iTXt metadata chunk", exc_info=True)
        elif ctype == b"iTXt" and b"\x00" in data:
            parts = data.split(b"\x00", 5)
            if len(parts) >= 6:
                ks = parts[0].decode("utf-8", "ignore").strip()
                comp_flag = parts[1][:1]
                payload = parts[5]
                try:
                    if comp_flag == b"\x01":
                        payload = zlib.decompress(payload)
                    vs = payload.decode("utf-8", "ignore").strip()
                    if ks and vs and len(out) < 12:
                        out[ks] = vs[:300]
                except Exception:
                    log.debug("cannot decode a compressed text chunk", exc_info=True)
    return out


def _parse_xmp_metadata(raw: bytes) -> dict[str, str]:
    out: dict[str, str] = {}
    start = raw.find(b"<x:xmpmeta")
    if start < 0:
        start = raw.find(b"<rdf:RDF")
    if start < 0:
        return out
    end = raw.find(b"</x:xmpmeta>", start)
    if end < 0:
        end = raw.find(b"</rdf:RDF>", start)
    if end < 0 or end - start > 100_000:
        return out
    xmp = raw[start : end + 16].decode("utf-8", "ignore")
    for label, pattern in (
        ("title", r"<dc:title[^>]*>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"),
        ("description", r"<dc:description[^>]*>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"),
        ("creator", r"<dc:creator[^>]*>.*?<rdf:li[^>]*>([^<]+)</rdf:li>"),
        ("create_date", r'xmp:CreateDate=["\']([^"\']+)["\']|<xmp:CreateDate>([^<]+)</xmp:CreateDate>'),
        ("city", r'photoshop:City=["\']([^"\']+)["\']|<photoshop:City>([^<]+)</photoshop:City>'),
        ("country", r'photoshop:Country=["\']([^"\']+)["\']|<photoshop:Country>([^<]+)</photoshop:Country>'),
        ("source", r'photoshop:Source=["\']([^"\']+)["\']|<photoshop:Source>([^<]+)</photoshop:Source>'),
    ):
        m = re.search(pattern, xmp, re.S | re.I)
        if m:
            val = next((g for g in m.groups() if g), "").strip()
            if val:
                out[label] = val[:240]
    return out


def _parse_jpeg_exif(raw: bytes) -> dict[str, Any]:
    """Minimal zero-dependency EXIF/TIFF IFD reader (camera, timestamp, artist, GPS)."""
    out: dict[str, Any] = {}
    if not raw.startswith(b"\xff\xd8\xff"):
        return out
    pos = 2
    n = len(raw)
    exif_payload: bytes | None = None
    while pos + 4 < n:
        if raw[pos] != 0xFF:
            break
        marker = raw[pos + 1]
        if marker in (0xDA, 0xD9):
            break
        seg_len = struct.unpack(">H", raw[pos + 2 : pos + 4])[0]
        seg = raw[pos + 4 : pos + 2 + seg_len]
        if marker == 0xE1 and seg.startswith(b"Exif\x00\x00"):
            exif_payload = seg[6:]
            break
        pos += 2 + max(2, seg_len)
    if not exif_payload or len(exif_payload) < 16:
        return out

    endian = "<" if exif_payload[:2] == b"II" else (">" if exif_payload[:2] == b"MM" else "")
    if not endian:
        return out

    def _u16(off: int) -> int:
        return struct.unpack(endian + "H", exif_payload[off : off + 2])[0]

    def _u32(off: int) -> int:
        return struct.unpack(endian + "I", exif_payload[off : off + 4])[0]

    def _read_ascii(val_off: int, count: int) -> str:
        if count <= 4:
            b = exif_payload[val_off : val_off + count]
        else:
            ptr = _u32(val_off)
            if ptr + count > len(exif_payload):
                return ""
            b = exif_payload[ptr : ptr + count]
        return b.rstrip(b"\x00").decode("utf-8", "ignore").strip()

    def _read_rationals(val_off: int, count: int) -> list[float]:
        ptr = _u32(val_off)
        vals: list[float] = []
        for idx in range(count):
            off = ptr + idx * 8
            if off + 8 > len(exif_payload):
                break
            num, den = struct.unpack(endian + "II", exif_payload[off : off + 8])
            vals.append(num / den if den else 0.0)
        return vals

    def _scan_ifd(ifd_off: int, tag_map: dict[int, str]) -> dict[str, Any]:
        found: dict[str, Any] = {}
        if ifd_off <= 0 or ifd_off + 2 > len(exif_payload):
            return found
        cnt = _u16(ifd_off)
        for idx in range(min(cnt, 80)):
            e = ifd_off + 2 + idx * 12
            if e + 12 > len(exif_payload):
                break
            tag = _u16(e)
            typ = _u16(e + 2)
            count = _u32(e + 4)
            if tag in tag_map:
                name = tag_map[tag]
                if typ == 2:
                    s = _read_ascii(e + 8, count)
                    if s:
                        found[name] = s[:160]
                elif typ == 5 and count >= 1:
                    found[name] = _read_rationals(e + 8, count)
                elif typ in (3, 4) and count == 1:
                    found[name] = _u16(e + 8) if typ == 3 else _u32(e + 8)
        return found

    try:
        ifd0_off = _u32(4)
        ifd0 = _scan_ifd(
            ifd0_off,
            {
                0x010E: "description",
                0x010F: "camera_make",
                0x0110: "camera_model",
                0x0131: "software",
                0x0132: "datetime",
                0x013B: "artist",
                0x8298: "copyright",
                0x8769: "_exif_ifd",
                0x8825: "_gps_ifd",
            },
        )
        for k in ("description", "camera_make", "camera_model", "software", "datetime", "artist", "copyright"):
            if ifd0.get(k):
                out[k] = ifd0[k]
        if isinstance(ifd0.get("_exif_ifd"), int):
            sub = _scan_ifd(ifd0["_exif_ifd"], {0x9003: "datetime_original", 0x9286: "user_comment"})
            if sub.get("datetime_original"):
                out["datetime_original"] = sub["datetime_original"]
        if isinstance(ifd0.get("_gps_ifd"), int):
            gps = _scan_ifd(ifd0["_gps_ifd"], {1: "lat_ref", 2: "lat", 3: "lon_ref", 4: "lon"})
            lat_r, lon_r = gps.get("lat"), gps.get("lon")
            if isinstance(lat_r, list) and len(lat_r) == 3 and isinstance(lon_r, list) and len(lon_r) == 3:
                lat = lat_r[0] + lat_r[1] / 60.0 + lat_r[2] / 3600.0
                lon = lon_r[0] + lon_r[1] / 60.0 + lon_r[2] / 3600.0
                if str(gps.get("lat_ref", "")).upper().startswith("S"):
                    lat = -lat
                if str(gps.get("lon_ref", "")).upper().startswith("W"):
                    lon = -lon
                if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 and (lat != 0.0 or lon != 0.0):
                    out["gps"] = {"lat": round(lat, 6), "lon": round(lon, 6)}
    except Exception:
        log.debug("cannot parse EXIF GPS", exc_info=True)
    return out


def extract_image_metadata(raw: bytes, source_url: str | None = None) -> dict[str, Any]:
    """Extract forensic metadata (dimensions, format, EXIF, GPS, XMP, PNG chunks, SHA-256)."""
    mime = _detect_mime(raw)
    w, h = _parse_dimensions(raw, mime)
    meta: dict[str, Any] = {
        "mime": mime,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest()[:16],
    }
    if w and h:
        meta["width"] = w
        meta["height"] = h
    if source_url:
        meta["source_url"] = source_url
    exif = _parse_jpeg_exif(raw)
    if exif:
        meta["exif"] = exif
    xmp = _parse_xmp_metadata(raw)
    if xmp:
        meta["xmp"] = xmp
    png_txt = _parse_png_text_chunks(raw)
    if png_txt:
        meta["png_text"] = png_txt
    return meta


async def load_image_input(
    *,
    image_base64: str | None = None,
    image_url: str | None = None,
) -> tuple[str, bytes, dict[str, Any]]:
    """Resolve an image input (data URL / raw base64 / remote HTTP URL) into ``(data_url, raw_bytes, metadata)``."""
    raw: bytes | None = None
    mime = "image/jpeg"
    src_url: str | None = None

    if image_base64:
        s = image_base64.strip()
        m = _DATA_URL_RE.match(s)
        if m:
            mime = m.group(1).lower()
            b64_part = re.sub(r"\s+", "", m.group(2))
        else:
            b64_part = re.sub(r"\s+", "", s)
        try:
            raw = base64.b64decode(b64_part, validate=False)
        except Exception as e:
            raise ValueError(f"Invalid base64 image payload: {e}") from e
        if not raw or len(raw) < 32:
            raise ValueError("Image payload is empty or too small")
        if len(raw) > _MAX_IMAGE_BYTES:
            raise ValueError(f"Image exceeds max allowed size ({_MAX_IMAGE_BYTES // (1024 * 1024)} MB)")
        mime = _detect_mime(raw)
    elif image_url:
        src_url = image_url.strip()
        if not src_url.startswith(("http://", "https://")):
            raise ValueError("image_url must start with http:// or https://")
        client = await get_client()
        r = await safe_get(client, src_url, timeout=12.0)
        if r.status_code >= 400 or not r.content:
            raise ValueError(f"Failed to fetch image URL (HTTP {r.status_code})")
        raw = r.content[:_MAX_IMAGE_BYTES]
        ct = (r.headers.get("content-type") or "").split(";")[0].strip().lower()
        mime = ct if ct.startswith("image/") else _detect_mime(raw)
    else:
        raise ValueError("Provide either image_base64 or image_url")

    meta = extract_image_metadata(raw, source_url=src_url)
    data_url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
    return data_url, raw, meta


async def analyze_image_forensics(
    data_url: str,
    metadata: dict[str, Any],
    *,
    query: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Run multimodal Vision LLM forensic analysis to extract OCR, entities, clues & deep search queries."""
    s = get_settings()
    if not s.llm_configured:
        raise RuntimeError("Remote AI is not configured: set WIDESEEK_API_KEY and WIDESEEK_BASE_URL")

    meta_hints = []
    if metadata.get("exif"):
        meta_hints.append(f"EXIF: {metadata['exif']}")
    if metadata.get("xmp"):
        meta_hints.append(f"XMP: {metadata['xmp']}")
    if metadata.get("png_text"):
        meta_hints.append(f"PNG Metadata: {metadata['png_text']}")
    if metadata.get("source_url"):
        meta_hints.append(f"Source URL: {metadata['source_url']}")
    meta_block = ("\nEmbedded image metadata:\n" + "\n".join(meta_hints)) if meta_hints else ""
    focus_block = f"\nUser's specific question / focus: {query}" if query else ""

    prompt = (
        "You are an expert visual intelligence & OSINT forensic analyst for an AI search engine.\n"
        "Inspect this image with extreme attention to detail so we can uncover EVERY relevant piece of public "
        "information about it on the web (original source, identity, product model, location, event, creator, specs, news, related pages).\n"
        f"{meta_block}{focus_block}\n\n"
        "Return strict JSON only with these exact keys:\n"
        "{\n"
        '  "summary": "Concise 1-3 sentence factual description of what is shown in the image (reply in Chinese if user focus is Chinese or image text is Chinese, else English).",\n'
        '  "category": "one of: person|landmark|product|document|screenshot|artwork|nature|event|other",\n'
        '  "ocr_text": ["every readable text snippet, sign, logo, watermark, username, model code, URL, title verbatim"],\n'
        '  "entities": [{"name": "entity name", "type": "person|brand|product|place|org|work|other", "confidence": "high|medium|low"}],\n'
        '  "visual_clues": ["key visual markers: logos, architecture, uniforms, UI, era, geographic hints, camera/GPS cues"],\n'
        '  "search_queries": ["3 to 5 razor-sharp, high-precision web search queries (mix exact OCR/watermark/model-number queries and concise Chinese/English entity queries; NO long sentences!)"],\n'
        '  "image_query": "1 concise visual subject query (2-5 words) to find matching/related images"\n'
        "}"
    )

    ck = "vsearch:v1:" + hashlib.md5(f"{metadata.get('sha256')}:{query or ''}:{model or ''}".encode()).hexdigest()
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise multimodal visual search analyst. Output strict JSON only."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        },
    ]
    data = await LLMClient.get().chat_json(
        messages,
        cache_key=ck,
        model=model,
        temperature=0.0,
        timeout=35.0,
        max_tokens=900,
        enable_thinking=False,
    )
    if not isinstance(data, dict):
        # Fallback to metadata-driven queries if VLM failed to return strict JSON
        fallback_qs: list[str] = []
        for src in (metadata.get("xmp") or {}, metadata.get("png_text") or {}, metadata.get("exif") or {}):
            for k in ("title", "description", "creator", "artist"):
                if src.get(k):
                    fallback_qs.append(str(src[k])[:80])
        if query:
            fallback_qs.insert(0, query)
        return {
            "summary": "已提取图像基础元数据，未能解析视觉 JSON 特征。",
            "category": "other",
            "ocr_text": [],
            "entities": [],
            "visual_clues": [],
            "search_queries": list(dict.fromkeys(fallback_qs))[:3],
            "image_query": fallback_qs[0] if fallback_qs else "",
            "metadata": metadata,
        }

    ocr_text = [str(x).strip() for x in (data.get("ocr_text") or []) if str(x).strip()][:20]
    entities = [
        {
            "name": str(e.get("name") or "").strip(),
            "type": str(e.get("type") or "other").strip(),
            "confidence": str(e.get("confidence") or "medium").strip(),
        }
        for e in (data.get("entities") or [])
        if isinstance(e, dict) and str(e.get("name") or "").strip()
    ][:10]
    visual_clues = [str(x).strip() for x in (data.get("visual_clues") or []) if str(x).strip()][:12]
    search_queries = [str(x).strip() for x in (data.get("search_queries") or []) if str(x).strip()][:5]

    # Augment with GPS lookup if EXIF GPS coordinates are present
    gps = (metadata.get("exif") or {}).get("gps")
    if isinstance(gps, dict) and gps.get("lat") is not None and gps.get("lon") is not None:
        visual_clues.insert(0, f"EXIF GPS: {gps['lat']}, {gps['lon']}")

    return {
        "summary": str(data.get("summary") or "").strip(),
        "category": str(data.get("category") or "other").strip(),
        "ocr_text": ocr_text,
        "entities": entities,
        "visual_clues": visual_clues,
        "search_queries": search_queries,
        "image_query": str(data.get("image_query") or (search_queries[0] if search_queries else "")).strip(),
        "metadata": metadata,
    }


async def visual_deep_search(
    *,
    image_base64: str | None = None,
    image_url: str | None = None,
    query: str | None = None,
    num_results: int = 10,
    deep: bool = True,
    include_text: bool = False,
    model: str | None = None,
) -> dict[str, Any]:
    """End-to-end Photo -> Visual Forensics -> Multi-Angle Deep Web Search -> Canonical Dedup."""
    from .orchestrator import Orchestrator, SearchRequest
    from .quality import authority_profile, deduplicate_canonical, filter_irrelevant_hits

    t0 = time.time()
    timings: dict[str, int] = {}

    t_load = time.time()
    data_url, _raw, metadata = await load_image_input(image_base64=image_base64, image_url=image_url)
    timings["load_meta"] = int((time.time() - t_load) * 1000)

    t_vis = time.time()
    analysis = await analyze_image_forensics(data_url, metadata, query=query, model=model)
    timings["visual_forensics"] = int((time.time() - t_vis) * 1000)

    queries = list(analysis.get("search_queries") or [])
    if query and query.strip() and query.strip() not in queries:
        # Combine user's specific focus with top identified entity if short
        top_ent = (analysis.get("entities") or [{}])[0].get("name") or ""
        combined_q = f"{top_ent} {query.strip()}".strip() if top_ent and top_ent.lower() not in query.lower() else query.strip()
        queries.insert(0, combined_q)
    queries = list(dict.fromkeys(q for q in queries if len(q) >= 2))[:4]

    orch = Orchestrator.get()
    providers_used: list[str] = []
    all_raw_results: list[dict[str, Any]] = []
    total_candidates = 0
    total_deduped = 0
    total_filtered = 0

    t_ret = time.time()
    if queries:
        tasks = [
            orch.search(
                SearchRequest(
                    query=q,
                    num_results=max(6, min(num_results, 10)),
                    include_text=include_text,
                    include_media=True,
                    include_links=True,
                    mode="auto" if idx == 0 and deep else "fast",
                    livecrawl="fallback" if (deep and idx == 0) else "never",
                    skip_qu_llm=True,
                )
            )
            for idx, q in enumerate(queries)
        ]
        # Also run 1 targeted image-index search to locate exact visual matches / original galleries
        img_q = analysis.get("image_query")
        if img_q:
            tasks.append(
                orch.search(
                    SearchRequest(
                        query=img_q,
                        num_results=6,
                        category="image",
                        include_text=False,
                        include_media=True,
                        include_links=False,
                        mode="fast",
                        livecrawl="never",
                        skip_qu_llm=True,
                    )
                )
            )
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        for resp in responses:
            if isinstance(resp, BaseException):
                log.warning("visual sub-query failed: %s", resp)
                continue
            total_candidates += resp.total_candidates
            total_deduped += resp.deduped_count
            total_filtered += resp.filtered_noise_count
            for p in resp.providers_used:
                if p not in providers_used:
                    providers_used.append(p)
            all_raw_results.extend(resp.results)
    timings["retrieve"] = int((time.time() - t_ret) * 1000)

    # Cross-query canonical deduplication & authority sorting
    t_merge = time.time()
    by_norm: dict[str, SearchHit] = {}
    for r in all_raw_results:
        u = (r.get("url") or "").strip()
        nu = normalize_url(u)
        if not nu:
            continue
        if nu in by_norm:
            prev = by_norm[nu]
            prev.fused_score = max(prev.fused_score, float(r.get("score") or 0)) + 0.05
            prev.final_score = min(1.0, max(prev.final_score, float(r.get("score") or 0)) + 0.05)
            for s in r.get("sources") or []:
                if s not in prev.sources:
                    prev.sources.append(s)
            total_deduped += 1
            continue
        h = SearchHit(
            url=u,
            title=r.get("title") or "",
            snippet=r.get("snippet") or "",
            source=(r.get("sources") or ["visual"])[0],
            sources=list(r.get("sources") or []),
            score=float(r.get("score") or 0.5),
            fused_score=float(r.get("score") or 0.5),
            final_score=float(r.get("score") or 0.5),
            category=r.get("category"),
            author=r.get("author"),
            text=r.get("text"),
            highlights=r.get("highlights"),
            media=r.get("media"),
            links=r.get("links"),
            extra=dict(r.get("extra") or {}),
        )
        if r.get("published_date"):
            from ..utils import parse_date

            h.published_date = parse_date(str(r["published_date"])[:10])
        by_norm[nu] = h

    ent_names = [e["name"] for e in (analysis.get("entities") or []) if e.get("name")][:4]
    synth_q = " ".join(queries[:2]) if queries else (query or "")
    pq_synth = ParsedQuery(
        original=synth_q,
        search_query=queries[0] if queries else synth_q,
        neural_queries=queries,
        core_entities=ent_names,
    )

    merged_hits = list(by_norm.values())
    if merged_hits and synth_q:
        merged_hits, extra_filtered = filter_irrelevant_hits(merged_hits, pq_synth, strict=False)
        total_filtered += extra_filtered
    if len(merged_hits) >= 2:
        merged_hits, extra_dedup = deduplicate_canonical(merged_hits, pq_synth)
        total_deduped += extra_dedup

    # Enrich top results in deep mode if text requested or snippets sparse
    top_hits = merged_hits[:num_results]
    if deep and top_hits:
        need = [h for h in top_hits[:4] if not h.text]
        if need:
            await orch._enrich(need, timeout=3.5)

    final_results: list[dict[str, Any]] = []
    agg_images: list[dict[str, Any]] = []
    seen_imgs: set[str] = set()
    req_fmt = SearchRequest(
        query=pq_synth.search_query,
        num_results=num_results,
        include_text=include_text,
        highlights=True,
        include_media=True,
        include_links=True,
    )
    for h in top_hits:
        prof = authority_profile(h, pq_synth)
        h.extra.setdefault("authority_tier", prof.tier)
        h.extra.setdefault("authority_label", prof.label)
        h.extra.setdefault("authority_score", round(prof.score, 3))
        d = orch._to_dict(h, req_fmt, pq_synth)
        final_results.append(d)
        for im in ((h.media or {}).get("images") or [])[:3]:
            iu = normalize_url(im.get("url") or "")
            if iu and iu not in seen_imgs and len(agg_images) < 12:
                seen_imgs.add(iu)
                agg_images.append({**im, "source_title": h.title, "source_url": h.url})

    timings["merge_dedup"] = int((time.time() - t_merge) * 1000)
    return {
        "query": query or analysis.get("summary") or "",
        "visual_analysis": analysis,
        "results": final_results,
        "media": {"images": agg_images} if agg_images else {},
        "providers_used": providers_used,
        "total_candidates": total_candidates,
        "deduped_count": total_deduped,
        "filtered_noise_count": total_filtered,
        "latency_ms": int((time.time() - t0) * 1000),
        "timings": timings,
    }
