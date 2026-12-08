/* WideSeek v0.6 — Exa-Grade Agent Search, Playground & Visual Deep Search UI */
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const STORAGE_SESSIONS = "wideseek_sessions_v3";
const STORAGE_CLIENT_KEY = "wideseek_client_api_key";
const STORAGE_THEME = "wideseek_theme_v2";

const TOOL_LABELS = {
  web_search: { label: "精准检索" },
  read_webpage: { label: "深度阅读" },
  visual_search: { label: "以图深搜" },
  search_images: { label: "图片检索" },
  search_videos: { label: "视频检索" },
};

const MODE_HINTS = {
  auto: "智能意图路由 + 同源去重 + LLM 分级精准重排",
  deep: "多跳拆解 + 抓取原页追踪引用链 + 二跳深挖隐藏实体",
  fast: "极速智能路由 + 词法精准过滤 + 同源权威去重（<2s）",
  neural: "仅检索本地 Qdrant 向量 / BM25 索引",
};

const state = {
  view: "agent",
  sessions: [],
  activeSessionId: null,
  agentMode: "auto",
  chatImages: [], // [{ dataUrl, name }]
  abortCtrl: null,
  drillStack: [],
  // Playground state
  pgMode: "auto",
  pgTimeDays: "",
  pgOutTab: "visual",
  pgCodeLang: "python",
  pgLastResponse: null,
  // Visual studio state
  visImageDataUrl: null,
  visFileMeta: "",
  visOutTab: "visual",
  visLastResponse: null,
  // Lookup for citation hover popovers: turnPrefix -> sources[]
  turnSourcesMap: {},
};

/* ------------------------------------------------------------------ Theme & Auth */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const icon = $("themeIcon");
  if (!icon) return;
  if (theme === "dark") {
    icon.innerHTML = `<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>`;
  } else {
    icon.innerHTML = `<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>`;
  }
}

function initTheme() {
  const saved = localStorage.getItem(STORAGE_THEME) || "light";
  applyTheme(saved);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  const next = cur === "light" ? "dark" : "light";
  applyTheme(next);
  localStorage.setItem(STORAGE_THEME, next);
}

function getClientKey() {
  return (localStorage.getItem(STORAGE_CLIENT_KEY) || "").trim();
}

function apiHeaders(extra = {}) {
  const h = { "Content-Type": "application/json", ...extra };
  const k = getClientKey();
  if (k) h["Authorization"] = `Bearer ${k}`;
  return h;
}

function refreshKeyBadge() {
  const k = getClientKey();
  const badge = $("keyIndicator");
  if (k) {
    badge.textContent = `Key · ${k.slice(0, 6)}…`;
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");
  }
}

function domainOf(u) {
  try {
    return new URL(u).hostname.replace(/^www\./, "");
  } catch {
    return u || "";
  }
}

const _AVATAR_COLORS = ["#1f40ed", "#0f766e", "#4f46e5", "#0369a1", "#7c3aed", "#b45309", "#be123c", "#15803d"];
function domainAvatarHtml(dom) {
  const clean = (dom || "?").replace(/^www\./, "");
  let h = 0;
  for (let i = 0; i < clean.length; i++) h = (h * 31 + clean.charCodeAt(i)) >>> 0;
  const bg = _AVATAR_COLORS[h % _AVATAR_COLORS.length];
  const ch = (clean[0] || "?").toUpperCase();
  return `<span class="src-fav" style="background:${bg}" aria-hidden="true">${esc(ch)}</span>`;
}

window._cleanBrokenThumb = (imgEl) => {
  const btn = imgEl?.parentElement;
  const row = btn?.parentElement;
  const box = row?.closest(".asset-box");
  btn?.remove();
  if (row && !row.children.length) row.remove();
  if (box && !box.children.length) box.remove();
};

window._checkThumbLoaded = (imgEl) => {
  if (!imgEl || imgEl.naturalWidth < 28 || imgEl.naturalHeight < 28) {
    window._cleanBrokenThumb(imgEl);
  }
};

function copyText(text, btn) {
  if (!text) return;
  navigator.clipboard?.writeText(text).then(() => {
    if (!btn) return;
    const orig = btn.textContent;
    btn.textContent = "已复制 ✓";
    setTimeout(() => (btn.textContent = orig), 1400);
  }).catch(() => {});
}

/* ------------------------------------------------------------------ Image Helpers (Resize/Read) */
function readImageFileToDataUrl(file, maxDim = 1400) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("读取图片失败"));
    reader.onload = () => {
      const rawUrl = reader.result;
      // Preserve raw bytes directly for files under 1.2 MB so EXIF/PNG metadata stays intact!
      if (file.size <= 1.2 * 1024 * 1024) {
        resolve({ dataUrl: rawUrl, name: file.name || "image", size: file.size });
        return;
      }
      // Downscale very large multi-megabyte photos for fast transmission
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const w = Math.max(1, Math.round(img.width * scale));
        const h = Math.max(1, Math.round(img.height * scale));
        const canvas = document.createElement("canvas");
        canvas.width = w;
        canvas.height = h;
        canvas.getContext("2d").drawImage(img, 0, 0, w, h);
        resolve({
          dataUrl: canvas.toDataURL("image/jpeg", 0.88),
          name: file.name || "image.jpg",
          size: file.size,
          width: w,
          height: h,
        });
      };
      img.onerror = () => resolve({ dataUrl: rawUrl, name: file.name || "image", size: file.size });
      img.src = rawUrl;
    };
    reader.readAsDataURL(file);
  });
}

/* ------------------------------------------------------------------ Lightbox */
window.openLightbox = (imgUrl, caption = "", sourceUrl = "") => {
  $("lbImg").src = imgUrl;
  $("lbCaption").innerHTML =
    esc(caption) +
    (sourceUrl ? ` · <a href="${esc(sourceUrl)}" target="_blank" rel="noopener" style="color:#93c5fd">查看原网页 ↗</a>` : "");
  $("lightbox").classList.remove("hidden");
};

function closeLightbox() {
  $("lightbox").classList.add("hidden");
  $("lbImg").src = "";
}

/* ------------------------------------------------------------------ Citation Popover */
const popover = () => $("citePopover");

window.showCitePopover = (ev, turnPrefix, idx) => {
  const list = state.turnSourcesMap[turnPrefix] || [];
  const src = list[idx];
  if (!src) return;
  const pop = popover();
  const dom = domainOf(src.url);
  const auth = src.authority || (src.extra?.authority_label ? { tier: src.extra.authority_tier, label: src.extra.authority_label } : null);
  const snip = (src.highlights && src.highlights[0]) || src.snippet || "";
  pop.innerHTML = `
    <div class="cp-dom">
      <span class="src-num">${idx + 1}</span>
      <span>${esc(dom)}</span>
      ${auth?.label ? `<span class="auth-pill tier-${esc(auth.tier || "standard")}">${esc(auth.label)}</span>` : ""}
    </div>
    <div class="cp-title">${esc(src.title || src.url)}</div>
    ${snip ? `<div class="cp-snip">${esc(snip)}</div>` : ""}
  `;
  pop.classList.remove("hidden");
  const rect = ev.target.getBoundingClientRect();
  const left = Math.min(window.innerWidth - 326, Math.max(12, rect.left - 80));
  const top = rect.top > 160 ? rect.top - pop.offsetHeight - 8 : rect.bottom + 8;
  pop.style.left = `${left}px`;
  pop.style.top = `${Math.max(10, top)}px`;
};

window.hideCitePopover = () => {
  popover()?.classList.add("hidden");
};

window.focusSourceCard = (cardId, fallbackUrl) => {
  hideCitePopover();
  const el = document.getElementById(cardId);
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
    el.classList.add("highlight-flash");
    setTimeout(() => el.classList.remove("highlight-flash"), 1400);
  } else if (fallbackUrl) {
    window.open(fallbackUrl, "_blank", "noopener");
  }
};

/* ------------------------------------------------------------------ Markdown + Citation Renderer */
window._copyMdCode = (btn) => {
  const codeEl = btn.closest(".md-code-wrap")?.querySelector("code");
  if (codeEl) copyText(codeEl.textContent, btn);
};

function renderMarkdown(md, sources = [], turnDomPrefix = "") {
  if (!md) return "";
  if (turnDomPrefix && sources?.length) {
    state.turnSourcesMap[turnDomPrefix] = sources;
  }
  const codeBlocks = [];
  let text = String(md).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    const clean = code.replace(/\n$/, "");
    codeBlocks.push(
      `<div class="md-code-wrap"><div class="md-code-head"><span>${esc(lang || "code")}</span><button type="button" class="link-btn" onclick="window._copyMdCode(this)">复制</button></div><pre><code class="lang-${esc(lang)}">${esc(clean)}</code></pre></div>`
    );
    return `\x00CODE${idx}\x00`;
  });

  const lines = text.split("\n");
  const out = [];
  let i = 0;

  const inlineFmt = (s) => {
    let h = esc(s);
    h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
    h = h.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(
      /!\[([^\]]*)\]\((https?:\/\/[^\s)]+)\)/g,
      (_, alt, url) =>
        `<img class="md-img" src="${url}" alt="${alt}" loading="lazy" onclick="openLightbox('${url}', '${alt}')" onerror="this.remove()" />`
    );
    h = h.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
    if (sources && sources.length) {
      h = h.replace(/\[(\d{1,2})\]/g, (m, nStr) => {
        const n = Number(nStr);
        if (n >= 1 && n <= sources.length) {
          const targetId = `${turnDomPrefix}-src-${n - 1}`;
          const safeUrl = esc(sources[n - 1]?.url || "");
          return `<span class="cite" onmouseenter="showCitePopover(event,'${esc(turnDomPrefix)}',${n - 1})" onmouseleave="hideCitePopover()" onclick="focusSourceCard('${targetId}','${safeUrl}')">${n}</span>`;
        }
        return m;
      });
    }
    return h;
  };

  while (i < lines.length) {
    const line = lines[i];
    if (/^\x00CODE\d+\x00$/.test(line.trim())) {
      out.push(line.trim());
      i++;
      continue;
    }
    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const parseRow = (r) =>
        r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const headers = parseRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") {
        rows.push(parseRow(lines[i]));
        i++;
      }
      out.push(
        `<table><thead><tr>${headers.map((c) => `<th>${inlineFmt(c)}</th>`).join("")}</tr></thead><tbody>${rows
          .map((r) => `<tr>${r.map((c) => `<td>${inlineFmt(c)}</td>`).join("")}</tr>`)
          .join("")}</tbody></table>`
      );
      continue;
    }
    const hm = line.match(/^(#{1,3})\s+(.*)$/);
    if (hm) {
      out.push(`<h${hm[1].length}>${inlineFmt(hm[2])}</h${hm[1].length}>`);
      i++;
      continue;
    }
    if (/^\s*(?:[-*_]\s*){3,}$/.test(line)) {
      out.push("<hr />");
      i++;
      continue;
    }
    if (line.startsWith("> ")) {
      out.push(`<blockquote>${inlineFmt(line.slice(2))}</blockquote>`);
      i++;
      continue;
    }
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) {
        items.push(`<li>${inlineFmt(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) {
        items.push(`<li>${inlineFmt(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`);
        i++;
      }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    if (!line.trim()) {
      i++;
      continue;
    }
    out.push(`<p>${inlineFmt(line)}</p>`);
    i++;
  }

  return out.join("").replace(/\x00CODE(\d+)\x00/g, (_, idx) => codeBlocks[Number(idx)] || "");
}

/* ------------------------------------------------------------------ Shared Card Helpers */
function authorityBadgeHtml(item) {
  const auth = item.authority || (item.extra?.authority_label ? { tier: item.extra.authority_tier, label: item.extra.authority_label } : null);
  if (!auth?.label) return "";
  return `<span class="auth-pill tier-${esc(auth.tier || "standard")}">${esc(auth.label)}</span>`;
}

function dedupBadgeHtml(item) {
  const cnt = item.duplicate_count || item.extra?.duplicate_count || 0;
  if (!cnt) return "";
  const seen = item.also_seen_on || item.extra?.also_seen_on || [];
  const tip = seen.length ? `已折叠同源转载：${seen.join(", ")}` : `已合并 ${cnt} 条同源重复/转载`;
  return `<span class="dedup-pill" title="${esc(tip)}">已合并 ${cnt} 转载</span>`;
}

function renderForensicCardHtml(analysis, showHandoff = false) {
  if (!analysis) return "";
  const ents = analysis.entities || [];
  const ocr = analysis.ocr_text || [];
  const clues = analysis.visual_clues || [];
  const qs = analysis.search_queries || [];
  const meta = analysis.metadata || {};
  const metaItems = [];
  if (meta.width && meta.height) metaItems.push(`${meta.width}×${meta.height}`);
  if (meta.exif?.camera_model) metaItems.push(`设备: ${meta.exif.camera_model}`);
  if (meta.exif?.datetime_original || meta.exif?.datetime) metaItems.push(`拍摄: ${meta.exif.datetime_original || meta.exif.datetime}`);
  if (meta.exif?.gps) metaItems.push(`GPS: ${meta.exif.gps.lat}, ${meta.exif.gps.lon}`);
  if (meta.xmp?.city || meta.xmp?.country) metaItems.push(`地点: ${[meta.xmp.city, meta.xmp.country].filter(Boolean).join(", ")}`);

  return `<div class="forensic-card">
    <div class="forensic-head">
      <div class="forensic-title">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><circle cx="11" cy="11" r="7"/><path d="m21 21-4.3-4.3"/></svg>
        <span>视觉深度解析 · ${esc(analysis.category || "image")}</span>
      </div>
      ${showHandoff ? `<button type="button" class="btn-secondary btn-xs" onclick="handoffVisualToAgent()">交给 Agent 继续深挖 →</button>` : ""}
    </div>
    ${analysis.summary ? `<div class="forensic-summary">${esc(analysis.summary)}</div>` : ""}
    ${
      ents.length
        ? `<div class="forensic-row"><span class="forensic-label">识别实体</span>${ents
            .map((e) => `<span class="chip-entity">${esc(e.name)} <span style="opacity:.65;font-weight:400">${esc(e.type || "")}</span></span>`)
            .join("")}</div>`
        : ""
    }
    ${
      ocr.length
        ? `<div class="forensic-row"><span class="forensic-label">画面文字 OCR</span>${ocr
            .slice(0, 8)
            .map((t) => `<span class="chip-soft">${esc(t)}</span>`)
            .join("")}</div>`
        : ""
    }
    ${
      metaItems.length
        ? `<div class="forensic-row"><span class="forensic-label">文件元数据</span>${metaItems
            .map((m) => `<span class="chip-soft">${esc(m)}</span>`)
            .join("")}</div>`
        : ""
    }
    ${
      clues.length
        ? `<div class="forensic-row"><span class="forensic-label">视觉线索</span>${clues
            .slice(0, 6)
            .map((c) => `<span class="chip-soft">${esc(c)}</span>`)
            .join("")}</div>`
        : ""
    }
    ${
      qs.length
        ? `<div class="forensic-row"><span class="forensic-label">溯源检索词</span>${qs
            .map((q) => `<span class="chip-soft">「${esc(q)}」</span>`)
            .join("")}</div>`
        : ""
    }
  </div>`;
}

function renderAssetBoxHtml(media, citations) {
  const imgs = media?.images || [];
  const vids = media?.videos || [];
  const auds = media?.audios || [];
  const files = media?.files || [];
  const cites = citations || [];
  if (!imgs.length && !vids.length && !auds.length && !files.length && !cites.length) return "";

  const imgHtml = imgs.length
    ? `<div class="img-row">${imgs
        .slice(0, 8)
        .map((im) => {
          const cap = im.alt || im.source_title || "";
          return `<button type="button" class="img-thumb-btn" title="${esc(cap)}" onclick="openLightbox(${esc(JSON.stringify(im.url))}, ${esc(JSON.stringify(cap))}, ${esc(JSON.stringify(im.source_url || ""))})">
            <img class="img-thumb" src="${esc(im.thumb || im.url)}" referrerpolicy="no-referrer" onload="window._checkThumbLoaded(this)" onerror="window._cleanBrokenThumb(this)" />
          </button>`;
        })
        .join("")}</div>`
    : "";

  const pills = [
    ...vids.map((v) => `<a class="asset-pill" href="${esc(v.url)}" target="_blank" rel="noopener">▶ ${esc(v.title || v.platform || domainOf(v.url))}</a>`),
    ...auds.map((a) => `<a class="asset-pill" href="${esc(a.url)}" target="_blank" rel="noopener">♫ ${esc(a.title || domainOf(a.url))}</a>`),
    ...files.map((f) => `<a class="asset-pill" href="${esc(f.url)}" target="_blank" rel="noopener">PDF · ${esc(f.title || domainOf(f.url))}</a>`),
  ];

  const citeDetails = cites.length
    ? `<details class="dim"><summary style="cursor:pointer">提取的权威外链 (${cites.length})</summary><div class="pill-row" style="margin-top:6px">${cites
        .slice(0, 10)
        .map(
          (c) =>
            `<span class="asset-pill"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title || c.domain)}</a> <button type="button" class="drill-link" onclick="openDrilldown('${esc(
              c.url
            )}')">解析</button></span>`
        )
        .join("")}</div></details>`
    : "";

  return `<div class="asset-box">${imgHtml}${pills.length ? `<div class="pill-row">${pills.join("")}</div>` : ""}${citeDetails}</div>`;
}

function renderResultCardHtml(r, i, showFull = false) {
  const dom = domainOf(r.url);
  const hls = (r.highlights || []).filter(Boolean).map((h) => `<div class="res-hl">${esc(h)}</div>`).join("");
  const subList = (r.subpages || [])
    .map(
      (sp) =>
        `<div class="subpage-card">↳ <a href="${esc(sp.url)}" target="_blank" rel="noopener" style="font-weight:600">${esc(sp.title)}</a> <span class="dim">${esc((sp.text || "").slice(0, 150))}…</span></div>`
    )
    .join("");
  return `<article class="res-card">
    <div class="res-top">
      <div class="res-meta-left">
        <span class="res-rank">#${i + 1}</span>
        ${domainAvatarHtml(dom)}
        <span class="res-dom">${esc(dom)}</span>
        ${authorityBadgeHtml(r)}
        ${dedupBadgeHtml(r)}
        ${r.published_date ? `<span class="res-date">${esc(String(r.published_date).slice(0, 10))}</span>` : ""}
      </div>
      <div class="res-meta-right">
        ${r.extra?.llm_grade != null ? `<span class="badge-mini">grade ${r.extra.llm_grade}/3</span>` : ""}
        <span class="score-chip">${Number(r.score || 0).toFixed(2)}</span>
      </div>
    </div>
    <a class="res-title" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title || r.url)}</a>
    <div class="res-url">${esc(r.url)}</div>
    ${hls || (r.snippet ? `<div class="res-hl">${esc(r.snippet)}</div>` : "")}
    ${renderAssetBoxHtml(r.media, r.links?.citations)}
    ${subList}
    ${
      showFull && r.text
        ? `<details open><summary class="dim" style="cursor:pointer">提取正文 (${r.text.length.toLocaleString()} 字)</summary><div style="white-space:pre-wrap;font-size:12.8px;max-height:260px;overflow:auto;margin-top:6px;color:var(--text-soft)">${esc(
            r.text
          )}</div></details>`
        : ""
    }
    <div class="res-foot">
      <div class="res-badges">
        ${r.category ? `<span class="badge-mini">${esc(r.category)}</span>` : ""}
        ${(r.sources || []).slice(0, 4).map((s) => `<span class="badge-mini">${esc(s)}</span>`).join("")}
      </div>
      <div class="res-actions">
        <button type="button" class="btn-secondary btn-xs" onclick="openDrilldown(${esc(JSON.stringify(r.url))})">深度解析</button>
        <button type="button" class="btn-secondary btn-xs" onclick="runSimilarFromCard(${esc(JSON.stringify(r.url))})">找相似</button>
      </div>
    </div>
  </article>`;
}

/* ------------------------------------------------------------------ Sessions */
function loadSessions() {
  try {
    state.sessions = JSON.parse(localStorage.getItem(STORAGE_SESSIONS) || "[]");
  } catch {
    state.sessions = [];
  }
  if (!state.sessions.length) {
    createNewSession(false);
  } else {
    state.activeSessionId = state.sessions[0].id;
  }
  renderSessionList();
  renderActiveSession();
}

function saveSessions() {
  try {
    // Strip heavy base64 images from localStorage persistence to prevent quota errors
    const lite = state.sessions.slice(0, 24).map((s) => ({
      ...s,
      turns: (s.turns || []).map((t) => ({
        ...t,
        userImages: (t.userImages || []).filter((u) => !u.startsWith("data:") || u.length < 180000),
      })),
    }));
    localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(lite));
  } catch {}
}

function activeSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || state.sessions[0];
}

function createNewSession(renderNow = true) {
  const sess = { id: "s_" + Date.now().toString(36), title: "新研究对话", updatedAt: Date.now(), turns: [] };
  state.sessions.unshift(sess);
  state.activeSessionId = sess.id;
  saveSessions();
  if (renderNow) {
    switchView("agent");
    renderSessionList();
    renderActiveSession();
    $("agentInput").focus();
  }
}

window._delSess = (id, ev) => {
  ev.stopPropagation();
  state.sessions = state.sessions.filter((s) => s.id !== id);
  if (!state.sessions.length) createNewSession(false);
  if (state.activeSessionId === id) state.activeSessionId = state.sessions[0].id;
  saveSessions();
  renderSessionList();
  renderActiveSession();
};

function renderSessionList() {
  const box = $("sessionList");
  box.innerHTML = state.sessions
    .map(
      (s) => `<div class="session-item ${s.id === state.activeSessionId ? "active" : ""}" data-id="${esc(s.id)}">
        <span class="session-title">${esc(s.title)}</span>
        <button class="session-del" title="删除对话" onclick="window._delSess('${esc(s.id)}', event)">×</button>
      </div>`
    )
    .join("");
  box.querySelectorAll(".session-item").forEach((el) => {
    el.addEventListener("click", () => {
      state.activeSessionId = el.dataset.id;
      switchView("agent");
      renderSessionList();
      renderActiveSession();
    });
  });
}

/* ------------------------------------------------------------------ Agent Research Rendering */
function formatToolArg(name, args = {}) {
  if (name === "read_webpage") return args.url || "";
  if (name === "visual_search") return args.focus_query || args.image_url || "图片深度溯源";
  if (args.query) {
    const extra = [];
    if (args.mode && args.mode !== "fast") extra.push(args.mode);
    if (args.include_domains?.length) extra.push(`site:${args.include_domains.join(",")}`);
    if (args.time_range) extra.push(args.time_range);
    return `「${args.query}」` + (extra.length ? ` · ${extra.join(" · ")}` : "");
  }
  return JSON.stringify(args);
}

function renderTimelineHtml(steps = []) {
  return steps
    .map((st) => {
      const meta = TOOL_LABELS[st.name] || { label: st.name };
      const doneCls = st.done ? "done" : "";
      const right = st.done
        ? `<span class="trace-meta">${esc(st.summary || "完成")} · ${((st.ms || 0) / 1000).toFixed(1)}s</span>`
        : `<span class="spin" style="margin-left:auto"></span>`;
      return `<div class="trace-row ${doneCls}" id="${esc(st.domId || "")}">
        <span class="trace-dot"></span>
        <span class="trace-tool">${esc(meta.label)}</span>
        <span class="trace-arg" title="${esc(formatToolArg(st.name, st.args))}">${esc(formatToolArg(st.name, st.args))}</span>
        ${right}
      </div>`;
    })
    .join("");
}

function renderSourcesGridHtml(sources, turnPrefix) {
  if (!sources || !sources.length) return "";
  state.turnSourcesMap[turnPrefix] = sources;
  return `<div class="sources-section">
    <div class="sources-head">
      <span>权威来源依据 (${sources.length})</span>
      <span class="dim">悬停正文引用编号可快速预览</span>
    </div>
    <div class="sources-grid">${sources
      .map((r, idx) => {
        const dom = domainOf(r.url);
        return `<div class="src-card" id="${turnPrefix}-src-${idx}">
          <div>
            <div class="src-top">
              <span class="src-num">${idx + 1}</span>
              ${domainAvatarHtml(dom)}
              <span class="src-dom">${esc(dom)}</span>
            </div>
            <a class="src-title" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title || r.url)}</a>
          </div>
          <div class="src-foot">
            <div style="display:flex;gap:4px;flex-wrap:wrap">${authorityBadgeHtml(r)}${dedupBadgeHtml(r)}</div>
            <button type="button" class="drill-link" onclick="openDrilldown(${esc(JSON.stringify(r.url))})">解析</button>
          </div>
        </div>`;
      })
      .join("")}</div>
  </div>`;
}

window._copyTurnMd = (turnIdx, btn) => {
  const t = activeSession()?.turns?.[turnIdx];
  if (t) copyText(t.answer || "", btn);
};

window._copyTurnJson = (turnIdx, btn) => {
  const t = activeSession()?.turns?.[turnIdx];
  if (t) copyText(JSON.stringify({ query: t.user, answer: t.answer, sources: t.sources, visual_analysis: t.visualAnalysis }, null, 2), btn);
};

function renderActiveSession() {
  const sess = activeSession();
  const stream = $("chatStream");
  const view = $("agentView");
  if (!sess || !sess.turns.length) {
    view.classList.add("is-empty");
    $("agentHero").classList.remove("hidden");
    stream.innerHTML = "";
    return;
  }
  view.classList.remove("is-empty");
  $("agentHero").classList.add("hidden");
  stream.innerHTML = sess.turns
    .map((t, idx) => {
      const pfx = `t${idx}`;
      const hasSteps = (t.steps || []).length > 0;
      const imgsHtml = (t.userImages || []).length
        ? `<div class="turn-user-imgs">${t.userImages
            .map((im) => `<img class="turn-user-img" src="${esc(im)}" alt="上传照片" onclick="openLightbox(${esc(JSON.stringify(im))}, '用户上传照片')" />`)
            .join("")}</div>`
        : "";
      return `<article class="turn-block" id="${pfx}">
        <div class="turn-query">
          <h2 class="turn-query-text">${esc(t.user || "以图深搜")}</h2>
          ${imgsHtml}
        </div>
        ${
          hasSteps
            ? `<details class="research-trace">
                <summary><span>${esc(t.traceSummary || "已完成研究")}</span><span class="trace-chev">›</span></summary>
                <div class="trace-list">${renderTimelineHtml(t.steps)}</div>
              </details>`
            : ""
        }
        ${t.visualAnalysis ? renderForensicCardHtml(t.visualAnalysis, false) : ""}
        ${renderSourcesGridHtml(t.sources, pfx)}
        <div class="md-body">${renderMarkdown(t.answer, t.sources, pfx)}</div>
        ${renderAssetBoxHtml(t.media, t.citations)}
        <div class="turn-actions">
          <button type="button" class="act-btn" onclick="window._copyTurnMd(${idx}, this)">复制 Markdown</button>
          <button type="button" class="act-btn" onclick="window._copyTurnJson(${idx}, this)">复制证据 JSON</button>
        </div>
      </article>`;
    })
    .join("");
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;
}

/* ------------------------------------------------------------------ Chat Attachments */
function renderChatAttachments() {
  const strip = $("chatAttachPreview");
  if (!state.chatImages.length) {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  strip.classList.remove("hidden");
  strip.innerHTML = state.chatImages
    .map(
      (im, idx) => `<div class="attach-chip">
        <img src="${esc(im.dataUrl)}" alt="${esc(im.name)}" />
        <button type="button" class="attach-remove" title="移除" onclick="window._rmChatImg(${idx})">×</button>
      </div>`
    )
    .join("");
}

window._rmChatImg = (idx) => {
  state.chatImages.splice(idx, 1);
  renderChatAttachments();
};

async function addChatImageFiles(files) {
  for (const f of Array.from(files || [])) {
    if (!f.type.startsWith("image/") || state.chatImages.length >= 3) continue;
    try {
      const info = await readImageFileToDataUrl(f);
      state.chatImages.push(info);
    } catch {}
  }
  renderChatAttachments();
  $("agentInput").focus();
}

/* ------------------------------------------------------------------ Autonomous Agent Turn */
async function runAgentTurn(ev) {
  ev && ev.preventDefault();
  const q = $("agentInput").value.trim();
  const attached = state.chatImages.map((x) => x.dataUrl);
  if ((!q && !attached.length) || state.abortCtrl) return;

  const displayQ = q || "请深度识别这张照片并全网搜索全部相关信息";
  const sess = activeSession();
  if (!sess.turns.length) {
    sess.title = (attached.length ? "🖼 " : "") + displayQ.slice(0, 26);
    renderSessionList();
  }

  $("agentInput").value = "";
  autoGrowInput();
  state.chatImages = [];
  renderChatAttachments();
  $("agentView").classList.remove("is-empty");
  $("agentHero").classList.add("hidden");

  const messages = [];
  for (const prev of sess.turns.slice(-6)) {
    messages.push({ role: "user", content: prev.user });
    messages.push({ role: "assistant", content: prev.answer, sources: (prev.sources || []).slice(0, 8) });
  }
  messages.push({ role: "user", content: displayQ, ...(attached.length ? { images: attached } : {}) });

  const turnIdx = sess.turns.length;
  const pfx = `t${turnIdx}`;
  const turnObj = {
    user: displayQ,
    userImages: attached,
    answer: "",
    sources: [],
    media: {},
    citations: [],
    visualAnalysis: null,
    steps: [],
    traceSummary: "正在规划检索策略…",
  };
  sess.turns.push(turnObj);
  sess.updatedAt = Date.now();
  saveSessions();

  const imgsHtml = attached.length
    ? `<div class="turn-user-imgs">${attached
        .map((im) => `<img class="turn-user-img" src="${esc(im)}" alt="上传照片" onclick="openLightbox(${esc(JSON.stringify(im))}, '用户上传照片')" />`)
        .join("")}</div>`
    : "";

  const stream = $("chatStream");
  stream.insertAdjacentHTML(
    "beforeend",
    `<article class="turn-block" id="${pfx}">
      <div class="turn-query">
        <h2 class="turn-query-text">${esc(displayQ)}</h2>
        ${imgsHtml}
      </div>
      <details class="research-trace" open id="${pfx}-trace">
        <summary id="${pfx}-sum"><span class="spin"></span><span>正在分析意图并规划精准检索…</span><span class="trace-chev">›</span></summary>
        <div class="trace-list" id="${pfx}-tl"></div>
      </details>
      <div id="${pfx}-visual"></div>
      <div id="${pfx}-sources"></div>
      <div class="md-body" id="${pfx}-md"></div>
      <div id="${pfx}-assets"></div>
      <div class="turn-actions hidden" id="${pfx}-acts">
        <button type="button" class="act-btn" onclick="window._copyTurnMd(${turnIdx}, this)">复制 Markdown</button>
        <button type="button" class="act-btn" onclick="window._copyTurnJson(${turnIdx}, this)">复制证据 JSON</button>
      </div>
    </article>`
  );
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;

  const ctrl = new AbortController();
  state.abortCtrl = ctrl;
  $("sendBtn").disabled = true;
  $("stopBtn").classList.remove("hidden");

  const payload = {
    messages,
    mode: state.agentMode,
    model: $("agentModel").value || null,
    stream: true,
  };

  try {
    const r = await fetch("/agent/chat", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify(payload),
      signal: ctrl.signal,
    });
    if (!r.ok) {
      const errJson = await r.json().catch(() => ({}));
      throw new Error(errJson.detail || r.statusText);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let idx;
      while ((idx = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, idx);
        buf = buf.slice(idx + 2);
        for (const line of chunk.split("\n")) {
          if (!line.startsWith("data: ")) continue;
          handleAgentEvent(JSON.parse(line.slice(6)), turnObj, pfx);
        }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") {
      turnObj.answer += "\n\n*(已手动停止生成)*";
      turnObj.traceSummary = "已停止";
    } else {
      turnObj.answer = `请求失败：${e.message}`;
      turnObj.traceSummary = "执行出错";
    }
    $(`${pfx}-sum`).innerHTML = `<span>${esc(turnObj.traceSummary)}</span><span class="trace-chev">›</span>`;
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
  } finally {
    state.abortCtrl = null;
    $("sendBtn").disabled = false;
    $("stopBtn").classList.add("hidden");
    $(`${pfx}-acts`)?.classList.remove("hidden");
    const trEl = $(`${pfx}-trace`);
    if (trEl) {
      if (!turnObj.steps.length && !turnObj.sources.length) {
        trEl.classList.add("hidden");
      } else {
        trEl.open = false;
      }
    }
    saveSessions();
  }
}

function handleAgentEvent(ev, turnObj, pfx) {
  const sumEl = $(`${pfx}-sum`);
  const tlEl = $(`${pfx}-tl`);
  const sc = $("chatScroll");

  if (ev.type === "status") {
    sumEl.innerHTML = `<span class="spin"></span><span>${esc(ev.message)}</span><span class="trace-chev">›</span>`;
  } else if (ev.type === "visual_analysis") {
    turnObj.visualAnalysis = ev.analysis;
    $(`${pfx}-visual`).innerHTML = renderForensicCardHtml(ev.analysis, false);
    sc.scrollTop = sc.scrollHeight;
  } else if (ev.type === "step_start") {
    const calls = ev.calls || [];
    for (const c of calls) {
      const domId = `${pfx}-call-${c.id}`;
      const stObj = { id: c.id, domId, name: c.name, args: c.args || {}, done: false };
      turnObj.steps.push(stObj);
      const meta = TOOL_LABELS[c.name] || { label: c.name };
      tlEl.insertAdjacentHTML(
        "beforeend",
        `<div class="trace-row" id="${esc(domId)}">
          <span class="trace-dot"></span>
          <span class="trace-tool">${esc(meta.label)}</span>
          <span class="trace-arg" title="${esc(formatToolArg(c.name, c.args))}">${esc(formatToolArg(c.name, c.args))}</span>
          <span class="spin" style="margin-left:auto"></span>
        </div>`
      );
    }
    sumEl.innerHTML = `<span class="spin"></span><span>第 ${ev.step} 步 · 执行 ${calls.length} 项精准工具调用…</span><span class="trace-chev">›</span>`;
    sc.scrollTop = sc.scrollHeight;
  } else if (ev.type === "step_result") {
    const stObj = turnObj.steps.find((s) => s.id === ev.id);
    if (stObj) {
      stObj.done = true;
      stObj.summary = ev.summary;
      stObj.ms = ev.ms;
      stObj.deduped = ev.deduped || 0;
      stObj.filtered = ev.filtered || 0;
      const row = document.getElementById(stObj.domId);
      if (row) {
        row.classList.add("done");
        row.querySelector(".spin")?.remove();
        row.insertAdjacentHTML(
          "beforeend",
          `<span class="trace-meta">${esc(ev.summary || "完成")} · ${((ev.ms || 0) / 1000).toFixed(1)}s</span>`
        );
      }
    }
  } else if (ev.type === "sources") {
    turnObj.sources = ev.results || [];
    turnObj.media = ev.media || {};
    turnObj.citations = ev.citations || [];
    $(`${pfx}-sources`).innerHTML = renderSourcesGridHtml(turnObj.sources, pfx);
    $(`${pfx}-assets`).innerHTML = renderAssetBoxHtml(turnObj.media, turnObj.citations);
  } else if (ev.type === "token") {
    turnObj.answer += ev.text || "";
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
    sc.scrollTop = sc.scrollHeight;
  } else if (ev.type === "error") {
    turnObj.answer += `\n\n⚠️ ${ev.message}`;
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
  } else if (ev.type === "done") {
    const dedupSum = turnObj.steps.reduce((a, s) => a + (s.deduped || 0), 0);
    const filtSum = turnObj.steps.reduce((a, s) => a + (s.filtered || 0), 0);
    const bits = [];
    if (turnObj.steps.length) bits.push(`${turnObj.steps.length} 次检索/阅读`);
    bits.push(turnObj.sources.length ? `精选 ${turnObj.sources.length} 个权威源` : "直接回答");
    if (dedupSum) bits.push(`合并 ${dedupSum} 篇转载`);
    if (filtSum) bits.push(`过滤 ${filtSum} 条噪音`);
    bits.push(`${((ev.latency_ms || 0) / 1000).toFixed(1)}s`);
    turnObj.traceSummary = bits.join(" · ");
    sumEl.innerHTML = `<span>✓ ${esc(turnObj.traceSummary)}</span><span class="trace-chev">›</span>`;
  }
}

/* ------------------------------------------------------------------ Exa-Style Search Playground */
function parseDomainList(val) {
  const arr = (val || "")
    .split(/[,，\s]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  return arr.length ? arr : null;
}

function buildPlaygroundPayload() {
  const q = $("pgQuery").value.trim() || "vLLM PagedAttention architecture github";
  const showFull = $("pgFulltext").checked;
  const wantHl = $("pgHighlights").checked;
  const wantMedia = $("pgMedia").checked;
  const subpages = Number($("pgSubpages").value || 0);
  const cat = $("pgCategory").value || null;
  const inc = parseDomainList($("pgIncludeDomains").value);
  const exc = parseDomainList($("pgExcludeDomains").value);
  let startPublishedDate = null;
  if (state.pgTimeDays) {
    const d = new Date(Date.now() - Number(state.pgTimeDays) * 86400 * 1000);
    startPublishedDate = d.toISOString().slice(0, 10);
  }
  const body = {
    query: q,
    type: state.pgMode,
    numResults: Number($("pgNum").value || 8),
    dedupCanonical: $("pgDedup").checked,
    strictFilter: $("pgStrict").checked,
    contents: {
      highlights: wantHl ? { maxCharacters: 320 } : false,
      text: showFull ? { maxCharacters: 3000 } : false,
      media: wantMedia,
      links: wantMedia,
    },
    debug: true,
  };
  if (cat) body.category = cat;
  if (startPublishedDate) body.startPublishedDate = startPublishedDate;
  if (inc) body.includeDomains = inc;
  if (exc) body.excludeDomains = exc;
  if (subpages > 0) body.subpages = subpages;
  return body;
}

function updateLiveCodeSnippet() {
  const body = buildPlaygroundPayload();
  const origin = location.origin;
  const key = getClientKey() || "wsk_your_key";
  const cleanBody = { ...body };
  delete cleanBody.debug;

  if (state.pgCodeLang === "python") {
    $("pgCodeLangLabel").textContent = "Python · httpx";
    $("pgLiveCode").textContent = `import httpx

resp = httpx.post(
    "${origin}/v1/search",
    headers={"Authorization": "Bearer ${key}"},
    json=${JSON.stringify(cleanBody, null, 4)},
    timeout=30.0,
)
data = resp.json()
for r in data["results"]:
    print(r["title"], "->", r["url"], f"(score={r['score']})")`;
  } else if (state.pgCodeLang === "curl") {
    $("pgCodeLangLabel").textContent = "Shell · cURL";
    $("pgLiveCode").textContent = `curl -X POST "${origin}/v1/search" \\
  -H "Content-Type: application/json" \\
  -H "Authorization: Bearer ${key}" \\
  -d '${JSON.stringify(cleanBody, null, 2)}'`;
  } else {
    $("pgCodeLangLabel").textContent = "MCP JSON-RPC · wideseek_search";
    const mcpArgs = {
      query: cleanBody.query,
      mode: cleanBody.type,
      num_results: cleanBody.numResults,
      dedup_canonical: cleanBody.dedupCanonical,
      strict_filter: cleanBody.strictFilter,
      ...(cleanBody.category ? { category: cleanBody.category } : {}),
      ...(cleanBody.includeDomains ? { include_domains: cleanBody.includeDomains } : {}),
      ...(cleanBody.excludeDomains ? { exclude_domains: cleanBody.excludeDomains } : {}),
      ...(cleanBody.startPublishedDate ? { start_published_date: cleanBody.startPublishedDate } : {}),
      ...(cleanBody.contents?.text ? { include_text: true } : {}),
      ...(cleanBody.subpages ? { subpages: cleanBody.subpages } : {}),
    };
    $("pgLiveCode").textContent = JSON.stringify(
      {
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: { name: "wideseek_search", arguments: mcpArgs },
      },
      null,
      2
    );
  }
}

function setPlaygroundOutTab(tab) {
  state.pgOutTab = tab;
  document.querySelectorAll("#searchView .vsw-btn").forEach((b) => b.classList.toggle("active", b.dataset.out === tab));
  $("pgOutVisual").classList.toggle("hidden", tab !== "visual");
  $("pgOutJson").classList.toggle("hidden", tab !== "json");
  $("pgOutCode").classList.toggle("hidden", tab !== "code");
  if (tab === "code") updateLiveCodeSnippet();
}

async function runPlaygroundSearch(ev) {
  ev && ev.preventDefault();
  const q = $("pgQuery").value.trim();
  if (!q) return;
  const body = buildPlaygroundPayload();
  body.query = q;
  updateLiveCodeSnippet();

  $("pgGoBtn").disabled = true;
  $("pgMetrics").innerHTML = `<span class="spin"></span><span>正在按意图精准路由、同源去重并筛选高价值来源…</span>`;
  $("pgOutVisual").innerHTML = `<div class="empty-stage"><span class="spin"></span><p class="dim">正在执行 ${esc(body.type)} 模式检索…</p></div>`;

  try {
    const r = await fetch("/v1/search", { method: "POST", headers: apiHeaders(), body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.text()).slice(0, 300));
    const data = await r.json();
    state.pgLastResponse = data;
    renderPlaygroundResponse(data, Boolean(body.contents?.text));
  } catch (e) {
    $("pgMetrics").innerHTML = `<span style="color:var(--danger)">请求失败：${esc(e.message)}</span>`;
    $("pgOutVisual").innerHTML = `<div class="empty-stage"><h3>检索出错</h3><p class="dim">${esc(e.message)}</p></div>`;
  } finally {
    $("pgGoBtn").disabled = false;
  }
}

function renderPlaygroundResponse(data, showFull) {
  const results = data.results || [];
  const dedup = data.dedupedCount ?? data.deduped_count ?? 0;
  const noise = data.filteredNoiseCount ?? data.filtered_noise_count ?? 0;
  const cands = data.totalCandidates ?? data.total_candidates ?? results.length;
  const providers = data.providersUsed || data.providers_used || [];
  const deepTrace = data.deepTrace || data.deep_trace || [];

  $("pgMetrics").innerHTML = `
    <span class="metric-pill accent">精选 ${results.length} / 候选 ${cands}</span>
    ${dedup ? `<span class="metric-pill ok">合并 ${dedup} 篇同源转载</span>` : ""}
    ${noise ? `<span class="metric-pill">过滤 ${noise} 条噪音</span>` : ""}
    <span class="metric-pill">${data.latencyMs ?? data.latency_ms ?? 0} ms</span>
    ${providers.map((p) => `<span class="badge-mini">${esc(p)}</span>`).join("")}
  `;

  $("pgJsonCode").textContent = JSON.stringify(data, null, 2);

  const traceHtml = deepTrace.length
    ? `<details class="deep-trace-box" open>
        <summary>Deep 多跳检索轨迹 (${deepTrace.length} 阶段)</summary>
        <div class="deep-trace-steps">${deepTrace
          .map((s) => {
            if (s.stage === "decompose") return `<div>1. 查询拆解：${(s.queries || []).map((q) => `<code>${esc(q)}</code>`).join(" ")}</div>`;
            if (s.stage === "hop1") return `<div>2. Hop-1 召回 ${s.candidates} 条 → 精选 ${s.kept} 条 · 深度解析 ${s.enriched} 页</div>`;
            if (s.stage === "hop2") {
              const fqs = (s.followup_queries || []).map((q) => `<code>${esc(q)}</code>`).join(" ");
              const dls = (s.drilled_urls || []).length;
              return `<div>3. Hop-2 深度追踪：${fqs || "无额外查询"} ${dls ? `· 下钻 ${dls} 条一手引用链` : ""}</div>`;
            }
            if (s.stage === "finalize") return `<div>4. 交叉去重重排：返回 ${s.returned} 条 · 合并 ${s.deduped} 转载 · 过滤 ${s.filtered_noise} 噪音</div>`;
            return "";
          })
          .join("")}</div>
      </details>`
    : "";

  if (!results.length) {
    $("pgOutVisual").innerHTML = `${traceHtml}<div class="empty-stage">
      <h3>未命中符合严格相关度标准的来源</h3>
      <p class="dim">严格过滤已拦截低质/无关结果。你可以尝试切换 <b>Deep</b> 模式深度多跳检索，或换更精炼的实体词。</p>
    </div>`;
    return;
  }

  $("pgOutVisual").innerHTML = `${traceHtml}<div class="result-list">${results
    .map((r, i) => renderResultCardHtml(r, i, showFull))
    .join("")}</div>`;
}

window.runSimilarFromCard = async (url) => {
  switchView("search");
  $("pgMetrics").innerHTML = `<span class="spin"></span><span>正在查找与 ${esc(domainOf(url))} 主题相似的高质量页面…</span>`;
  try {
    const r = await fetch("/v1/find_similar", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({ url, numResults: 8 }),
    });
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();
    state.pgLastResponse = data;
    renderPlaygroundResponse({ ...data, totalCandidates: data.results?.length || 0 }, false);
  } catch (e) {
    $("pgMetrics").innerHTML = `<span style="color:var(--danger)">相似检索失败：${esc(e.message)}</span>`;
  }
};

/* ------------------------------------------------------------------ Visual / Photo Deep Search Studio */
async function setVisualFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  try {
    const info = await readImageFileToDataUrl(file);
    state.visImageDataUrl = info.dataUrl;
    state.visFileMeta = `${info.name} · ${(info.size / 1024).toFixed(0)} KB`;
    $("visPreviewImg").src = info.dataUrl;
    $("visFileMeta").textContent = state.visFileMeta;
    $("visDropPlaceholder").classList.add("hidden");
    $("visPreviewWrap").classList.remove("hidden");
    $("visImageUrl").value = "";
  } catch (e) {
    alert(e.message);
  }
}

function clearVisualImage(ev) {
  ev && ev.stopPropagation();
  state.visImageDataUrl = null;
  state.visFileMeta = "";
  $("visFileInput").value = "";
  $("visPreviewImg").src = "";
  $("visPreviewWrap").classList.add("hidden");
  $("visDropPlaceholder").classList.remove("hidden");
}

function setVisualOutTab(tab) {
  state.visOutTab = tab;
  document.querySelectorAll("#visViewSwitch .vsw-btn").forEach((b) => b.classList.toggle("active", b.dataset.visOut === tab));
  $("visOutVisual").classList.toggle("hidden", tab !== "visual");
  $("visOutJson").classList.toggle("hidden", tab !== "json");
}

async function runVisualSearch() {
  const imgUrl = $("visImageUrl").value.trim();
  if (!state.visImageDataUrl && !imgUrl) {
    alert("请先上传/粘贴一张照片，或输入公开图片 URL");
    return;
  }
  const focus = $("visQuery").value.trim() || null;
  const deep = $("visDeep").checked;
  const includeText = $("visFulltext").checked;

  $("visGoBtn").disabled = true;
  $("visMetrics").innerHTML = `<span class="spin"></span><span>正在提取 EXIF/OCR/视觉实体并发起全网多角度深搜…</span>`;
  $("visOutVisual").innerHTML = `<div class="empty-stage"><span class="spin"></span><h3>正在深度剖析照片并全网溯源…</h3><p class="dim">提取元数据 → 视觉识别文字/水印/实体 → 并发多角度权威检索 → 去重聚合</p></div>`;

  try {
    const r = await fetch("/v1/search/image", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({
        imageBase64: state.visImageDataUrl || null,
        imageUrl: state.visImageDataUrl ? null : imgUrl,
        query: focus,
        numResults: 10,
        deep,
        includeText,
        model: $("agentModel").value || null,
      }),
    });
    if (!r.ok) {
      const ej = await r.json().catch(() => ({}));
      throw new Error(ej.detail || r.statusText);
    }
    const data = await r.json();
    state.visLastResponse = data;
    renderVisualResponse(data, includeText);
  } catch (e) {
    $("visMetrics").innerHTML = `<span style="color:var(--danger)">以图深搜失败：${esc(e.message)}</span>`;
    $("visOutVisual").innerHTML = `<div class="empty-stage"><h3>检索失败</h3><p class="dim">${esc(e.message)}</p></div>`;
  } finally {
    $("visGoBtn").disabled = false;
  }
}

function renderVisualResponse(data, showFull) {
  const results = data.results || [];
  const dedup = data.deduped_count || 0;
  const noise = data.filtered_noise_count || 0;
  const providers = data.providers_used || [];

  $("visMetrics").innerHTML = `
    <span class="metric-pill accent">精选 ${results.length} 条权威情报</span>
    ${dedup ? `<span class="metric-pill ok">合并 ${dedup} 篇转载</span>` : ""}
    ${noise ? `<span class="metric-pill">过滤 ${noise} 条噪音</span>` : ""}
    <span class="metric-pill">${data.latency_ms || 0} ms</span>
    ${providers.map((p) => `<span class="badge-mini">${esc(p)}</span>`).join("")}
  `;
  $("visJsonCode").textContent = JSON.stringify(data, null, 2);

  const forensicHtml = renderForensicCardHtml(data.visual_analysis, true);
  const mediaHtml = renderAssetBoxHtml(data.media, []);
  const listHtml = results.length
    ? `<div class="result-list" style="margin-top:14px">${results.map((r, i) => renderResultCardHtml(r, i, showFull)).join("")}</div>`
    : `<div class="empty-stage"><h3>已解析图像线索，但未找到公开匹配网页</h3><p class="dim">你可以点击右上角「交给 Agent 继续深挖」做多步追查。</p></div>`;

  $("visOutVisual").innerHTML = `${forensicHtml}${mediaHtml ? `<div style="margin-top:12px">${mediaHtml}</div>` : ""}${listHtml}`;
}

window.handoffVisualToAgent = () => {
  const img = state.visImageDataUrl || $("visImageUrl").value.trim();
  const focus = $("visQuery").value.trim();
  switchView("agent");
  if (img) {
    state.chatImages = [{ dataUrl: img, name: "visual-search.jpg" }];
    renderChatAttachments();
  }
  $("agentInput").value = focus || "请结合这张照片的所有视觉线索、文字水印和元数据，帮我全面深挖并总结它的完整背景与一手权威出处。";
  runAgentTurn();
};

/* ------------------------------------------------------------------ Slide-Over Webpage Inspector */
window.openDrilldown = async (url, pushHistory = true) => {
  if (!url) return;
  if (pushHistory) state.drillStack.push(url);
  $("drillBackdrop").classList.remove("hidden");
  $("drillDrawer").classList.remove("hidden");
  $("ddBackBtn").classList.toggle("hidden", state.drillStack.length <= 1);
  const body = $("ddBody");
  body.innerHTML = `<div style="display:flex;align-items:center;gap:10px"><span class="spin"></span><div>正在深度抓取并解析原网页正文、大纲、图片附件与子页面…<br/><span class="dim">${esc(url)}</span></div></div>`;

  try {
    const r = await fetch("/drilldown", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({ url, maxSubpages: 4, summarize: true }),
    });
    if (!r.ok) {
      const j = await r.json().catch(() => ({}));
      throw new Error(j.detail || r.statusText);
    }
    renderDrilldownBody(await r.json());
  } catch (e) {
    body.innerHTML = `<div class="dd-section"><h4>解析失败</h4><div class="dim">${esc(e.message)}</div></div>`;
  }
};

function renderDrilldownBody(data) {
  const p = data.page || {};
  const subs = data.subpages || [];
  const media = p.media || {};
  const cites = p.links?.citations || [];
  const outline = p.outline || [];

  const outlineHtml = outline.length
    ? outline.map((o) => `<div class="outline-item outline-l${o.level || 1}">H${o.level || 1} · ${esc(o.title)}</div>`).join("")
    : `<div class="dim">未检测到标题大纲</div>`;

  const subHtml = subs.length
    ? subs
        .map(
          (sp) => `<div class="subpage-card">
          <div style="display:flex;justify-content:space-between;gap:8px;align-items:flex-start">
            <a href="${esc(sp.url)}" target="_blank" rel="noopener" style="font-weight:600">${esc(sp.title)}</a>
            <button type="button" class="drill-link" onclick="openDrilldown(${esc(JSON.stringify(sp.url))})">继续解析 →</button>
          </div>
          <div class="dim" style="margin:2px 0">${esc(sp.url)}</div>
          <div style="font-size:12.6px;color:var(--text-soft)">${esc(sp.snippet || "")}</div>
        </div>`
        )
        .join("")
    : `<div class="dim">暂无站内子页面</div>`;

  const citeHtml = cites.length
    ? `<div class="pill-row">${cites
        .map(
          (c) =>
            `<span class="asset-pill"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title || c.domain)}</a> <button type="button" class="drill-link" onclick="openDrilldown(${esc(
              JSON.stringify(c.url)
            )})">解析</button></span>`
        )
        .join("")}</div>`
    : `<div class="dim">未发现外部引用链接</div>`;

  $("ddBody").innerHTML = `
    <div class="dd-section">
      <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start">
        <div style="min-width:0">
          <div class="dim">${esc(p.site_name || domainOf(p.url))} ${p.published_date ? `· ${esc(p.published_date)}` : ""} · ${data.latency_ms}ms</div>
          <h3 style="margin:5px 0 4px;font-size:16px">${esc(p.title || p.url)}</h3>
          <a href="${esc(p.url)}" target="_blank" rel="noopener" class="dim" style="word-break:break-all">${esc(p.url)} ↗</a>
        </div>
        <button type="button" class="btn-primary btn-xs" onclick="askAgentAboutUrl(${esc(JSON.stringify(p.url))})">在对话中追问</button>
      </div>
    </div>
    ${data.summary ? `<div class="dd-section"><h4>AI 深度解读</h4><div class="md-body">${renderMarkdown(data.summary)}</div></div>` : ""}
    ${renderAssetBoxHtml(media, [])}
    <div class="dd-section"><h4>页面结构大纲 (${outline.length})</h4>${outlineHtml}</div>
    <div class="dd-section"><h4>关联子页面 (${subs.length})</h4>${subHtml}</div>
    <div class="dd-section"><h4>外部引用链接 (${cites.length})</h4>${citeHtml}</div>
    <div class="dd-section">
      <h4>提取正文 (${(p.text || "").length.toLocaleString()} 字)</h4>
      <div style="white-space:pre-wrap;font-size:12.8px;max-height:320px;overflow:auto;color:var(--text-soft)">${esc(p.text || "")}</div>
    </div>
  `;
}

window.askAgentAboutUrl = (url) => {
  closeDrilldown();
  switchView("agent");
  $("agentInput").value = `请深度阅读并分析这个网页的核心内容与关键数据：${url}`;
  runAgentTurn();
};

function closeDrilldown() {
  state.drillStack = [];
  $("drillBackdrop").classList.add("hidden");
  $("drillDrawer").classList.add("hidden");
}

/* ------------------------------------------------------------------ Metadata & Developer Snippets */
async function initMetadata() {
  try {
    const [rm, rp] = await Promise.all([fetch("/models"), fetch("/providers")]);
    const provCnt = rp.ok ? ((await rp.json()) || []).length : 0;
    if (rm.ok) {
      const mj = await rm.json();
      if (mj.configured) {
        const active = mj.active_model || mj.models?.[0]?.id || "Ready";
        const shortModel = active.length > 22 ? active.slice(0, 20) + "…" : active;
        $("enginePillText").textContent = `${shortModel} · ${provCnt} 源`;
        $("enginePill").title = `模型: ${active} · ${provCnt} 个按意图智能路由的检索源`;
        $("statusDot").classList.remove("warn");
        const models = mj.models || [];
        if (models.length > 1) {
          const sel = $("agentModel");
          sel.innerHTML = models
            .map((m) => `<option value="${esc(m.id)}" ${m.id === active ? "selected" : ""}>${esc(m.display_name || m.id)}</option>`)
            .join("");
          sel.classList.remove("hidden");
        }
      } else {
        $("enginePillText").textContent = `仅检索 · ${provCnt} 源`;
        $("statusDot").classList.add("warn");
      }
    }
  } catch {
    $("enginePillText").textContent = "离线";
    $("statusDot").classList.add("warn");
  }

  const origin = location.origin;
  $("mcpSnippet").textContent = `{
  "mcpServers": {
    "wideseek": {
      "url": "${origin}/mcp",
      "headers": { "Authorization": "Bearer wsk_your_key" }
    }
  }
}
// 核心工具: wideseek_search (auto/fast/deep) · wideseek_visual_search · wideseek_read_webpage · wideseek_drilldown`;

  $("openaiSnippet").textContent = `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="wsk_your_key")
resp = client.chat.completions.create(
    model="wideseek-agent",
    messages=[{"role": "user", "content": "对比 vLLM 与 SGLang 架构差异，只引用一手官方文档与论文"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`;

  $("curlSnippet").textContent = `# 1) Agent 精准搜索（智能路由 + 同源去重只留权威 + 严格噪音过滤）
curl -X POST "${origin}/v1/search" \\
  -H "Content-Type: application/json" \\
  -d '{"query": "Python 3.13 free-threaded GIL", "type": "deep", "numResults": 8, "dedupCanonical": true, "strictFilter": true}'

# 2) 以图深搜（EXIF/OCR/视觉实体 + 全网多角度权威溯源）
curl -X POST "${origin}/v1/search/image" \\
  -H "Content-Type: application/json" \\
  -d '{"imageUrl": "https://example.com/photo.jpg", "deep": true, "numResults": 8}'`;
}

/* ------------------------------------------------------------------ Navigation & Bootstrap */
function switchView(view) {
  if (!["agent", "search", "visual"].includes(view)) view = "agent";
  state.view = view;
  $("agentView").classList.toggle("hidden", view !== "agent");
  $("searchView").classList.toggle("hidden", view !== "search");
  $("visualView").classList.toggle("hidden", view !== "visual");

  document.querySelectorAll(".mode-tab").forEach((btn) => {
    const active = btn.dataset.view === view;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", String(active));
  });

  // Auto-hide conversation history sidebar in Search Playground & Visual Studio for full Exa split space
  const sb = $("sidebar");
  $("toggleSbBtn").style.visibility = view === "agent" ? "visible" : "hidden";
  if (view !== "agent") {
    sb.classList.add("collapsed");
  } else if (window.innerWidth > 820) {
    sb.classList.remove("collapsed");
  }

  if (view === "search") updateLiveCodeSnippet();
  try {
    history.replaceState(null, "", `#${view}`);
  } catch {}
}

function autoGrowInput() {
  const el = $("agentInput");
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 170) + "px";
}

function openDevModal() {
  $("clientKeyInput").value = getClientKey();
  $("devModal").classList.remove("hidden");
}

function closeDevModal() {
  $("devModal").classList.add("hidden");
}

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  if (window.innerWidth <= 820) $("sidebar").classList.add("collapsed");
  refreshKeyBadge();
  loadSessions();
  initMetadata();
  updateLiveCodeSnippet();

  const initialHash = location.hash.replace("#", "");
  if (["agent", "search", "visual"].includes(initialHash)) {
    switchView(initialHash);
  }

  // Top navigation
  document.querySelectorAll(".mode-tab").forEach((btn) => {
    btn.addEventListener("click", () => switchView(btn.dataset.view));
  });
  $("brandLink").addEventListener("click", (e) => {
    e.preventDefault();
    switchView("agent");
  });
  $("toggleSbBtn").addEventListener("click", () => $("sidebar").classList.toggle("collapsed"));
  $("themeToggleBtn").addEventListener("click", toggleTheme);
  $("newChatBtn").addEventListener("click", () => createNewSession(true));

  // Agent composer & multimodal attachments
  $("agentForm").addEventListener("submit", runAgentTurn);
  $("agentInput").addEventListener("input", autoGrowInput);
  $("agentInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      runAgentTurn();
    }
  });
  $("stopBtn").addEventListener("click", () => state.abortCtrl && state.abortCtrl.abort());
  $("chatAttachBtn").addEventListener("click", () => $("chatImageInput").click());
  $("chatImageInput").addEventListener("change", (e) => {
    addChatImageFiles(e.target.files);
    e.target.value = "";
  });

  // Drag & drop photo onto chat composer
  const compBox = document.querySelector(".composer-box");
  ["dragenter", "dragover"].forEach((evName) => {
    compBox?.addEventListener(evName, (e) => {
      e.preventDefault();
      compBox.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evName) => {
    compBox?.addEventListener(evName, (e) => {
      e.preventDefault();
      compBox.classList.remove("drag-over");
      if (evName === "drop" && e.dataTransfer?.files?.length) {
        addChatImageFiles(e.dataTransfer.files);
      }
    });
  });

  // Global clipboard image paste (works seamlessly in Agent Chat AND Visual Studio!)
  document.addEventListener("paste", (e) => {
    const items = Array.from(e.clipboardData?.items || []);
    const imgFiles = items.filter((it) => it.type.startsWith("image/")).map((it) => it.getAsFile()).filter(Boolean);
    if (!imgFiles.length) return;
    if (state.view === "visual") {
      setVisualFile(imgFiles[0]);
    } else if (state.view === "agent") {
      addChatImageFiles(imgFiles);
    }
  });

  // Agent search depth selector
  document.querySelectorAll(".seg-mini-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.agentMode = btn.dataset.agentMode || "auto";
      document.querySelectorAll(".seg-mini-btn").forEach((b) => b.classList.toggle("active", b === btn));
    });
  });

  // Starter cards
  document.querySelectorAll(".starter-card[data-q]").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("agentInput").value = btn.dataset.q || "";
      runAgentTurn();
    });
  });
  $("starterVisualBtn")?.addEventListener("click", () => switchView("visual"));

  // Search Playground controls
  $("pgForm").addEventListener("submit", runPlaygroundSearch);
  document.querySelectorAll("#pgModeGroup .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pgMode = btn.dataset.val;
      document.querySelectorAll("#pgModeGroup .seg-btn").forEach((b) => b.classList.toggle("active", b === btn));
      $("pgModeHint").textContent = MODE_HINTS[state.pgMode] || "";
      updateLiveCodeSnippet();
    });
  });
  $("pgNum").addEventListener("input", () => {
    $("pgNumVal").textContent = $("pgNum").value;
    updateLiveCodeSnippet();
  });
  document.querySelectorAll("#pgTimeGroup .pill-opt").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pgTimeDays = btn.dataset.days || "";
      document.querySelectorAll("#pgTimeGroup .pill-opt").forEach((b) => b.classList.toggle("active", b === btn));
      updateLiveCodeSnippet();
    });
  });
  ["pgQuery", "pgDedup", "pgStrict", "pgCategory", "pgIncludeDomains", "pgExcludeDomains", "pgHighlights", "pgFulltext", "pgMedia", "pgSubpages"].forEach((id) => {
    $(id)?.addEventListener("input", updateLiveCodeSnippet);
    $(id)?.addEventListener("change", updateLiveCodeSnippet);
  });
  $("pgResetBtn").addEventListener("click", () => {
    state.pgMode = "auto";
    state.pgTimeDays = "";
    document.querySelectorAll("#pgModeGroup .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.val === "auto"));
    $("pgModeHint").textContent = MODE_HINTS.auto;
    document.querySelectorAll("#pgTimeGroup .pill-opt").forEach((b) => b.classList.toggle("active", !b.dataset.days));
    $("pgNum").value = "8";
    $("pgNumVal").textContent = "8";
    $("pgDedup").checked = true;
    $("pgStrict").checked = true;
    $("pgCategory").value = "";
    $("pgIncludeDomains").value = "";
    $("pgExcludeDomains").value = "";
    $("pgHighlights").checked = true;
    $("pgFulltext").checked = false;
    $("pgMedia").checked = true;
    $("pgSubpages").value = "0";
    updateLiveCodeSnippet();
  });
  document.querySelectorAll("#searchView .vsw-btn").forEach((btn) => {
    btn.addEventListener("click", () => setPlaygroundOutTab(btn.dataset.out));
  });
  document.querySelectorAll("#pgCodeLangTabs .clang-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.pgCodeLang = btn.dataset.lang;
      document.querySelectorAll("#pgCodeLangTabs .clang-btn").forEach((b) => b.classList.toggle("active", b === btn));
      updateLiveCodeSnippet();
    });
  });
  $("pgCopyJsonBtn").addEventListener("click", (e) => copyText($("pgJsonCode").textContent, e.target));
  $("pgCopyCodeBtn").addEventListener("click", (e) => copyText($("pgLiveCode").textContent, e.target));
  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("pgQuery").value = btn.dataset.q || "";
      if (btn.dataset.mode) {
        state.pgMode = btn.dataset.mode;
        document.querySelectorAll("#pgModeGroup .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.val === state.pgMode));
        $("pgModeHint").textContent = MODE_HINTS[state.pgMode] || "";
      }
      setPlaygroundOutTab("visual");
      runPlaygroundSearch();
    });
  });

  // Visual Studio controls
  const dz = $("visDropzone");
  dz.addEventListener("click", () => $("visFileInput").click());
  $("visFileInput").addEventListener("change", (e) => {
    if (e.target.files?.[0]) setVisualFile(e.target.files[0]);
  });
  ["dragenter", "dragover"].forEach((evName) => {
    dz.addEventListener(evName, (e) => {
      e.preventDefault();
      dz.classList.add("drag-over");
    });
  });
  ["dragleave", "drop"].forEach((evName) => {
    dz.addEventListener(evName, (e) => {
      e.preventDefault();
      dz.classList.remove("drag-over");
      if (evName === "drop" && e.dataTransfer?.files?.[0]) setVisualFile(e.dataTransfer.files[0]);
    });
  });
  $("visClearBtn").addEventListener("click", clearVisualImage);
  $("visGoBtn").addEventListener("click", runVisualSearch);
  document.querySelectorAll("#visViewSwitch .vsw-btn").forEach((btn) => {
    btn.addEventListener("click", () => setVisualOutTab(btn.dataset.visOut));
  });
  $("visCopyJsonBtn").addEventListener("click", (e) => copyText($("visJsonCode").textContent, e.target));

  // Drawer, Lightbox, Dev Modal
  $("ddCloseBtn").addEventListener("click", closeDrilldown);
  $("drillBackdrop").addEventListener("click", closeDrilldown);
  $("ddBackBtn").addEventListener("click", () => {
    if (state.drillStack.length > 1) {
      state.drillStack.pop();
      openDrilldown(state.drillStack[state.drillStack.length - 1], false);
    }
  });
  $("lbClose").addEventListener("click", closeLightbox);
  $("lightbox").addEventListener("click", (e) => {
    if (e.target === $("lightbox")) closeLightbox();
  });
  $("openDevTopBtn").addEventListener("click", openDevModal);
  $("closeDevBtn").addEventListener("click", closeDevModal);
  $("devModal").addEventListener("click", (e) => {
    if (e.target === $("devModal")) closeDevModal();
  });
  $("saveKeyBtn").addEventListener("click", () => {
    const val = $("clientKeyInput").value.trim();
    if (val) localStorage.setItem(STORAGE_CLIENT_KEY, val);
    else localStorage.removeItem(STORAGE_CLIENT_KEY);
    refreshKeyBadge();
    updateLiveCodeSnippet();
    closeDevModal();
  });
  document.querySelectorAll(".btn-copy").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = $(btn.dataset.copy);
      if (target) copyText(target.textContent, btn);
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      hideCitePopover();
      closeLightbox();
      closeDrilldown();
      closeDevModal();
    }
  });
});
