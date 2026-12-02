/* WideSeek v0.5 — Autonomous Tool-Calling Search Agent UI (zero build step) */
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const STORAGE_SESSIONS = "wideseek_sessions_v2";
const STORAGE_CLIENT_KEY = "wideseek_client_api_key";
const STORAGE_THEME = "wideseek_theme";

const TOOL_LABELS = {
  web_search: { icon: "🔍", label: "全网检索" },
  read_webpage: { icon: "📖", label: "阅读网页" },
  search_images: { icon: "🖼", label: "图片检索" },
  search_videos: { icon: "🎬", label: "视频检索" },
};

let state = {
  sessions: [],
  activeSessionId: null,
  abortCtrl: null,
  drillStack: [],
};

/* ------------------------------------------------------------------ Theme & Auth */
function initTheme() {
  const saved = localStorage.getItem(STORAGE_THEME) || "dark";
  document.documentElement.setAttribute("data-theme", saved);
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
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
    badge.textContent = `Key · ${k.slice(0, 7)}…`;
    badge.classList.remove("hidden");
  } else {
    badge.classList.add("hidden");
  }
}

/* ------------------------------------------------------------------ Lightbox */
window.openLightbox = (imgUrl, caption = "", sourceUrl = "") => {
  $("lbImg").src = imgUrl;
  $("lbCaption").innerHTML =
    esc(caption) +
    (sourceUrl ? ` · <a href="${esc(sourceUrl)}" target="_blank" rel="noopener">查看原网页 ↗</a>` : "");
  $("lightbox").classList.remove("hidden");
};

function closeLightbox() {
  $("lightbox").classList.add("hidden");
  $("lbImg").src = "";
}

/* ------------------------------------------------------------------ Markdown + Citation Renderer */
function renderMarkdown(md, sources = [], turnDomPrefix = "") {
  if (!md) return "";
  const codeBlocks = [];
  let text = String(md).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(`<pre><code class="lang-${esc(lang)}">${esc(code.replace(/\n$/, ""))}</code></pre>`);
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
          const sTitle = esc(sources[n - 1]?.title || sources[n - 1]?.url || "");
          return `<span class="cite" title="${sTitle}" onclick="focusSourceCard('${targetId}', '${esc(sources[n - 1]?.url || "")}')">${n}</span>`;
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
        r
          .trim()
          .replace(/^\||\|$/g, "")
          .split("|")
          .map((c) => c.trim());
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

window.focusSourceCard = (cardId, fallbackUrl) => {
  const el = document.getElementById(cardId);
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "nearest", inline: "center" });
    el.classList.add("highlight-flash");
    setTimeout(() => el.classList.remove("highlight-flash"), 1500);
  } else if (fallbackUrl) {
    window.open(fallbackUrl, "_blank", "noopener");
  }
};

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
    localStorage.setItem(STORAGE_SESSIONS, JSON.stringify(state.sessions.slice(0, 30)));
  } catch {}
}

function activeSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || state.sessions[0];
}

function createNewSession(renderNow = true) {
  const sess = { id: "s_" + Date.now().toString(36), title: "新探索对话", updatedAt: Date.now(), turns: [] };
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

function deleteSession(id, ev) {
  ev.stopPropagation();
  state.sessions = state.sessions.filter((s) => s.id !== id);
  if (!state.sessions.length) createNewSession(false);
  if (state.activeSessionId === id) state.activeSessionId = state.sessions[0].id;
  saveSessions();
  renderSessionList();
  renderActiveSession();
}
window._delSess = deleteSession;

function renderSessionList() {
  const box = $("sessionList");
  box.innerHTML = state.sessions
    .map(
      (s) => `<div class="session-item ${s.id === state.activeSessionId ? "active" : ""}" data-id="${esc(s.id)}">
        <span class="session-title">${esc(s.title)}</span>
        <button class="session-del" title="删除会话" onclick="window._delSess('${esc(s.id)}', event)">×</button>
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

/* ------------------------------------------------------------------ Render Components */
function domainOf(u) {
  try {
    return new URL(u).hostname.replace(/^www\./, "");
  } catch {
    return u || "";
  }
}

function formatToolArg(name, args = {}) {
  if (name === "read_webpage") return args.url || "";
  if (args.query) {
    const extra = [];
    if (args.include_domains?.length) extra.push(`site:${args.include_domains.join(",")}`);
    if (args.time_range) extra.push(args.time_range);
    return `「${args.query}」` + (extra.length ? ` · ${extra.join(" · ")}` : "");
  }
  return JSON.stringify(args);
}

function renderTimelineHtml(steps = []) {
  if (!steps.length) return "";
  return steps
    .map((st) => {
      const meta = TOOL_LABELS[st.name] || { icon: "⚡", label: st.name };
      const doneCls = st.done ? "done" : "";
      const right = st.done
        ? `<span class="tool-meta">${esc(st.summary || "完成")} · ${((st.ms || 0) / 1000).toFixed(1)}s</span>`
        : `<span class="spin" style="margin-left:auto"></span>`;
      return `<div class="trace-step ${doneCls}" id="${esc(st.domId || "")}">
        <span class="tool-tag">${meta.icon} ${esc(meta.label)}</span>
        <span class="tool-arg" title="${esc(formatToolArg(st.name, st.args))}">${esc(formatToolArg(st.name, st.args))}</span>
        ${right}
      </div>`;
    })
    .join("");
}

function renderSourceStripHtml(sources, turnPrefix) {
  if (!sources || !sources.length) return "";
  return `<div class="source-strip">${sources
    .map((r, idx) => {
      const dom = domainOf(r.url);
      const fav = `https://www.google.com/s2/favicons?sz=32&domain=${encodeURIComponent(dom)}`;
      const m = r.media || {};
      const mCnt = (m.images?.length || 0) + (m.videos?.length || 0) + (m.files?.length || 0);
      return `<div class="src-card" id="${turnPrefix}-src-${idx}">
        <div>
          <div class="src-card-top">
            <span class="src-idx">${idx + 1}</span>
            <img class="src-fav" src="${fav}" alt="" loading="lazy" onerror="this.remove()" />
            <span class="src-dom">${esc(dom)}</span>
          </div>
          <a class="src-title" href="${esc(r.url)}" target="_blank" rel="noopener">${esc(r.title || r.url)}</a>
        </div>
        <div class="src-actions">
          <span class="dim">${mCnt ? `📎 ${mCnt}` : esc(r.published_date || "")}</span>
          <button type="button" class="drill-btn" onclick="openDrilldown('${esc(r.url)}')">深度解析</button>
        </div>
      </div>`;
    })
    .join("")}</div>`;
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
        .slice(0, 10)
        .map((im) => {
          const cap = im.alt || im.source_title || "";
          return `<button type="button" class="img-thumb-btn" title="${esc(cap)}" onclick="openLightbox(${esc(JSON.stringify(im.url))}, ${esc(JSON.stringify(cap))}, ${esc(JSON.stringify(im.source_url || ""))})">
            <img class="img-thumb" src="${esc(im.thumb || im.url)}" loading="lazy" onerror="this.parentElement.remove()" />
          </button>`;
        })
        .join("")}</div>`
    : "";

  const pills = [
    ...vids.map((v) => `<a class="asset-pill" href="${esc(v.url)}" target="_blank" rel="noopener">🎬 ${esc(v.title || v.platform || domainOf(v.url))}</a>`),
    ...auds.map((a) => `<a class="asset-pill" href="${esc(a.url)}" target="_blank" rel="noopener">🎧 ${esc(a.title || domainOf(a.url))}</a>`),
    ...files.map((f) => `<a class="asset-pill" href="${esc(f.url)}" target="_blank" rel="noopener">📄 ${(f.type || "FILE").toUpperCase()} · ${esc(f.title || domainOf(f.url))}</a>`),
  ];

  const citeDetails = cites.length
    ? `<details class="dim"><summary style="cursor:pointer">🔗 页面提取的关联外链 (${cites.length})</summary><div class="pill-row" style="margin-top:7px">${cites
        .slice(0, 10)
        .map(
          (c) =>
            `<span class="asset-pill"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title || c.domain)}</a> <button type="button" class="drill-btn" onclick="openDrilldown('${esc(
              c.url
            )}')">解析</button></span>`
        )
        .join("")}</div></details>`
    : "";

  return `<div class="asset-box">
    ${imgHtml}
    ${pills.length ? `<div class="pill-row">${pills.join("")}</div>` : ""}
    ${citeDetails}
  </div>`;
}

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
      return `
        <div class="turn-user"><div class="user-bubble">${esc(t.user)}</div></div>
        <div class="turn-agent" id="${pfx}">
          ${
            hasSteps
              ? `<details class="agent-trace">
                  <summary>✦ ${esc(t.traceSummary || "已完成自主检索与解析")}</summary>
                  <div class="trace-timeline">${renderTimelineHtml(t.steps)}</div>
                </details>`
              : ""
          }
          ${renderSourceStripHtml(t.sources, pfx)}
          ${renderAssetBoxHtml(t.media, t.citations)}
          <div class="md-body">${renderMarkdown(t.answer, t.sources, pfx)}</div>
        </div>`;
    })
    .join("");
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;
}

/* ------------------------------------------------------------------ Autonomous Agent Turn */
async function runAgentTurn(ev) {
  ev && ev.preventDefault();
  const q = $("agentInput").value.trim();
  if (!q || state.abortCtrl) return;

  const sess = activeSession();
  if (!sess.turns.length) {
    sess.title = q.slice(0, 28);
    renderSessionList();
  }
  $("agentInput").value = "";
  autoGrowInput();
  $("agentView").classList.remove("is-empty");
  $("agentHero").classList.add("hidden");

  const messages = [];
  for (const prev of sess.turns.slice(-6)) {
    messages.push({ role: "user", content: prev.user });
    messages.push({ role: "assistant", content: prev.answer, sources: (prev.sources || []).slice(0, 8) });
  }
  messages.push({ role: "user", content: q });

  const turnIdx = sess.turns.length;
  const pfx = `t${turnIdx}`;
  const turnObj = {
    user: q,
    answer: "",
    sources: [],
    media: {},
    citations: [],
    steps: [],
    traceSummary: "正在思考并规划检索…",
  };
  sess.turns.push(turnObj);
  sess.updatedAt = Date.now();
  saveSessions();

  const stream = $("chatStream");
  stream.insertAdjacentHTML(
    "beforeend",
    `<div class="turn-user"><div class="user-bubble">${esc(q)}</div></div>
     <div class="turn-agent" id="${pfx}">
       <details class="agent-trace" open id="${pfx}-trace">
         <summary id="${pfx}-sum"><span class="spin"></span><span>Agent 正在思考并规划检索…</span></summary>
         <div class="trace-timeline" id="${pfx}-tl"></div>
       </details>
       <div id="${pfx}-sources"></div>
       <div id="${pfx}-assets"></div>
       <div class="md-body" id="${pfx}-md"></div>
     </div>`
  );
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;

  const ctrl = new AbortController();
  state.abortCtrl = ctrl;
  $("sendBtn").disabled = true;
  $("stopBtn").classList.remove("hidden");

  const payload = {
    messages,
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
          const evData = JSON.parse(line.slice(6));
          handleAgentEvent(evData, turnObj, pfx);
        }
      }
    }
  } catch (e) {
    if (e.name === "AbortError") {
      turnObj.answer += "\n\n*(已手动停止生成)*";
      turnObj.traceSummary = "已手动停止";
    } else {
      turnObj.answer = `⚠️ 请求失败：${e.message}`;
      turnObj.traceSummary = "执行出错";
    }
    $(`${pfx}-sum`).textContent = turnObj.traceSummary;
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
  } finally {
    state.abortCtrl = null;
    $("sendBtn").disabled = false;
    $("stopBtn").classList.add("hidden");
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
    sumEl.innerHTML = `<span class="spin"></span><span>${esc(ev.message)}</span>`;
  } else if (ev.type === "step_start") {
    const calls = ev.calls || [];
    for (const c of calls) {
      const domId = `${pfx}-call-${c.id}`;
      const stObj = { id: c.id, domId, name: c.name, args: c.args || {}, done: false };
      turnObj.steps.push(stObj);
      const meta = TOOL_LABELS[c.name] || { icon: "⚡", label: c.name };
      tlEl.insertAdjacentHTML(
        "beforeend",
        `<div class="trace-step" id="${esc(domId)}">
          <span class="tool-tag">${meta.icon} ${esc(meta.label)}</span>
          <span class="tool-arg" title="${esc(formatToolArg(c.name, c.args))}">${esc(formatToolArg(c.name, c.args))}</span>
          <span class="spin" style="margin-left:auto"></span>
        </div>`
      );
    }
    sumEl.innerHTML = `<span class="spin"></span><span>第 ${ev.step} 步：自主执行 ${calls.length} 项工具调用…</span>`;
    sc.scrollTop = sc.scrollHeight;
  } else if (ev.type === "step_result") {
    const stObj = turnObj.steps.find((s) => s.id === ev.id);
    if (stObj) {
      stObj.done = true;
      stObj.summary = ev.summary;
      stObj.ms = ev.ms;
      const row = document.getElementById(stObj.domId);
      if (row) {
        row.classList.add("done");
        const sp = row.querySelector(".spin");
        if (sp) sp.remove();
        row.insertAdjacentHTML(
          "beforeend",
          `<span class="tool-meta">${esc(ev.summary || "完成")} · ${((ev.ms || 0) / 1000).toFixed(1)}s</span>`
        );
      }
    }
  } else if (ev.type === "sources") {
    turnObj.sources = ev.results || [];
    turnObj.media = ev.media || {};
    turnObj.citations = ev.citations || [];
    $(`${pfx}-sources`).innerHTML = renderSourceStripHtml(turnObj.sources, pfx);
    $(`${pfx}-assets`).innerHTML = renderAssetBoxHtml(turnObj.media, turnObj.citations);
  } else if (ev.type === "token") {
    turnObj.answer += ev.text || "";
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
    sc.scrollTop = sc.scrollHeight;
  } else if (ev.type === "error") {
    turnObj.answer += `\n\n⚠️ ${ev.message}`;
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
  } else if (ev.type === "done") {
    const mCnt =
      (turnObj.media?.images?.length || 0) +
      (turnObj.media?.videos?.length || 0) +
      (turnObj.media?.files?.length || 0);
    const stepNote = turnObj.steps.length ? `自主完成 ${turnObj.steps.length} 次工具调用 · ` : "";
    const srcNote = turnObj.sources.length ? `融合 ${turnObj.sources.length} 个来源` : "直接回答";
    turnObj.traceSummary = `${stepNote}${srcNote}${mCnt ? ` · ${mCnt} 项媒体/附件` : ""} · ${((ev.latency_ms || 0) / 1000).toFixed(1)}s`;
    sumEl.innerHTML = `<span>✦ ${esc(turnObj.traceSummary)}</span>`;
  }
}

/* ------------------------------------------------------------------ Slide-Over Webpage Inspector */
window.openDrilldown = async (url, pushHistory = true) => {
  if (!url) return;
  if (pushHistory) state.drillStack.push(url);
  $("drillBackdrop").classList.remove("hidden");
  $("drillDrawer").classList.remove("hidden");
  $("ddBackBtn").classList.toggle("hidden", state.drillStack.length <= 1);
  const body = $("ddBody");
  body.innerHTML = `<div style="display:flex;align-items:center;gap:10px"><span class="spin"></span><div>正在深度抓取并解析原网页、大纲、图片附件与站内子页…<br/><span class="dim">${esc(url)}</span></div></div>`;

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
    const data = await r.json();
    renderDrilldownBody(data);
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
    : `<div class="dim">未检测到结构化标题大纲</div>`;

  const subHtml = subs.length
    ? subs
        .map(
          (sp) => `<div class="subpage-card">
          <div style="display:flex;justify-content:space-between;gap:8px;align-items:flex-start">
            <a href="${esc(sp.url)}" target="_blank" rel="noopener" style="font-weight:600">${esc(sp.title)}</a>
            <button type="button" class="drill-btn" onclick="openDrilldown('${esc(sp.url)}')">继续解析 →</button>
          </div>
          <div class="dim" style="margin:3px 0">${esc(sp.url)}</div>
          <div style="font-size:13px">${esc(sp.snippet || "")}</div>
        </div>`
        )
        .join("")
    : `<div class="dim">暂无关联站内子页面</div>`;

  const citeHtml = cites.length
    ? `<div class="pill-row">${cites
        .map(
          (c) =>
            `<span class="asset-pill"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title || c.domain)}</a> <button type="button" class="drill-btn" onclick="openDrilldown('${esc(
              c.url
            )}')">解析</button></span>`
        )
        .join("")}</div>`
    : `<div class="dim">未发现外部引用链接</div>`;

  $("ddBody").innerHTML = `
    <div class="dd-section">
      <div style="display:flex;justify-content:space-between;gap:12px;align-items:flex-start">
        <div>
          <div class="dim">${esc(p.site_name || domainOf(p.url))} ${p.published_date ? `· ${esc(p.published_date)}` : ""} · ${data.latency_ms}ms</div>
          <h3 style="margin:6px 0 4px">${esc(p.title || p.url)}</h3>
          <a href="${esc(p.url)}" target="_blank" rel="noopener" class="dim">${esc(p.url)} ↗</a>
        </div>
        <button type="button" class="btn-primary btn-sm" onclick="askAgentAboutUrl(${esc(JSON.stringify(p.url))})">在对话中追问</button>
      </div>
    </div>

    ${data.summary ? `<div class="dd-section"><h4>AI 深度解读</h4><div class="md-body">${renderMarkdown(data.summary)}</div></div>` : ""}
    ${renderAssetBoxHtml(media, [])}

    <div class="dd-section"><h4>页面结构大纲 (${outline.length})</h4>${outlineHtml}</div>
    <div class="dd-section"><h4>关联子页面 (${subs.length})</h4>${subHtml}</div>
    <div class="dd-section"><h4>外部引用链接 (${cites.length})</h4>${citeHtml}</div>
    <div class="dd-section">
      <h4>正文提取 (${(p.text || "").length} 字)</h4>
      <div style="white-space:pre-wrap;font-size:13px;max-height:320px;overflow:auto;color:var(--text-soft)">${esc(p.text || "")}</div>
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

/* ------------------------------------------------------------------ Raw API Explore Console */
async function runExploreSearch(ev) {
  ev && ev.preventDefault();
  const q = $("exQuery").value.trim();
  if (!q) return;
  $("exGo").disabled = true;
  $("exResults").innerHTML = `<div class="meta"><span class="spin"></span>正在执行多源联合检索…</div>`;
  const site = $("exSite").value.trim();
  const showFull = $("exFulltext").checked;
  const body = {
    query: q,
    numResults: 10,
    type: $("exMode").value,
    includeDomains: site ? [site] : null,
    subpages: Number($("exSubpages").value || 0),
    contents: { text: showFull ? { maxCharacters: 3000 } : false, highlights: { maxCharacters: 300 }, media: true, links: true },
    debug: $("exDebug").checked,
  };
  try {
    const r = await fetch("/search", { method: "POST", headers: apiHeaders(), body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.text()).slice(0, 300));
    renderExploreResults(await r.json(), showFull);
  } catch (e) {
    $("exResults").innerHTML = `<div class="card">出错：${esc(e.message)}</div>`;
  } finally {
    $("exGo").disabled = false;
  }
}

function renderExploreResults(data, showFull) {
  const tm = data.timings || {};
  const meta = $("exMeta");
  meta.classList.remove("hidden");
  meta.innerHTML = `
    <span>返回 <b>${data.results.length}</b> / 候选 <b>${data.totalCandidates}</b></span>
    <span>耗时 <b>${data.latencyMs} ms</b> ${
      tm.retrieve ? `<span class="dim">(召回 ${tm.retrieve || 0} · 抓取 ${tm.enrich || 0} · 重排 ${tm.rerank || 0}ms)</span>` : ""
    }</span>
    <span>数据源 ${(data.providersUsed || []).map((p) => `<span class="badge src">${esc(p)}</span>`).join(" ")}</span>`;

  $("exResults").innerHTML = (data.results || [])
    .map((r, i) => {
      const hls = (r.highlights || []).filter(Boolean).map((h) => `<div class="hl">${esc(h)}</div>`).join("");
      const subList = (r.subpages || [])
        .map((sp) => `<div class="subpage-card">↳ <a href="${esc(sp.url)}" target="_blank">${esc(sp.title)}</a> <span class="dim">${esc((sp.text || "").slice(0, 140))}…</span></div>`)
        .join("");
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;gap:10px;align-items:flex-start">
          <a class="title" href="${esc(r.url)}" target="_blank" rel="noopener">${i + 1}. ${esc(r.title || r.url)}</a>
          <button type="button" class="drill-btn" onclick="openDrilldown('${esc(r.url)}')">深度解析</button>
        </div>
        <div class="url">${esc(r.url)}</div>
        ${hls}
        ${renderAssetBoxHtml(r.media, r.links?.citations)}
        ${subList}
        ${
          showFull && r.text
            ? `<details open style="margin-top:8px"><summary class="dim">正文 (${r.text.length} 字)</summary><div style="white-space:pre-wrap;font-size:13px;max-height:260px;overflow:auto">${esc(
                r.text
              )}</div></details>`
            : ""
        }
        <div class="badges">
          <span class="badge">score ${r.score}</span>
          ${r.extra?.llm_grade != null ? `<span class="badge">grade ${r.extra.llm_grade}/3</span>` : ""}
          ${(r.sources || []).map((s) => `<span class="badge src">${esc(s)}</span>`).join("")}
          ${r.published_date ? `<span class="badge">${esc(String(r.published_date).slice(0, 10))}</span>` : ""}
        </div>
      </div>`;
    })
    .join("");
}

/* ------------------------------------------------------------------ Metadata & Developer Snippets */
async function initMetadata() {
  try {
    const [rm, rp] = await Promise.all([fetch("/models"), fetch("/providers")]);
    const provCnt = rp.ok ? ((await rp.json()) || []).length : 0;
    if (rm.ok) {
      const mj = await rm.json();
      const txt = $("modelStatusText");
      if (mj.configured) {
        const active = mj.active_model || mj.models?.[0]?.id || "已连接";
        txt.innerHTML = `<span class="status-text"><span class="status-model" title="${esc(active)}">${esc(active)}</span><span class="status-sub">${provCnt || "多"} 个免费检索源在线</span></span>`;
        const models = mj.models || [];
        if (models.length > 1) {
          const sel = $("agentModel");
          sel.innerHTML = models
            .map((m) => `<option value="${esc(m.id)}" ${m.id === active ? "selected" : ""}>${esc(m.display_name || m.id)}</option>`)
            .join("");
          sel.classList.remove("hidden");
        }
      } else {
        txt.innerHTML = `<span class="status-text"><span class="status-model">未配置 LLM</span><span class="status-sub">${provCnt} 个检索源在线</span></span>`;
      }
    }
  } catch {}

  const origin = location.origin;
  $("mcpSnippet").textContent = `{
  "mcpServers": {
    "wideseek": {
      "url": "${origin}/mcp",
      "headers": { "Authorization": "Bearer wsk_your_key" }
    }
  }
}
// 工具: wideseek_search / wideseek_read_webpage / wideseek_search_images / wideseek_drilldown`;

  $("openaiSnippet").textContent = `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="wsk_your_key")
resp = client.chat.completions.create(
    model="wideseek-agent",
    messages=[{"role": "user", "content": "调研 vLLM 与 SGLang 的最新架构差异并附上官方链接"}],
    stream=True,
)
for chunk in resp:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`;

  $("curlSnippet").textContent = `# 1) 全网无限制多源搜索（供任意 Agent 自主调用）
curl -X POST "${origin}/v1/search" \\
  -H "Content-Type: application/json" \\
  -d '{"query": "Python 3.13 free-threaded GIL", "numResults": 8}'

# 2) 原网页深度解析（支持 HTML / PDF / JS-SPA，提取正文、大纲、图片与子页面）
curl -X POST "${origin}/v1/drilldown" \\
  -H "Content-Type: application/json" \\
  -d '{"url": "https://docs.python.org/3/whatsnew/3.13.html", "maxSubpages": 2}'`;
}

/* ------------------------------------------------------------------ Navigation & Events */
function switchView(view) {
  const isAgent = view === "agent";
  $("agentView").classList.toggle("hidden", !isAgent);
  $("exploreView").classList.toggle("hidden", isAgent);
  $("tabAgent").classList.toggle("active", isAgent);
  $("tabExplore").classList.toggle("active", !isAgent);
  $("viewTitle").textContent = isAgent ? "AI 自主搜索" : "API 原始检索台";
}

function autoGrowInput() {
  const el = $("agentInput");
  el.style.height = "auto";
  el.style.height = Math.min(el.scrollHeight, 180) + "px";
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
  if (window.innerWidth <= 900) {
    $("sidebar").classList.add("collapsed");
  }
  refreshKeyBadge();
  loadSessions();
  initMetadata();

  const collapseOnMobile = () => {
    if (window.innerWidth <= 900) $("sidebar").classList.add("collapsed");
  };

  $("newChatBtn").addEventListener("click", () => {
    createNewSession(true);
    collapseOnMobile();
  });
  $("tabAgent").addEventListener("click", () => {
    switchView("agent");
    collapseOnMobile();
  });
  $("tabExplore").addEventListener("click", () => {
    switchView("explore");
    collapseOnMobile();
  });
  $("toggleSbBtn").addEventListener("click", () => $("sidebar").classList.toggle("collapsed"));
  document.querySelector(".workspace")?.addEventListener("click", (e) => {
    if (window.innerWidth <= 900 && !$("sidebar").classList.contains("collapsed") && !e.target.closest("#toggleSbBtn")) {
      $("sidebar").classList.add("collapsed");
    }
  });
  $("themeToggleBtn").addEventListener("click", toggleTheme);

  $("agentForm").addEventListener("submit", runAgentTurn);
  $("agentInput").addEventListener("input", autoGrowInput);
  $("agentInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      runAgentTurn();
    }
  });
  $("stopBtn").addEventListener("click", () => state.abortCtrl && state.abortCtrl.abort());

  document.querySelectorAll(".starter-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      $("agentInput").value = btn.dataset.q || "";
      runAgentTurn();
    });
  });

  $("exploreForm").addEventListener("submit", runExploreSearch);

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

  $("openDevBtn").addEventListener("click", openDevModal);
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
    closeDevModal();
  });

  document.querySelectorAll(".btn-copy").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = $(btn.dataset.copy);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent);
        const orig = btn.textContent;
        btn.textContent = "已复制 ✓";
        setTimeout(() => (btn.textContent = orig), 1500);
      } catch {}
    });
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeLightbox();
      closeDrilldown();
      closeDevModal();
    }
  });
});
