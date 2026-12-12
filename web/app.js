/* ==========================================================================
   WideSeek Enterprise Console SPA — Exa Dashboard Parity (dashboard.exa.ai)
   ========================================================================== */
const $ = (id) => document.getElementById(id);
const esc = (s) =>
  String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

const STORAGE_SESSIONS = "wideseek_sessions_v4";
const AUTH_CHANGE = "wideseek_auth_change";
const STORAGE_THEME = "wideseek_theme_v2";

const ROUTE_META = {
  "/home": { viewId: "view-home", title: "Home", sub: "Overview & API Quickstart", pg: false },
  "/playground/search": { viewId: "view-pg-search", title: "Search", sub: "Find relevant, deduplicated webpages for any query", pg: true },
  "/playground/agent": { viewId: "view-pg-agent", title: "Agent", sub: "Autonomous multi-hop web research & visual provenance", pg: true },
  "/playground/contents": { viewId: "view-pg-contents", title: "Contents", sub: "Extract clean full-page text, outlines & subpages from URLs", pg: true },
  "/playground/answer": { viewId: "view-pg-answer", title: "Answer", sub: "Grounded RAG answers & OpenAI-compatible chat completions", pg: true },
  "/playground/visual": { viewId: "view-pg-visual", title: "Visual Search", sub: "Forensic EXIF, OCR & multi-angle reverse visual intelligence", pg: true },
  "/usage": { viewId: "view-usage", title: "Usage", sub: "Real-time API volume, estimated spend & QPS rate limits", pg: false },
  "/request-history": { viewId: "view-requests", title: "Requests", sub: "Inspect recent API, Playground & MCP request payloads", pg: false },
  "/api-keys": { viewId: "view-keys", title: "API Keys", sub: "Manage scoped secret keys and QPS limits", pg: false },
  "/billing": { viewId: "view-billing", title: "Billing", sub: "Plan quota & cost equivalence breakdown", pg: false },
  "/team-settings": { viewId: "view-team", title: "Team Settings", sub: "Workspace configuration, members & Renhe OIDC SSO", pg: false },
  "/templates": { viewId: "view-templates", title: "Templates", sub: "Ready-to-run search & agent blueprints", pg: false },
};

const TOOL_LABELS = {
  web_search: { label: "Search" },
  read_webpage: { label: "Contents" },
  visual_search: { label: "Visual" },
  search_images: { label: "Images" },
  search_videos: { label: "Videos" },
};

const TEMPLATES_CATALOG = [
  {
    cat: "AI Coding",
    title: "Technical Architecture Comparison",
    desc: "Multi-hop Agent benchmark comparing upstream GitHub repos & arXiv papers.",
    route: "/playground/agent",
    q: "对比开源大模型推理引擎 vLLM、SGLang 与 TensorRT-LLM 的核心架构差异与适用场景，引用官方文档与论文并给出对比表",
  },
  {
    cat: "AI Coding",
    title: "Fetch Official Spec Markdown",
    desc: "Extract clean full-page text, outline, and subpages from official documentation.",
    route: "/playground/contents",
    url: "https://docs.python.org/3/whatsnew/3.13.html",
  },
  {
    cat: "Research",
    title: "Canonical Paper Search",
    desc: "Deduplicated academic & primary source search with 320-char highlights.",
    route: "/playground/search",
    q: "FlashAttention-3 Hopper FP8 asynchronous warp specialization arxiv",
  },
  {
    cat: "RAG Chatbot",
    title: "OpenAI-Compatible Cited Answer",
    desc: "Drop-in /v1/chat/completions grounded answer with inline citations.",
    route: "/playground/answer",
    q: "Summarize the key changes in Python 3.13 free-threaded mode (PEP 703) and how to enable it.",
  },
  {
    cat: "Intelligence",
    title: "Photo EXIF & Visual Provenance",
    desc: "Upload or paste any image to extract EXIF/OCR clues and trace original sources.",
    route: "/playground/visual",
  },
  {
    cat: "Market Tracking",
    title: "MCP Ecosystem Progress Brief",
    desc: "Track recent engineering releases while collapsing syndicated reposts.",
    route: "/playground/agent",
    q: "梳理近期 Model Context Protocol (MCP) 生态最重要的工程进展、传输规范与代表项目，去重后仅保留一手权威来源",
  },
];

const state = {
  authenticated: false,
  ssoConfigured: false,
  user: null,
  defaultKey: null,
  revealedKeys: {}, // key_id -> raw wsk_...
  homeKeyVisible: false,
  homeBuildTab: "mcp",
  route: "/",

  // Search Playground
  pgMode: "auto",
  pgNum: 10,
  pgTimeDays: "",
  pgMainTab: "output", // output | code
  pgOutSub: "visual",  // visual | json
  pgCodeLang: "python",
  pgLastResponse: null,

  // Agent Playground
  sessions: [],
  activeSessionId: null,
  agentMode: "auto",
  chatImages: [],
  abortCtrl: null,
  turnSourcesMap: {},
  drillStack: [],

  // Contents Playground
  ctOutTab: "visual",
  ctLastResponse: null,

  // Answer Playground
  ansOutTab: "visual",
  ansLastResponse: null,

  // Visual Playground
  visImageDataUrl: null,
  visFileMeta: "",
  visOutTab: "visual",
  visLastResponse: null,

  // Usage Analytics
  usageMode: "volume", // volume | spend
  usageBreakTab: "by_endpoint",
  usageData: null,

  // Request History
  reqWindow: "30d",
  reqEndpoint: "all",
  reqItems: [],

  // API Keys
  keysList: [],
  openActionMenuId: null,
};

/* ------------------------------------------------------------------ Utilities & Theme */
function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  const lbl = $("menuThemeLabel");
  if (lbl) lbl.textContent = theme === "dark" ? "Dark" : "Light";
}

function initTheme() {
  applyTheme(localStorage.getItem(STORAGE_THEME) || "light");
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "light";
  const next = cur === "light" ? "dark" : "light";
  applyTheme(next);
  localStorage.setItem(STORAGE_THEME, next);
  if (state.route === "/usage" && state.usageData) renderUsageView(state.usageData);
}

function copyText(text, btn) {
  if (!text) return;
  navigator.clipboard?.writeText(text).then(() => {
    if (!btn) return;
    const orig = btn.textContent;
    btn.textContent = "Copied ✓";
    setTimeout(() => (btn.textContent = orig), 1300);
  }).catch(() => {});
}

function activeSecretOrPlaceholder() {
  const dk = state.defaultKey;
  if (dk && state.revealedKeys[dk.id]) return state.revealedKeys[dk.id];
  const firstId = Object.keys(state.revealedKeys)[0];
  if (firstId) return state.revealedKeys[firstId];
  return "wsk_your_api_key";
}

function playgroundHeaders(extra = {}) {
  return {
    "Content-Type": "application/json",
    "X-WideSeek-Source": "playground",
    ...extra,
  };
}

function domainOf(u) {
  try {
    return new URL(u).hostname.replace(/^www\./, "");
  } catch {
    return u || "";
  }
}

const _AVATAR_COLORS = ["#1818eb", "#0d9488", "#4f46e5", "#0369a1", "#334155", "#b45309", "#15803d"];
function domainAvatarHtml(dom) {
  const clean = (dom || "?").replace(/^www\./, "");
  let h = 0;
  for (let i = 0; i < clean.length; i++) h = (h * 31 + clean.charCodeAt(i)) >>> 0;
  const bg = _AVATAR_COLORS[h % _AVATAR_COLORS.length];
  const ch = (clean[0] || "?").toUpperCase();
  return `<span class="src-fav" style="background:${bg}">${esc(ch)}</span>`;
}

function fmtDateTime(epochSec) {
  if (!epochSec) return "Never";
  const d = new Date(Number(epochSec) * 1000);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())} ${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

function fmtShortDate(epochSec) {
  if (!epochSec) return "Never";
  const d = new Date(Number(epochSec) * 1000);
  return d.toLocaleDateString("en-US", { month: "short", day: "numeric", year: "numeric" });
}

function fmtCompactNum(n) {
  const num = Number(n || 0);
  if (num >= 1000000) return (num / 1000000).toFixed(1).replace(/\.0$/, "") + "M";
  if (num >= 1000) return (num / 1000).toFixed(1).replace(/\.0$/, "") + "K";
  return String(Math.round(num));
}

function parseDomainList(val) {
  const arr = (val || "").split(/[,，\s]+/).map((s) => s.trim()).filter(Boolean);
  return arr.length ? arr : null;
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
  if (!imgEl || imgEl.naturalWidth < 28 || imgEl.naturalHeight < 28) window._cleanBrokenThumb(imgEl);
};

/* ------------------------------------------------------------------ Authentication & Routing */
async function fetchAuthState() {
  try {
    const r = await fetch("/auth/me", { cache: "no-store" });
    if (r.ok) {
      const j = await r.json();
      state.authenticated = Boolean(j.authenticated);
      state.ssoConfigured = Boolean(j.sso_configured);
      state.user = j.user || null;
      publishAuthOwner(state.user?.id || "");
      state.defaultKey = j.default_key || null;
      if (j.default_key?.key) {
        state.revealedKeys[j.default_key.id] = j.default_key.key;
      }
    }
  } catch {
    state.authenticated = false;
  }
  syncUserChrome();
}

function syncUserChrome() {
  // Update marketing top-right CTA if already logged in
  const mkActions = $("mkNavAuthActions");
  if (mkActions) {
    if (state.authenticated && state.user) {
      mkActions.innerHTML = `
        <span class="mono" style="font-size:12px;color:#404040">${esc(state.user.name || state.user.username)}</span>
        <a class="mk-btn-dark" href="/home" data-spa-nav="/home">Go to Dashboard →</a>
      `;
    } else {
      mkActions.innerHTML = `
        <a class="mk-btn-ghost" href="/login" data-spa-nav="/login">Sign in</a>
        <a class="mk-btn-dark" href="/login" data-spa-nav="/home">API Dashboard →</a>
      `;
    }
  }

  if (!state.user) return;
  const u = state.user;
  const disp = u.name || u.username || "User";
  const initCh = (disp[0] || "U").toUpperCase();
  $("sbUserAvatar").textContent = initCh;
  $("sbUserName").textContent = disp;
  $("sbUserEmail").textContent = u.email || u.username || u.sub;
  $("sbTeamAvatar").textContent = ((u.team_name || disp)[0] || "W").toUpperCase();
  $("sbTeamName").textContent = u.team_name || `${disp}'s Personal`;
  $("sbMenuProvider").textContent = u.auth_provider === "renhe_sso" ? "Renhe OIDC SSO" : "Local Dev Session";
  $("sbMenuSub").textContent = `sub: ${u.sub}`;
  const bal = Number(u.credits_balance ?? 10).toFixed(2);
  $("topbarBalancePill").textContent = `$${bal}`;
  if ($("billBalanceNum")) $("billBalanceNum").textContent = `$${bal}`;
}

function resolveInitialPath() {
  const hash = location.hash.replace("#", "");
  if (hash === "agent") return "/playground/agent";
  if (hash === "search") return "/playground/search";
  if (hash === "visual") return "/playground/visual";
  return location.pathname || "/";
}

// Both playgrounds use the same catalog as REST, MCP and the CLI. A failed
// request leaves Auto usable and can be retried on the next visit.
let categoryOptionsRequest;
function loadCategoryOptions() {
  if (categoryOptionsRequest) return categoryOptionsRequest;
  const selects = [$("pgCategory"), $("ansCategory")];
  categoryOptionsRequest = fetch("/categories").then(async (response) => {
    if (!response.ok) throw new Error(response.statusText);
    const { categories } = await response.json();
    for (const select of selects) {
      const selected = select.value;
      select.replaceChildren(new Option("Auto", ""), ...categories.map(({ id, label }) => new Option(`${id} · ${label}`, id)));
      select.value = selected;
    }
  }).catch(() => {
    for (const select of selects) select.options[0].text = "Auto (category list unavailable)";
    categoryOptionsRequest = undefined;
  });
  return categoryOptionsRequest;
}

async function navigateTo(rawPath, { push = true } = {}) {
  const urlObj = new URL(rawPath, location.origin);
  let path = urlObj.pathname.replace(/\/+$/, "") || "/";
  const search = urlObj.search || "";

  // Guard authenticated console routes
  if (ROUTE_META[path] && !state.authenticated) {
    const loginTarget = `/login?next=${encodeURIComponent(path)}`;
    if (push) history.pushState(null, "", loginTarget);
    showPublicScreen("login");
    return;
  }

  // Redirect /login to /home if already authenticated (unless explicit error/setup query)
  if (path === "/login" && state.authenticated && !search.includes("setup=1") && !search.includes("error=")) {
    path = "/home";
  }

  state.route = path;
  if (push && (location.pathname + location.search) !== (path + search)) {
    history.pushState(null, "", path + search);
  }

  if (path === "/") {
    showPublicScreen("landing");
    return;
  }
  if (path === "/login") {
    showPublicScreen("login");
    return;
  }
  if (path === "/docs" || path.startsWith("/docs/")) {
    const slug = path === "/docs" ? "quickstart" : path.slice("/docs/".length);
    showPublicScreen("docs", slug);
    return;
  }

  const meta = ROUTE_META[path];
  if (!meta) {
    showPublicScreen("landing");
    return;
  }

  // Activate Authenticated Console Shell
  document.body.classList.remove("mode-public");
  document.body.classList.add("mode-console");
  $("landingScreen").classList.add("hidden");
  $("loginScreen").classList.add("hidden");
  $("docsScreen")?.classList.add("hidden");
  $("consoleScreen").classList.remove("hidden");

  // Toggle active sidebar item
  document.querySelectorAll(".sb-item[data-route]").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.route === path);
  });

  // Toggle active view section
  document.querySelectorAll(".console-view").forEach((sec) => {
    sec.classList.toggle("hidden", sec.id !== meta.viewId);
  });

  // Update Top Subpage Header
  const isHome = path === "/home";
  $("homeChatHistBtn").classList.toggle("hidden", !isHome);
  $("topbarTitle").classList.toggle("hidden", isHome);
  $("topbarSep").classList.toggle("hidden", isHome);
  $("topbarSub").classList.toggle("hidden", isHome);
  $("topbarTitle").textContent = meta.title;
  $("topbarSub").textContent = meta.sub;
  $("copyForAiBtn").classList.toggle("hidden", !meta.pg);

  if (path === "/playground/search" || path === "/playground/answer") loadCategoryOptions();

  // Trigger route-specific data loaders
  if (path === "/home") loadHomeOverview();
  else if (path === "/playground/search") updateSearchCodeSnippet();
  else if (path === "/playground/contents") updateContentsCodeSnippet();
  else if (path === "/playground/answer") updateAnswerCodeSnippet();
  else if (path === "/usage") loadUsageAnalytics();
  else if (path === "/request-history") loadRequestHistory();
  else if (path === "/api-keys") loadApiKeys();
  else if (path === "/team-settings") loadTeamSettings();
  else if (path === "/templates") renderTemplatesGrid();
}

function showPublicScreen(which, docSlug = "quickstart") {
  document.body.classList.remove("mode-console");
  document.body.classList.add("mode-public");
  $("consoleScreen").classList.add("hidden");
  $("landingScreen").classList.toggle("hidden", which !== "landing");
  $("loginScreen").classList.toggle("hidden", which !== "login");
  $("docsScreen")?.classList.toggle("hidden", which !== "docs");
  window.scrollTo(0, 0);
  if (which === "login" && window.WideSeekPublic?.refreshLoginScreen) {
    window.WideSeekPublic.refreshLoginScreen();
  } else if (which === "docs" && window.WideSeekDocs?.open) {
    window.WideSeekDocs.open(docSlug, state.authenticated);
  }
}

/* ------------------------------------------------------------------ 1. Dashboard Home (/home) */
async function loadHomeOverview() {
  renderHomeBuildSnippet();
  try {
    const r = await fetch("/api/console/overview");
    if (!r.ok) return;
    const j = await r.json();
    state.defaultKey = j.default_key;
    renderHomeKeyBox();
    const reqs = j.usage_totals?.requests ?? 0;
    const qps = j.default_key?.qps_limit ?? 10;
    $("homeUsageMini").textContent = `30-day volume: ${reqs.toLocaleString()} API requests · Rate limit: ${qps} QPS`;
    renderHomeBuildSnippet();
  } catch {}
}

function renderHomeKeyBox() {
  const dk = state.defaultKey;
  const el = $("homeKeyDisplay");
  if (!dk || !el) return;
  const raw = state.revealedKeys[dk.id];
  if (state.homeKeyVisible && raw) {
    el.textContent = raw;
  } else {
    el.textContent = dk.prefix ? dk.prefix.replace("...", "••••••••••••••••") : "wsk_••••••••••••••••••••";
  }
}

async function ensureRevealedKey(keyId) {
  if (state.revealedKeys[keyId]) return state.revealedKeys[keyId];
  const r = await fetch(`/api/console/keys/${encodeURIComponent(keyId)}/reveal`);
  if (!r.ok) {
    const ej = await r.json().catch(() => ({}));
    throw new Error(ej.detail || "Unable to reveal key");
  }
  const j = await r.json();
  state.revealedKeys[keyId] = j.key;
  return j.key;
}

function renderHomeBuildSnippet() {
  const origin = location.origin;
  const key = activeSecretOrPlaceholder();
  const el = $("homeBuildCode");
  if (!el) return;
  if (state.homeBuildTab === "mcp") {
    el.textContent = JSON.stringify(
      {
        mcpServers: {
          wideseek: {
            url: `${origin}/mcp`,
            headers: { Authorization: `Bearer ${key}` },
          },
        },
      },
      null,
      2
    );
  } else if (state.homeBuildTab === "python") {
    el.textContent = `import httpx

r = httpx.post(
    "${origin}/v1/search",
    headers={"x-api-key": "${key}"},
    json={"query": "frontier LLM serving engines", "type": "auto", "numResults": 8},
)
print(r.json()["results"])`;
  } else {
    el.textContent = `Use the WideSeek API (${origin}) with header "x-api-key: ${key}".
Endpoints:
- POST /v1/search (query, type="auto"|"deep"|"fast", numResults, dedupCanonical=true)
- POST /v1/contents (urls, text=true, highlights=true)
- POST /v1/answer (query, stream=false)
- MCP Server: ${origin}/mcp`;
  }
}

/* ------------------------------------------------------------------ 2. Usage Analytics (/usage) */
function initUsageDates() {
  const endEl = $("usgEndDate");
  const startEl = $("usgStartDate");
  if (!endEl || !startEl || endEl.value) return;
  const today = new Date();
  const start = new Date(today.getTime() - 29 * 86400 * 1000);
  const iso = (d) => {
    const pad = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`;
  };
  startEl.value = iso(start);
  endEl.value = iso(today);
}

async function loadUsageAnalytics() {
  initUsageDates();
  const qs = new URLSearchParams({
    start_date: $("usgStartDate").value || "",
    end_date: $("usgEndDate").value || "",
    endpoint: $("usgFilterEndpoint").value || "all",
    api_key_id: $("usgFilterKey").value || "all",
    member_id: $("usgFilterMember").value || "all",
  });

  try {
    const r = await fetch(`/api/console/usage?${qs}`);
    if (!r.ok) return;
    const data = await r.json();
    state.usageData = data;
    populateUsageFilterDropdowns(data.filters);
    renderUsageView(data);
  } catch {}
}

function populateUsageFilterDropdowns(filters) {
  if (!filters) return;
  const keySel = $("usgFilterKey");
  const curK = keySel.value || "all";
  keySel.innerHTML =
    `<option value="all">All API keys</option>` +
    (filters.api_keys || []).map((k) => `<option value="${esc(k.id)}">${esc(k.name)}</option>`).join("");
  if ([...keySel.options].some((o) => o.value === curK)) keySel.value = curK;

  const memSel = $("usgFilterMember");
  const curM = memSel.value || "all";
  memSel.innerHTML =
    `<option value="all">All members</option>` +
    (filters.members || []).map((m) => `<option value="${esc(m.id)}">${esc(m.name)}</option>`).join("");
  if ([...memSel.options].some((o) => o.value === curM)) memSel.value = curM;
}

function fmtUsd(val) {
  const n = Number(val || 0);
  if (n === 0) return "$0.00";
  return n < 1 ? `$${n.toFixed(4)}` : `$${n.toFixed(2)}`;
}

function renderUsageView(data) {
  const isSpend = state.usageMode === "spend";
  const tot = data.totals || {};

  // Big header metric
  if (isSpend) {
    $("usgTotalBig").textContent = fmtUsd(tot.spend_usd);
    $("usgTotalUnit").textContent = "Estimated spend";
  } else {
    $("usgTotalBig").textContent = Number(tot.requests || 0).toLocaleString();
    $("usgTotalUnit").textContent = "API requests";
  }

  renderUsageMainChart(data.daily_series || [], isSpend);
  renderUsageBreakdown(data.breakdown || {}, isSpend);
  renderRateLimitsTable(data.rate_limits || []);
  renderUsageErrorsSection(tot, data.daily_series || []);
}

function renderUsageMainChart(series, isSpend) {
  const box = $("usgMainChart");
  if (!box) return;
  const W = 560;
  const H = 205;
  const padL = 44;
  const padR = 12;
  const padT = 12;
  const padB = 28;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const epOrder = [
    { key: "search", color: "#1840ed", label: "Search" },
    { key: "contents", color: "#0d9488", label: "Contents" },
    { key: "agent", color: "#4f46e5", label: "Agent" },
    { key: "answer", color: "#d97706", label: "Answer" },
    { key: "visual", color: "#0891b2", label: "Visual" },
    { key: "mcp", color: "#64748b", label: "MCP" },
  ];

  const vals = series.map((d) => (isSpend ? d.total_spend : d.total_requests));
  const rawMax = Math.max(...vals, isSpend ? 0.05 : 4);
  const maxY = isSpend ? Number((rawMax * 1.15).toFixed(2)) : Math.ceil((rawMax * 1.15) / 4) * 4;

  // 5 horizontal grid ticks (matching Exa screenshot: 0, 550, 1.1K, 1.7K, 2.2K)
  let gridSvg = "";
  for (let i = 0; i <= 4; i++) {
    const ratio = i / 4;
    const y = padT + plotH - ratio * plotH;
    const tickVal = maxY * ratio;
    const lbl = isSpend ? `$${tickVal.toFixed(tickVal >= 1 ? 1 : 2)}` : fmtCompactNum(tickVal);
    gridSvg += `
      <line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="${i === 0 ? "none" : "2 3"}" />
      <text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10.5" fill="var(--muted)" font-family="var(--mono)">${esc(lbl)}</text>
    `;
  }

  const n = Math.max(1, series.length);
  const stepX = plotW / n;
  const barW = Math.max(3, Math.min(16, stepX * 0.64));

  let barsSvg = "";
  let xLabelsSvg = "";
  const labelStride = Math.max(1, Math.ceil(n / 8));

  series.forEach((d, idx) => {
    const cx = padL + idx * stepX + stepX / 2;
    const bx = cx - barW / 2;
    let curBottom = padT + plotH;
    const mapObj = isSpend ? d.by_endpoint_spend : d.by_endpoint;

    epOrder.forEach((ep) => {
      const v = Number((mapObj && mapObj[ep.key]) || 0);
      if (v <= 0) return;
      const h = Math.max(1.5, (v / maxY) * plotH);
      const by = curBottom - h;
      barsSvg += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="${ep.color}" rx="1" />`;
      curBottom = by;
    });

    // Transparent hover hit column
    barsSvg += `<rect class="usg-hover-col" data-idx="${idx}" x="${(padL + idx * stepX).toFixed(1)}" y="${padT}" width="${stepX.toFixed(1)}" height="${plotH}" fill="transparent" style="cursor:crosshair" />`;

    if (idx % labelStride === 0 || idx === n - 1) {
      xLabelsSvg += `<text x="${cx.toFixed(1)}" y="${H - 7}" text-anchor="middle" font-size="10.2" fill="var(--muted)">${esc(d.label)}</text>`;
    }
  });

  box.innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">${gridSvg}${barsSvg}${xLabelsSvg}</svg>`;

  // Hover tooltip
  const tip = $("chartTooltip");
  box.querySelectorAll(".usg-hover-col").forEach((rect) => {
    rect.addEventListener("mouseenter", (ev) => {
      const d = series[Number(rect.dataset.idx)];
      if (!d || !tip) return;
      const mapObj = isSpend ? d.by_endpoint_spend : d.by_endpoint;
      const lines = epOrder
        .filter((ep) => Number((mapObj && mapObj[ep.key]) || 0) > 0)
        .map((ep) => {
          const v = mapObj[ep.key];
          const fv = isSpend ? `$${Number(v).toFixed(4)}` : Number(v).toLocaleString();
          return `<div style="display:flex;justify-content:space-between;gap:14px;margin-top:3px">
            <span><span class="ep-dot" style="background:${ep.color};width:7px;height:7px;margin-right:5px"></span>${esc(ep.label)}</span>
            <span class="mono">${esc(fv)}</span>
          </div>`;
        })
        .join("");
      const totStr = isSpend ? `$${Number(d.total_spend).toFixed(4)}` : `${d.total_requests} reqs`;
      tip.innerHTML = `<div style="font-weight:600;border-bottom:1px solid var(--border);padding-bottom:4px;margin-bottom:4px;display:flex;justify-content:space-between;gap:12px"><span>${esc(d.date)}</span><span class="mono">${esc(totStr)}</span></div>${lines || '<div class="muted">No requests</div>'}`;
      tip.classList.remove("hidden");
      positionTooltip(ev);
    });
    rect.addEventListener("mousemove", positionTooltip);
    rect.addEventListener("mouseleave", () => tip?.classList.add("hidden"));
  });
}

function positionTooltip(ev) {
  const tip = $("chartTooltip");
  if (!tip) return;
  const x = Math.min(window.innerWidth - 190, ev.clientX + 12);
  const y = Math.max(12, ev.clientY - 24);
  tip.style.left = `${x}px`;
  tip.style.top = `${y}px`;
}

function renderUsageBreakdown(breakdown, isSpend) {
  const tab = state.usageBreakTab;
  const col1Map = { by_endpoint: "Endpoint", by_api_key: "API key", by_member: "Member" };
  $("usgBreakCol1").textContent = col1Map[tab] || "Endpoint";
  $("usgBreakCol2").textContent = isSpend ? "Spend" : "Volume";

  const rows = breakdown[tab] || [];
  const tbody = $("usgBreakBody");
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="2" class="muted" style="padding:18px 4px;text-align:center">No usage recorded in range</td></tr>`;
    return;
  }
  tbody.innerHTML = rows
    .map((r) => {
      const dot = r.color ? `<span class="ep-dot" style="background:${esc(r.color)}"></span>` : `<span class="ep-dot" style="background:#1840ed"></span>`;
      const val = isSpend ? fmtUsd(r.spend) : Number(r.volume || 0).toLocaleString();
      return `<tr>
        <td>${dot}<span>${esc(r.label)}</span></td>
        <td class="mono">${esc(val)}</td>
      </tr>`;
    })
    .join("");
}

function renderRateLimitRingSvg(pct) {
  const r = 7;
  const c = 2 * Math.PI * r;
  if (pct >= 100) {
    return `<svg width="18" height="18" viewBox="0 0 20 20" style="vertical-align:middle;margin-right:6px">
      <circle cx="10" cy="10" r="${r}" fill="none" stroke="#ce0c24" stroke-width="2.4" />
    </svg>`;
  }
  if (pct <= 0) {
    return `<svg width="18" height="18" viewBox="0 0 20 20" style="vertical-align:middle;margin-right:6px">
      <circle cx="10" cy="10" r="${r}" fill="none" stroke="var(--border)" stroke-width="1.8" />
      <circle cx="10" cy="3" r="1.4" fill="#1840ed" />
    </svg>`;
  }
  const dash = Math.max(2, (pct / 100) * c);
  return `<svg width="18" height="18" viewBox="0 0 20 20" style="vertical-align:middle;margin-right:6px">
    <circle cx="10" cy="10" r="${r}" fill="none" stroke="var(--border)" stroke-width="2" />
    <circle cx="10" cy="10" r="${r}" fill="none" stroke="#1840ed" stroke-width="2.2"
      stroke-dasharray="${dash.toFixed(1)} ${c.toFixed(1)}" transform="rotate(-90 10 10)" stroke-linecap="round" />
  </svg>`;
}

function renderSparklineSvg(points = []) {
  const W = 124;
  const H = 24;
  const arr = points.length ? points : [0, 0, 0, 0];
  const maxV = Math.max(...arr, 1);
  const coords = arr
    .map((v, idx) => {
      const x = (idx / Math.max(1, arr.length - 1)) * (W - 4) + 2;
      const y = H - 3 - (v / maxV) * (H - 7);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" style="display:block">
    <polyline fill="none" stroke="#1840ed" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round" points="${coords}" />
  </svg>`;
}

function renderRateLimitsTable(rows) {
  const tbody = $("usgRateLimitsBody");
  if (!tbody) return;
  tbody.innerHTML = rows
    .map(
      (r) => `<tr data-rlep="${esc(r.key)}">
        <td style="font-weight:600">${esc(r.endpoint)}</td>
        <td class="dim">${esc(r.limit_label)}</td>
        <td class="mono">${esc(r.peak)}</td>
        <td class="mono">${renderRateLimitRingSvg(r.peak_pct)}<span>${esc(r.peak_pct)}%</span></td>
        <td>${renderSparklineSvg(r.trend)}</td>
      </tr>`
    )
    .join("");

  tbody.querySelectorAll("tr[data-rlep]").forEach((tr) => {
    tr.addEventListener("click", () => {
      state.reqEndpoint = tr.dataset.rlep || "all";
      navigateTo("/request-history");
    });
  });
}

function renderUsageErrorsSection(tot, series) {
  $("usgSuccessRate").textContent = `${Number(tot.success_rate ?? 100).toFixed(1)}%`;
  $("usgErr429").textContent = Number(tot.rate_limited_429 || 0).toLocaleString();
  $("usgErrOther").textContent = Number(tot.other_errors || 0).toLocaleString();

  const box = $("usgErrorsChart");
  if (!box) return;
  const W = 820;
  const H = 135;
  const padL = 38;
  const padR = 12;
  const padT = 10;
  const padB = 24;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const maxErr = Math.max(...series.map((d) => (d.errors_429 || 0) + (d.errors_other || 0)), 2);
  let svg = "";
  for (let i = 0; i <= 2; i++) {
    const ratio = i / 2;
    const y = padT + plotH - ratio * plotH;
    svg += `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="${i === 0 ? "none" : "2 3"}" />`;
    svg += `<text x="${padL - 8}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="var(--muted)" font-family="var(--mono)">${fmtCompactNum(maxErr * ratio)}</text>`;
  }

  const n = Math.max(1, series.length);
  const stepX = plotW / n;
  const barW = Math.max(3, Math.min(14, stepX * 0.6));
  const stride = Math.max(1, Math.ceil(n / 9));

  series.forEach((d, idx) => {
    const cx = padL + idx * stepX + stepX / 2;
    const bx = cx - barW / 2;
    let bottom = padT + plotH;
    const eOther = d.errors_other || 0;
    const e429 = d.errors_429 || 0;
    if (eOther > 0) {
      const h = Math.max(2, (eOther / maxErr) * plotH);
      svg += `<rect x="${bx.toFixed(1)}" y="${(bottom - h).toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="#ce0c24" rx="1" />`;
      bottom -= h;
    }
    if (e429 > 0) {
      const h = Math.max(2, (e429 / maxErr) * plotH);
      svg += `<rect x="${bx.toFixed(1)}" y="${(bottom - h).toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="#d97706" rx="1" />`;
    }
    if (idx % stride === 0 || idx === n - 1) {
      svg += `<text x="${cx.toFixed(1)}" y="${H - 5}" text-anchor="middle" font-size="10" fill="var(--muted)">${esc(d.label)}</text>`;
    }
  });

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block">${svg}</svg>
    <div style="display:flex;gap:16px;margin-top:8px;font-size:11.5px;color:var(--dim)">
      <span><span class="ep-dot" style="background:#d97706"></span>429 Rate limited</span>
      <span><span class="ep-dot" style="background:#ce0c24"></span>4xx / 5xx Errors</span>
    </div>
  `;
}

/* ------------------------------------------------------------------ 3. Request History (/request-history) */
async function loadRequestHistory() {
  // Sync tab highlight
  document.querySelectorAll("#reqEndpointTabs .u-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.reqep === state.reqEndpoint);
  });
  document.querySelectorAll("#reqWindowBar .seg-pill").forEach((b) => {
    b.classList.toggle("active", b.dataset.win === state.reqWindow);
  });

  const qs = new URLSearchParams({
    window: state.reqWindow,
    endpoint: state.reqEndpoint,
    source: $("reqFilterSource").value || "all",
    status: $("reqFilterStatus").value || "all",
    search_type: $("reqFilterType").value || "all",
    api_key_id: $("reqFilterKey").value || "all",
    q: $("reqSearchInput").value.trim(),
    limit: "100",
  });

  try {
    const r = await fetch(`/api/console/requests?${qs}`);
    if (!r.ok) return;
    const data = await r.json();
    state.reqItems = data.items || [];

    const keySel = $("reqFilterKey");
    const prev = keySel.value || "all";
    keySel.innerHTML =
      `<option value="all">All API keys</option>` +
      (data.api_keys || []).map((k) => `<option value="${esc(k.id)}">${esc(k.name)}</option>`).join("");
    if ([...keySel.options].some((o) => o.value === prev)) keySel.value = prev;

    renderRequestsTable(state.reqItems, data.total || 0);
  } catch {}
}

function renderRequestsTable(items, total) {
  const tbody = $("reqTableBody");
  $("reqSummaryFoot").textContent = `Showing ${items.length} of ${total.toLocaleString()} logged requests. Click any row to inspect payload.`;
  if (!items.length) {
    tbody.innerHTML = `<tr><td colspan="10" class="muted" style="text-align:center;padding:34px">No requests match the current filters. Run a query in the Playground or via API to see real-time audit logs.</td></tr>`;
    return;
  }

  tbody.innerHTML = items
    .map((it) => {
      const sc = Number(it.status_code || 200);
      const stCls = sc < 400 ? "ok" : (sc === 429 ? "warn" : "err");
      const dur = it.latency_ms >= 1000 ? `${(it.latency_ms / 1000).toFixed(2)}s` : `${it.latency_ms}ms`;
      const shortId = it.request_id.length > 14 ? `${it.request_id.slice(0, 12)}…` : it.request_id;
      return `<tr data-rid="${esc(it.request_id)}">
        <td class="mono muted" style="white-space:nowrap">${esc(fmtDateTime(it.ts))}</td>
        <td style="max-width:250px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-weight:500" title="${esc(it.query_text || it.path)}">${esc(it.query_text || it.path)}</td>
        <td class="mono muted">${esc(shortId)}</td>
        <td><span class="badge-neutral">${esc(it.source)}</span></td>
        <td class="dim">${esc(it.api_key_name || "Session")}</td>
        <td><span class="status-pill ${stCls}">${sc}</span></td>
        <td class="mono">${esc(dur)}</td>
        <td class="mono muted">$${Number(it.cost_usd || 0).toFixed(4)}</td>
        <td><span class="badge-neutral">${esc(it.search_type || "auto")}</span></td>
        <td class="mono">${esc(it.results_count ?? 0)}</td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll("tr[data-rid]").forEach((tr) => {
    tr.addEventListener("click", () => openRequestDetailDrawer(tr.dataset.rid));
  });
}

async function openRequestDetailDrawer(requestId) {
  $("reqDrawerBackdrop").classList.remove("hidden");
  $("reqDrawer").classList.remove("hidden");
  $("reqDrawerTitle").innerHTML = `<span class="mono">${esc(requestId)}</span>`;
  $("reqDrawerBody").innerHTML = `<div style="display:flex;align-items:center;gap:8px"><span class="spin"></span><span>Loading request &amp; response payload…</span></div>`;

  try {
    const r = await fetch(`/api/console/requests/${encodeURIComponent(requestId)}`);
    if (!r.ok) throw new Error("Failed to load request log");
    const d = await r.json();
    const sc = Number(d.status_code || 200);
    const stCls = sc < 400 ? "ok" : (sc === 429 ? "warn" : "err");
    const dur = d.latency_ms >= 1000 ? `${(d.latency_ms / 1000).toFixed(2)}s` : `${d.latency_ms}ms`;

    $("reqDrawerTitle").innerHTML = `
      <code style="font-size:12.5px;font-weight:600">${esc(d.path)}</code>
      <span class="status-pill ${stCls}">${sc}</span>
      <span class="badge-neutral">${esc(d.source)}</span>
      <span class="muted mono">${esc(fmtDateTime(d.ts))}</span>
    `;

    const fmtPayload = (p) => (typeof p === "string" ? p : JSON.stringify(p ?? {}, null, 2));
    const reqStr = fmtPayload(d.request_payload);
    const respStr = fmtPayload(d.response_payload);

    $("reqDrawerBody").innerHTML = `
      <div style="display:flex;align-items:center;justify-content:space-between;padding:9px 12px;border:1px solid var(--border);border-radius:6px;background:var(--surface-subtle)">
        <div><span class="muted" style="margin-right:8px">Request ID</span><span class="mono" style="font-weight:600">${esc(d.request_id)}</span></div>
        <button type="button" id="copyDrawerRidBtn" class="btn-secondary btn-xs">Copy ID</button>
      </div>

      <div class="meta-kv-grid">
        <div><div class="mkv-lbl">API key</div><div class="mkv-val">${esc(d.api_key_name || "Console Session")}</div></div>
        <div><div class="mkv-lbl">Member</div><div class="mkv-val">${esc(d.member_name || "Anonymous")}</div></div>
        <div><div class="mkv-lbl">IP range</div><div class="mkv-val">${esc(d.ip_range || "127.0.0.x")}</div></div>
        <div><div class="mkv-lbl">Method</div><div class="mkv-val">${esc(d.method)}</div></div>
        <div><div class="mkv-lbl">Status / Outcome</div><div class="mkv-val">${sc} (${sc < 400 ? "Success" : (d.error_text || "Error")})</div></div>
        <div><div class="mkv-lbl">Duration</div><div class="mkv-val">${esc(dur)}</div></div>
        <div><div class="mkv-lbl">Estimated Cost</div><div class="mkv-val">$${Number(d.cost_usd || 0).toFixed(4)}</div></div>
        <div><div class="mkv-lbl">Search type / Results</div><div class="mkv-val">${esc(d.search_type || "auto")} · ${esc(d.results_count ?? 0)} items</div></div>
      </div>

      <div class="code-card" style="margin-bottom:14px">
        <div class="code-card-bar">
          <span class="mono muted">Request Payload</span>
          <button type="button" id="copyDrawerReqBtn" class="btn-secondary btn-xs">Copy JSON</button>
        </div>
        <pre class="code-pre" style="max-height:220px"><code>${esc(reqStr)}</code></pre>
      </div>

      <div class="code-card">
        <div class="code-card-bar">
          <span class="mono muted">Response Payload</span>
          <button type="button" id="copyDrawerRespBtn" class="btn-secondary btn-xs">Copy JSON</button>
        </div>
        <pre class="code-pre" style="max-height:340px"><code>${esc(respStr)}</code></pre>
      </div>
    `;

    $("copyDrawerRidBtn")?.addEventListener("click", (e) => copyText(d.request_id, e.currentTarget));
    $("copyDrawerReqBtn")?.addEventListener("click", (e) => copyText(reqStr, e.currentTarget));
    $("copyDrawerRespBtn")?.addEventListener("click", (e) => copyText(respStr, e.currentTarget));
  } catch (err) {
    $("reqDrawerBody").innerHTML = `<div class="dim">${esc(err.message)}</div>`;
  }
}

function closeRequestDrawer() {
  $("reqDrawerBackdrop").classList.add("hidden");
  $("reqDrawer").classList.add("hidden");
}

/* ------------------------------------------------------------------ 4. API Keys (/api-keys) */
async function loadApiKeys() {
  try {
    const r = await fetch("/api/console/keys");
    if (!r.ok) return;
    const j = await r.json();
    state.keysList = j.keys || [];
    $("keysTeamName").textContent = j.team?.name || "Workspace";
    $("keysTeamId").textContent = j.team?.id || "—";
    $("keysTeamQps").textContent = `${j.team?.rate_limit_qps || 10} QPS`;
    renderKeysTable();
  } catch {}
}

function renderKeysTable() {
  const tbody = $("keysTableBody");
  if (!tbody) return;
  if (!state.keysList.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="muted" style="text-align:center;padding:28px">No active API keys. Click "+ Create Key" to issue one.</td></tr>`;
    return;
  }

  tbody.innerHTML = state.keysList
    .map((k) => {
      const shownRaw = state.revealedKeys[k.id];
      const isVis = Boolean(k._visible && shownRaw);
      const disp = isVis ? shownRaw : (k.prefix ? k.prefix.replace("...", "••••••••••••") : "wsk_••••••••••••");
      return `<tr>
        <td style="font-weight:600">${esc(k.name)}</td>
        <td>
          <span class="secret-key-pill">
            <span class="secret-key-val">${esc(disp)}</span>
            <span class="secret-key-actions">
              <button type="button" class="icon-btn key-eye-btn" data-kid="${esc(k.id)}" title="Reveal / Hide Secret Key" style="width:22px;height:22px">
                <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><path d="M2 12s3-7 10-7 10 7 10 7-3 7-10 7-10-7-10-7Z"/><circle cx="12" cy="12" r="3"/></svg>
              </button>
              <button type="button" class="icon-btn key-copy-btn" data-kid="${esc(k.id)}" title="Copy Secret Key" style="width:22px;height:22px">
                <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"><rect x="9" y="9" width="13" height="13" rx="2"/><path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"/></svg>
              </button>
            </span>
          </span>
        </td>
        <td class="mono">${esc(k.qps_limit || 10)} QPS</td>
        <td class="dim">${k.last_used_at ? esc(fmtShortDate(k.last_used_at)) : "Never"}</td>
        <td class="dim">${esc(fmtShortDate(k.created_at))}</td>
        <td style="text-align:right">
          <div class="row-menu-wrap">
            <button type="button" class="icon-btn key-dots-btn" data-kid="${esc(k.id)}" title="Actions">•••</button>
            <div class="row-dropdown ${state.openActionMenuId === k.id ? "" : "hidden"}">
              <button type="button" class="key-act-edit" data-kid="${esc(k.id)}">Edit</button>
              <button type="button" class="key-act-rotate" data-kid="${esc(k.id)}">Rotate</button>
              <button type="button" class="key-act-del danger" data-kid="${esc(k.id)}">Delete</button>
            </div>
          </div>
        </td>
      </tr>`;
    })
    .join("");

  tbody.querySelectorAll(".key-eye-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const kid = btn.dataset.kid;
      const rec = state.keysList.find((x) => x.id === kid);
      if (!rec) return;
      if (rec._visible) {
        rec._visible = false;
        renderKeysTable();
        return;
      }
      try {
        await ensureRevealedKey(kid);
        rec._visible = true;
        renderKeysTable();
      } catch (err) {
        alert(err.message);
      }
    });
  });

  tbody.querySelectorAll(".key-copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const kid = btn.dataset.kid;
      try {
        const raw = await ensureRevealedKey(kid);
        await navigator.clipboard?.writeText(raw);
        btn.style.color = "var(--ok)";
        setTimeout(() => (btn.style.color = ""), 1200);
      } catch (err) {
        alert(err.message);
      }
    });
  });

  tbody.querySelectorAll(".key-dots-btn").forEach((btn) => {
    btn.addEventListener("click", (ev) => {
      ev.stopPropagation();
      const kid = btn.dataset.kid;
      state.openActionMenuId = state.openActionMenuId === kid ? null : kid;
      renderKeysTable();
    });
  });

  tbody.querySelectorAll(".key-act-edit").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.openActionMenuId = null;
      const rec = state.keysList.find((x) => x.id === btn.dataset.kid);
      if (rec) openKeyModal(rec);
    });
  });

  tbody.querySelectorAll(".key-act-rotate").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.openActionMenuId = null;
      const kid = btn.dataset.kid;
      if (!confirm("Rotate this API key? The previous secret will immediately stop working.")) return;
      const r = await fetch(`/api/console/keys/${encodeURIComponent(kid)}/rotate`, { method: "POST" });
      if (r.ok) {
        const j = await r.json();
        state.revealedKeys[j.id] = j.key;
        await loadApiKeys();
        const rec = state.keysList.find((x) => x.id === j.id);
        if (rec) {
          rec._visible = true;
          renderKeysTable();
        }
      }
    });
  });

  tbody.querySelectorAll(".key-act-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      state.openActionMenuId = null;
      const kid = btn.dataset.kid;
      if (!confirm("Delete this API key permanently?")) return;
      const r = await fetch(`/api/console/keys/${encodeURIComponent(kid)}`, { method: "DELETE" });
      if (r.ok) {
        delete state.revealedKeys[kid];
        await loadApiKeys();
      }
    });
  });
}

function openKeyModal(editRec = null) {
  $("keyModalId").value = editRec ? editRec.id : "";
  $("keyModalTitle").textContent = editRec ? "Edit API key" : "Create API key";
  $("submitKeyModalBtn").textContent = editRec ? "Save changes" : "Create a Key";
  $("keyModalName").value = editRec ? editRec.name : "";
  $("keyModalQps").value = editRec ? (editRec.qps_limit || 10) : 10;
  $("keyModalQuota").value = editRec && editRec.quota_total ? editRec.quota_total : "";
  $("keyModalBackdrop").classList.remove("hidden");
  $("keyModalName").focus();
}

function closeKeyModal() {
  $("keyModalBackdrop").classList.add("hidden");
}

/* ------------------------------------------------------------------ 5. Team Settings & Templates */
async function loadTeamSettings() {
  try {
    const r = await fetch("/api/console/team");
    if (!r.ok) return;
    const j = await r.json();
    $("teamNameInput").value = j.team?.name || "";
    $("teamIdReadonly").value = j.team?.id || "";

    const sso = j.sso || {};
    const badge = $("teamSsoStatusBadge");
    badge.textContent = sso.configured ? "Active · Renhe OIDC" : "Pending Client ID";
    badge.className = `status-pill ${sso.configured ? "ok" : "warn"}`;
    $("teamSsoDetails").innerHTML = `
      <div><b>OIDC Issuer:</b> <code>${esc(sso.issuer)}</code></div>
      <div><b>Client ID:</b> <code>${esc(sso.client_id || "(not configured yet)")}</code></div>
      <div><b>Redirect Callback URI:</b> <code>${esc(sso.callback_url)}</code></div>
      <div style="margin-top:6px">
        <a href="${esc(sso.portal_url)}" target="_blank" rel="noopener">打开人和 SSO 自助门户 ↗</a> ·
        <a href="${esc(sso.docs_url)}" target="_blank" rel="noopener">人和 SSO 接入文档 ↗</a>
      </div>
    `;

    $("teamMembersBody").innerHTML = (j.members || [])
      .map(
        (m) => `<tr>
          <td style="font-weight:600">${esc(m.name || m.username)}</td>
          <td class="dim">${esc(m.email || "—")}</td>
          <td class="mono muted" style="font-size:11.5px">${esc(m.sub)}</td>
          <td>${(m.roles || ["member"]).map((rl) => `<span class="badge-neutral" style="margin-right:4px">${esc(rl)}</span>`).join("") || '<span class="badge-neutral">member</span>'}</td>
          <td class="dim">${esc(fmtDateTime(m.last_login_at))}</td>
          <td><span class="status-pill ok">Active</span></td>
        </tr>`
      )
      .join("");
  } catch {}
}

function renderTemplatesGrid() {
  const grid = $("templatesGrid");
  if (!grid) return;
  grid.innerHTML = TEMPLATES_CATALOG.map(
    (t, idx) => `<button type="button" class="home-quick-card tpl-card" data-tidx="${idx}">
      <div class="mono muted" style="font-size:10.5px;margin-bottom:5px">[${esc(t.cat)}]</div>
      <h4><span>${esc(t.title)}</span><span class="muted">→</span></h4>
      <p>${esc(t.desc)}</p>
    </button>`
  ).join("");

  grid.querySelectorAll(".tpl-card").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const t = TEMPLATES_CATALOG[Number(btn.dataset.tidx)];
      if (!t) return;
      await navigateTo(t.route);
      if (t.route === "/playground/search" && t.q) {
        $("pgQuery").value = t.q;
        runPlaygroundSearch();
      } else if (t.route === "/playground/agent" && t.q) {
        $("agentInput").value = t.q;
        runAgentTurn();
      } else if (t.route === "/playground/contents" && t.url) {
        $("ctUrlsInput").value = t.url;
        runContentsPlayground();
      } else if (t.route === "/playground/answer" && t.q) {
        $("ansQueryInput").value = t.q;
        runAnswerPlayground();
      }
    });
  });
}

/* ------------------------------------------------------------------ 6. Shared Result, Markdown & Forensic Renderers */
function authorityBadgeHtml(item) {
  const auth = item.authority || (item.extra?.authority_label ? { tier: item.extra.authority_tier, label: item.extra.authority_label } : null);
  if (!auth?.label) return "";
  return `<span class="auth-pill">${esc(auth.label)}</span>`;
}

function dedupBadgeHtml(item) {
  const cnt = item.duplicate_count || item.extra?.duplicate_count || 0;
  if (!cnt) return "";
  const seen = item.also_seen_on || item.extra?.also_seen_on || [];
  const tip = seen.length ? `Collapsed reposts: ${seen.join(", ")}` : `Merged ${cnt} duplicate reposts`;
  return `<span class="dedup-pill" title="${esc(tip)}">Merged ${cnt} reposts</span>`;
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
          const cap = im.caption || im.alt || im.source_title || "";
          return `<button type="button" class="img-thumb-btn" title="${esc(cap)}" onclick="openLightbox(${esc(JSON.stringify(im.url))}, ${esc(JSON.stringify(cap))}, ${esc(JSON.stringify(im.source_url || ""))})">
            <img class="img-thumb" src="${esc(im.thumb || im.url)}" referrerpolicy="no-referrer" onload="window._checkThumbLoaded(this)" onerror="window._cleanBrokenThumb(this)" />
          </button>`;
        })
        .join("")}</div>`
    : "";

  const pills = [
    ...vids.map((v) => `<a class="asset-pill" href="${esc(v.url)}" target="_blank" rel="noopener">▶ ${esc(v.title || domainOf(v.url))}</a>`),
    ...auds.map((a) => `<a class="asset-pill" href="${esc(a.url)}" target="_blank" rel="noopener">♫ ${esc(a.title || domainOf(a.url))}</a>`),
    ...files.map((f) => `<a class="asset-pill" href="${esc(f.url)}" target="_blank" rel="noopener">PDF · ${esc(f.title || domainOf(f.url))}</a>`),
  ];

  const citeDetails = cites.length
    ? `<details class="dim" style="margin-top:6px"><summary style="cursor:pointer">Extracted citations (${cites.length})</summary><div class="pill-row">${cites
        .slice(0, 10)
        .map((c) => `<span class="asset-pill"><a href="${esc(c.url)}" target="_blank" rel="noopener">${esc(c.title || c.domain)}</a> <button type="button" class="drill-link" onclick="openDrilldown(${esc(JSON.stringify(c.url))})">Drilldown</button></span>`)
        .join("")}</div></details>`
    : "";

  return `<div class="asset-box">${imgHtml}${pills.length ? `<div class="pill-row">${pills.join("")}</div>` : ""}${citeDetails}</div>`;
}

function renderResultCardHtml(r, i, showFull = false) {
  const dom = domainOf(r.url);
  const hls = (r.highlights || []).filter(Boolean).map((h) => `<div class="res-hl">${esc(h)}</div>`).join("");
  const subList = (r.subpages || [])
    .map((sp) => `<div class="subpage-card">↳ <a href="${esc(sp.url)}" target="_blank" rel="noopener" style="font-weight:600">${esc(sp.title)}</a> <span class="dim">${esc((sp.text || "").slice(0, 150))}…</span></div>`)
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
        ? `<details open style="margin-top:8px"><summary class="dim" style="cursor:pointer">Full text (${r.text.length.toLocaleString()} chars)</summary><div style="white-space:pre-wrap;font-size:12.5px;max-height:240px;overflow:auto;margin-top:6px;color:var(--text-soft)">${esc(r.text)}</div></details>`
        : ""
    }
    <div class="res-foot">
      <div class="res-badges">
        ${r.category ? `<span class="badge-neutral">${esc(r.category)}</span>` : ""}
        ${(r.sources || []).slice(0, 3).map((s) => `<span class="badge-neutral">${esc(s)}</span>`).join("")}
      </div>
      <div class="res-actions">
        <button type="button" class="btn-secondary btn-xs" onclick="openDrilldown(${esc(JSON.stringify(r.url))})">Drilldown</button>
        <button type="button" class="btn-secondary btn-xs" onclick="runSimilarFromCard(${esc(JSON.stringify(r.url))})">Find similar</button>
      </div>
    </div>
  </article>`;
}

window._copyMdCode = (btn) => {
  const codeEl = btn.closest(".md-code-wrap")?.querySelector("code");
  if (codeEl) copyText(codeEl.textContent, btn);
};

function publicImageUrl(raw) {
  if (!/^https?:\/\//i.test(raw) || /[\s<>"`\\]/.test(raw)) return null;
  try {
    const url = new URL(raw);
    const host = url.hostname.toLowerCase().replace(/\.$/, "");
    // Answer text is remote content. Only public web hosts may be embedded.
    if (url.username || url.password || url.port || !host.includes(".") || /(?:^|\.)(localhost|local|internal)$/.test(host)
        || /^\d+\.\d+\.\d+\.\d+$/.test(host) || host.startsWith("[")) return null;
    return url;
  } catch { return null; }
}

function answerImageHtml(raw, label, explicitImage, knownImages) {
  const url = publicImageUrl(raw);
  if (!url) return "";
  const asset = knownImages.get(url.href);
  if (!explicitImage && !asset && !/\.(?:avif|bmp|gif|jpe?g|png|svg|webp)$/i.test(url.pathname)) return "";
  const caption = asset?.caption || asset?.alt || (label && label !== raw ? label : "");
  return `<span class="answer-image"><a href="${esc(url.href)}" target="_blank" rel="noopener noreferrer" aria-label="${esc(caption || "Open original image")}"><img src="${esc(url.href)}" alt="${esc(caption || "Image preview")}" loading="lazy" decoding="async" referrerpolicy="no-referrer" onerror="this.hidden=true;this.nextElementSibling.hidden=false"><span hidden>Open original image ↗</span></a></span>`;
}

function renderMarkdown(md, sources = [], turnDomPrefix = "", agentMedia = null, citedIds = null) {
  if (!md) return "";
  if (turnDomPrefix && sources?.length) state.turnSourcesMap[turnDomPrefix] = sources;
  const codeBlocks = [];
  let text = String(md).replace(/```([\w-]*)\n([\s\S]*?)```/g, (_, lang, code) => {
    const idx = codeBlocks.length;
    codeBlocks.push(
      `<div class="md-code-wrap"><div class="md-code-head"><span>${esc(lang || "code")}</span><button type="button" class="link-btn" onclick="window._copyMdCode(this)">Copy</button></div><pre><code>${esc(code.replace(/\n$/, ""))}</code></pre></div>`
    );
    return `\x00CODE${idx}\x00`;
  });

  const knownImages = new Map();
  if (agentMedia) {
    for (const im of [...(agentMedia.images || []), ...(sources || []).flatMap(r => r.media?.images || [])]) {
      const url = publicImageUrl(im.url);
      if (url) knownImages.set(url.href, im);
    }
  }
  const formatText = (s) => {
    let h = esc(s).replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    if (sources && sources.length) {
      h = h.replace(/\[(\d{1,5})\]/g, (m, nStr) => {
        const n = Number(nStr);
        const idx = sources.findIndex((src, i) => (src.source_id || i + 1) === n);
        if (idx !== -1) {
          citedIds?.add(n);
          const targetId = `${turnDomPrefix}-src-${n}`;
          return `<button type="button" class="cite" onmouseenter="showCitePopover(event,'${esc(turnDomPrefix)}',${n})" onmouseleave="hideCitePopover()" onclick="focusSourceCard('${targetId}', ${esc(JSON.stringify(sources[idx].url || ""))})">${n}</button>`;
        }
        return m;
      });
    }
    return h;
  };

  const inlineFmt = (line) => {
    // Tokenize the original Markdown once. Never rewrite inside a generated tag
    // or a fenced code example. Historical answers often wrap a bare URL in `...`.
    const tokens = /`([^`]+)`|(!?)\[([^\]\n]*)\]\((https?:\/\/[^\s<>"`)]+)\)|<?(https?:\/\/[^\s<>"`\]\[|]+)>?/gi;
    let out = "", offset = 0;
    for (const token of line.matchAll(tokens)) {
      const [original, code, bang, label, destination, bare] = token;
      out += formatText(line.slice(offset, token.index));
      offset = token.index + original.length;
      if (code !== undefined) {
        out += (agentMedia && answerImageHtml(code.trim(), "", false, knownImages)) || `<code>${esc(code)}</code>`;
        continue;
      }
      const raw = destination || bare.replace(/[.,;:!?，。；：！？）)]+$/u, "");
      const tail = destination ? "" : bare.slice(raw.length);
      const image = agentMedia && answerImageHtml(raw, label, bang === "!", knownImages);
      const link = `<a href="${esc(raw)}" target="_blank" rel="noopener noreferrer">${esc(label || raw)}</a>`;
      out += (image || link) + esc(tail);
    }
    return out + formatText(line.slice(offset));
  };

  const lines = text.split("\n");
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const line = lines[i];
    if (/^\x00CODE\d+\x00$/.test(line.trim())) { out.push(line.trim()); i++; continue; }
    if (line.includes("|") && i + 1 < lines.length && /^\s*\|?[\s:-]+\|[\s|:-]*$/.test(lines[i + 1])) {
      const parseRow = (r) => r.trim().replace(/^\||\|$/g, "").split("|").map((c) => c.trim());
      const headers = parseRow(line);
      i += 2;
      const rows = [];
      while (i < lines.length && lines[i].includes("|") && lines[i].trim() !== "") { rows.push(parseRow(lines[i])); i++; }
      out.push(`<table><thead><tr>${headers.map((c) => `<th>${inlineFmt(c)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c) => `<td>${inlineFmt(c)}</td>`).join("")}</tr>`).join("")}</tbody></table>`);
      continue;
    }
    const hm = line.match(/^(#{1,3})\s+(.*)$/);
    if (hm) { out.push(`<h${hm[1].length}>${inlineFmt(hm[2])}</h${hm[1].length}>`); i++; continue; }
    if (/^\s*[-*]\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*[-*]\s+/.test(lines[i])) { items.push(`<li>${inlineFmt(lines[i].replace(/^\s*[-*]\s+/, ""))}</li>`); i++; }
      out.push(`<ul>${items.join("")}</ul>`);
      continue;
    }
    if (/^\s*\d+\.\s+/.test(line)) {
      const items = [];
      while (i < lines.length && /^\s*\d+\.\s+/.test(lines[i])) { items.push(`<li>${inlineFmt(lines[i].replace(/^\s*\d+\.\s+/, ""))}</li>`); i++; }
      out.push(`<ol>${items.join("")}</ol>`);
      continue;
    }
    if (!line.trim()) { i++; continue; }
    out.push(`<p>${inlineFmt(line)}</p>`);
    i++;
  }
  return out.join("").replace(/\x00CODE(\d+)\x00/g, (_, idx) => codeBlocks[Number(idx)] || "");
}

/* ------------------------------------------------------------------ 7. Search Playground (/playground/search) */
function buildSearchPayload() {
  const q = $("pgQuery").value.trim() || "vLLM PagedAttention architecture github";
  const body = {
    query: q,
    type: state.pgMode,
    numResults: state.pgNum,
    dedupCanonical: $("pgDedup").checked,
    strictFilter: $("pgStrict").checked,
    livecrawl: $("pgLivecrawl").value || "fallback",
    contents: {
      highlights: $("pgHighlights").checked ? { maxCharacters: 320 } : false,
      text: $("pgFulltext").checked ? { maxCharacters: 3000 } : false,
      media: $("pgMedia").checked,
      links: $("pgMedia").checked,
    },
  };
  const cat = $("pgCategory").value;
  if (cat) body.category = cat;
  if (state.pgTimeDays) {
    const d = new Date(Date.now() - Number(state.pgTimeDays) * 86400 * 1000);
    body.startPublishedDate = d.toISOString().slice(0, 10);
  }
  const inc = parseDomainList($("pgIncludeDomains").value);
  const exc = parseDomainList($("pgExcludeDomains").value);
  if (inc) body.includeDomains = inc;
  if (exc) body.excludeDomains = exc;
  const sub = Number($("pgSubpages").value || 0);
  if (sub > 0) body.subpages = sub;
  return body;
}

function updateSearchCodeSnippet() {
  const body = buildSearchPayload();
  const origin = location.origin;
  const key = activeSecretOrPlaceholder();
  const codeEl = $("pgLiveCode");
  const hintEl = $("pgInstallHint");
  if (!codeEl) return;

  if (state.pgCodeLang === "python") {
    hintEl.textContent = "pip install httpx";
    codeEl.textContent = `import httpx

resp = httpx.post(
    "${origin}/v1/search",
    headers={"x-api-key": "${key}"},
    json=${JSON.stringify(body, null, 4)},
    timeout=30.0,
)
data = resp.json()
for item in data["results"]:
    print(item["title"], "->", item["url"])`;
  } else if (state.pgCodeLang === "ts") {
    hintEl.textContent = "TypeScript / Node 18+ fetch";
    codeEl.textContent = `const res = await fetch("${origin}/v1/search", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "x-api-key": "${key}",
  },
  body: JSON.stringify(${JSON.stringify(body, null, 2)}),
});
const data = await res.json();
console.log(data.results);`;
  } else if (state.pgCodeLang === "curl") {
    hintEl.textContent = "Shell · cURL";
    codeEl.textContent = `curl -X POST "${origin}/v1/search" \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -d '${JSON.stringify(body, null, 2)}'`;
  } else {
    hintEl.textContent = `MCP Streamable HTTP · ${origin}/mcp`;
    codeEl.textContent = JSON.stringify(
      {
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: {
          name: "wideseek_search",
          arguments: {
            query: body.query,
            mode: body.type,
            num_results: body.numResults,
            dedup_canonical: body.dedupCanonical,
            strict_filter: body.strictFilter,
          },
        },
      },
      null,
      2
    );
  }
}

function syncSearchTabs() {
  const isCode = state.pgMainTab === "code";
  document.querySelectorAll(".pg-main-tab").forEach((b) => b.classList.toggle("active", b.dataset.pgtab === state.pgMainTab));
  $("pgOutSubTabs").classList.toggle("hidden", isCode);
  $("pgCodeSubTabs").classList.toggle("hidden", !isCode);
  $("pgOutCode").classList.toggle("hidden", !isCode);
  $("pgOutVisual").classList.toggle("hidden", isCode || state.pgOutSub !== "visual");
  $("pgOutJson").classList.toggle("hidden", isCode || state.pgOutSub !== "json");
  if (isCode) updateSearchCodeSnippet();
}

async function runPlaygroundSearch(ev) {
  ev && ev.preventDefault();
  const q = $("pgQuery").value.trim();
  if (!q) return;
  const body = { ...buildSearchPayload(), query: q, debug: true };
  updateSearchCodeSnippet();
  state.pgMainTab = "output";
  syncSearchTabs();

  $("pgGoBtn").disabled = true;
  $("pgMetrics").innerHTML = `<span class="spin"></span> Running ${esc(body.type)} search…`;
  $("pgOutVisual").innerHTML = `<div class="empty-stage"><span class="spin"></span><p>Routing providers &amp; deduplicating canonical sources…</p></div>`;

  try {
    const r = await fetch("/v1/search", { method: "POST", headers: playgroundHeaders(), body: JSON.stringify(body) });
    if (!r.ok) throw new Error((await r.text()).slice(0, 260));
    const data = await r.json();
    state.pgLastResponse = data;
    renderSearchResponse(data, Boolean(body.contents?.text));
  } catch (e) {
    $("pgMetrics").innerHTML = `<span style="color:var(--danger)">Error: ${esc(e.message)}</span>`;
    $("pgOutVisual").innerHTML = `<div class="empty-stage"><h3>Search failed</h3><p>${esc(e.message)}</p></div>`;
  } finally {
    $("pgGoBtn").disabled = false;
  }
}

function renderSearchResponse(data, showFull) {
  const results = data.results || [];
  const dedup = data.dedupedCount ?? data.deduped_count ?? 0;
  const lat = data.latencyMs ?? data.latency_ms ?? 0;
  $("pgMetrics").innerHTML = `
    <span class="badge-neutral">${results.length} results</span>
    ${dedup ? `<span class="badge-neutral">Merged ${dedup} reposts</span>` : ""}
    <span class="badge-neutral mono">${lat} ms</span>
  `;
  $("pgJsonCode").textContent = JSON.stringify(data, null, 2);
  if (!results.length) {
    $("pgOutVisual").innerHTML = `<div class="empty-stage"><h3>No matching high-signal sources</h3><p>Try switching Search Type to <b>Deep</b> or broadening domain filters.</p></div>`;
    $("pgOutVisual").firstElementChild.insertAdjacentHTML("beforeend", manualSearchLinksHtml(data.manualSearchLinks));
    return;
  }
  $("pgOutVisual").innerHTML = results.map((r, i) => renderResultCardHtml(r, i, showFull)).join("");
}

window.runSimilarFromCard = async (url) => {
  await navigateTo("/playground/search");
  $("pgMetrics").innerHTML = `<span class="spin"></span> Finding pages similar to ${esc(domainOf(url))}…`;
  try {
    const r = await fetch("/v1/find_similar", {
      method: "POST",
      headers: playgroundHeaders(),
      body: JSON.stringify({ url, numResults: state.pgNum }),
    });
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();
    renderSearchResponse(data, false);
  } catch (e) {
    $("pgMetrics").innerHTML = `<span style="color:var(--danger)">${esc(e.message)}</span>`;
  }
};

/* ------------------------------------------------------------------ 8. Contents Playground (/playground/contents) */
function updateContentsCodeSnippet() {
  const urls = ($("ctUrlsInput")?.value || "https://docs.python.org/3/whatsnew/3.13.html")
    .split(/\n+/)
    .map((s) => s.trim())
    .filter(Boolean);
  const el = $("ctLiveCode");
  if (!el) return;
  const payload = {
    urls,
    text: $("ctFulltext").checked,
    highlights: $("ctHighlights").checked,
    media: $("ctMedia").checked,
    subpages: Number($("ctSubpages").value || 0),
    livecrawl: $("ctLivecrawl").value,
  };
  el.textContent = `import httpx

resp = httpx.post(
    "${location.origin}/v1/contents",
    headers={"x-api-key": "${activeSecretOrPlaceholder()}"},
    json=${JSON.stringify(payload, null, 4)},
)
print(resp.json())`;
}

async function runContentsPlayground() {
  const urls = ($("ctUrlsInput").value || "").split(/\n+/).map((s) => s.trim()).filter(Boolean);
  if (!urls.length) return;
  updateContentsCodeSnippet();
  const wantSummary = $("ctSummary").checked && urls.length === 1;

  $("ctRunBtn").disabled = true;
  $("ctMetrics").innerHTML = `<span class="spin"></span> Extracting ${urls.length} URL(s)…`;
  try {
    if (wantSummary) {
      const r = await fetch("/v1/drilldown", {
        method: "POST",
        headers: playgroundHeaders(),
        body: JSON.stringify({
          url: urls[0],
          maxSubpages: Number($("ctSubpages").value || 2),
          summarize: true,
          model: $("globalModelSelect").value || null,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      $("ctJsonCode").textContent = JSON.stringify(d, null, 2);
      $("ctMetrics").innerHTML = `<span class="badge-neutral">Drilldown + AI Summary</span> <span class="badge-neutral mono">${d.latency_ms || 0} ms</span>`;
      const p = d.page || {};
      $("ctOutVisual").innerHTML = `
        ${d.summary ? `<div class="exa-card" style="margin-bottom:12px"><h4 style="margin:0 0 8px">AI Page Summary</h4><div class="md-body">${renderMarkdown(d.summary)}</div></div>` : ""}
        ${renderResultCardHtml({ ...p, score: 1.0, subpages: d.subpages }, 0, true)}
      `;
    } else {
      const r = await fetch("/v1/contents", {
        method: "POST",
        headers: playgroundHeaders(),
        body: JSON.stringify({
          urls,
          text: $("ctFulltext").checked,
          highlights: $("ctHighlights").checked,
          media: $("ctMedia").checked,
          links: $("ctMedia").checked,
          subpages: Number($("ctSubpages").value || 0),
          livecrawl: $("ctLivecrawl").value,
        }),
      });
      if (!r.ok) throw new Error(await r.text());
      const d = await r.json();
      $("ctJsonCode").textContent = JSON.stringify(d, null, 2);
      const list = d.results || [];
      $("ctMetrics").innerHTML = `<span class="badge-neutral">Extracted ${list.length} page(s)</span>`;
      $("ctOutVisual").innerHTML = list.map((item, idx) => renderResultCardHtml({ ...item, score: 1.0 }, idx, true)).join("");
    }
  } catch (e) {
    $("ctMetrics").innerHTML = `<span style="color:var(--danger)">${esc(e.message)}</span>`;
  } finally {
    $("ctRunBtn").disabled = false;
  }
}

/* ------------------------------------------------------------------ 9. Answer Playground (/playground/answer) */
function updateAnswerCodeSnippet() {
  const q = $("ansQueryInput")?.value.trim() || "What are the key improvements in Python 3.13 free-threaded mode?";
  const isOai = $("ansOpenAiCompat")?.checked;
  const el = $("ansLiveCode");
  if (!el) return;
  const key = activeSecretOrPlaceholder();
  if (isOai) {
    el.textContent = `from openai import OpenAI

client = OpenAI(base_url="${location.origin}/v1", api_key="${key}")
resp = client.chat.completions.create(
    model="wideseek-agent",
    messages=[{"role": "user", "content": ${JSON.stringify(q)}}],
    stream=${$("ansStream").checked ? "True" : "False"},
)
print(resp)`;
  } else {
    el.textContent = `import httpx

resp = httpx.post(
    "${location.origin}/v1/answer",
    headers={"x-api-key": "${key}"},
    json={"query": ${JSON.stringify(q)}, "stream": False},
)
print(resp.json()["answer"])`;
  }
}

async function runAnswerPlayground() {
  const q = $("ansQueryInput").value.trim();
  if (!q) return;
  updateAnswerCodeSnippet();
  const isOai = $("ansOpenAiCompat").checked;
  const stream = $("ansStream").checked;
  const cat = $("ansCategory").value || null;
  const doms = parseDomainList($("ansDomains").value);
  const model = $("globalModelSelect").value || null;

  $("ansRunBtn").disabled = true;
  $("ansMetrics").innerHTML = `<span class="spin"></span> Searching &amp; synthesizing grounded answer…`;
  $("ansOutVisual").innerHTML = `<div class="exa-card"><div id="ansLiveSources"></div><div id="ansLiveMd" class="md-body"></div></div>`;

  try {
    if (isOai) {
      const r = await fetch("/v1/chat/completions", {
        method: "POST",
        headers: playgroundHeaders(),
        body: JSON.stringify({
          model: model || "wideseek-agent",
          messages: [{ role: "user", content: q }],
          stream: false,
          category: cat,
          include_domains: doms,
        }),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || "Request failed");
      $("ansJsonCode").textContent = JSON.stringify(j, null, 2);
      const txt = j.choices?.[0]?.message?.content || "";
      $("ansLiveMd").innerHTML = renderMarkdown(txt, j.results || [], "ans0");
      $("ansMetrics").innerHTML = `<span class="badge-neutral">OpenAI /v1/chat/completions</span> <span class="badge-neutral">${(j.results || []).length} citations</span>`;
    } else if (!stream) {
      const r = await fetch("/v1/answer", {
        method: "POST",
        headers: playgroundHeaders(),
        body: JSON.stringify({ query: q, stream: false, category: cat, includeDomains: doms, model }),
      });
      const j = await r.json();
      if (!r.ok) throw new Error(j.detail || "Answer failed");
      $("ansJsonCode").textContent = JSON.stringify(j, null, 2);
      $("ansLiveSources").innerHTML = renderSourcesGridHtml(j.results || [], "ans0");
      $("ansLiveMd").innerHTML = renderMarkdown(j.answer || "", j.results || [], "ans0");
      $("ansMetrics").innerHTML = `<span class="badge-neutral">${(j.results || []).length} sources</span> <span class="badge-neutral mono">${j.search_ms || 0} ms search</span>`;
    } else {
      const r = await fetch("/v1/answer", {
        method: "POST",
        headers: playgroundHeaders(),
        body: JSON.stringify({ query: q, stream: true, category: cat, includeDomains: doms, model }),
      });
      if (!r.ok) throw new Error((await r.text()).slice(0, 240));
      const reader = r.body.getReader();
      const dec = new TextDecoder();
      let buf = "";
      let fullTxt = "";
      let sources = [];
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
            const ev = JSON.parse(line.slice(6));
            if (ev.type === "results") {
              sources = ev.results || [];
              $("ansLiveSources").innerHTML = renderSourcesGridHtml(sources, "ans0");
            } else if (ev.type === "token") {
              fullTxt += ev.text || "";
              $("ansLiveMd").innerHTML = renderMarkdown(fullTxt, sources, "ans0");
            }
          }
        }
      }
      $("ansJsonCode").textContent = JSON.stringify({ query: q, answer: fullTxt, results: sources }, null, 2);
      $("ansMetrics").innerHTML = `<span class="badge-neutral">Streamed · ${sources.length} sources</span>`;
    }
  } catch (e) {
    $("ansMetrics").innerHTML = `<span style="color:var(--danger)">${esc(e.message)}</span>`;
  } finally {
    $("ansRunBtn").disabled = false;
  }
}

/* ------------------------------------------------------------------ 10. Agent Research & Visual Search */
function loadSessions() {
  state.turnSourcesMap = {};
  try {
    const owner = state.user?.id;
    const saved = owner && state.authenticated ? localStorage.getItem(`${STORAGE_SESSIONS}:${owner}`) : null;
    const parsed = JSON.parse(saved || "[]");
    state.sessions = Array.isArray(parsed) ? parsed : [];
  } catch {
    state.sessions = [];
  }
  if (!state.sessions.length) createNewSession(false);
  else state.activeSessionId = state.sessions[0].id;
  renderSessionList();
  renderActiveSession();
}

function saveSessions() {
  const owner = state.user?.id;
  if (!owner || !state.authenticated) return;
  try {
    const lite = state.sessions.slice(0, 24).map((s) => ({
      ...s,
      turns: (s.turns || []).map((t) => ({
        ...t,
        userImages: (t.userImages || []).filter((u) => !u.startsWith("data:") || u.length < 180000),
      })),
    }));
    localStorage.setItem(`${STORAGE_SESSIONS}:${owner}`, JSON.stringify(lite));
  } catch {}
}

function activeSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || state.sessions[0];
}

function createNewSession(focusNow = true) {
  const sess = { id: "s_" + Date.now().toString(36), title: "New Research Run", updatedAt: Date.now(), turns: [] };
  state.sessions.unshift(sess);
  state.activeSessionId = sess.id;
  saveSessions();
  renderSessionList();
  renderActiveSession();
  if (focusNow) $("agentInput")?.focus();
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
  if (!box) return;
  box.innerHTML = state.sessions
    .map(
      (s) => `<div class="session-item ${s.id === state.activeSessionId ? "active" : ""}" data-id="${esc(s.id)}">
        <span class="session-title">${esc(s.title)}</span>
        <button class="session-del" onclick="window._delSess('${esc(s.id)}', event)">×</button>
      </div>`
    )
    .join("");
  box.querySelectorAll(".session-item").forEach((el) => {
    el.addEventListener("click", () => {
      state.activeSessionId = el.dataset.id;
      if (window.matchMedia("(max-width: 760px)").matches) $("agentHistoryRail").classList.add("collapsed");
      renderSessionList();
      renderActiveSession();
    });
  });
}

function renderSourcesGridHtml(sources, turnPrefix, label = "Sources") {
  state.turnSourcesMap[turnPrefix] = sources || [];
  if (!sources?.length) return "";
  return `<div class="sources-section">
    <div class="sources-head">${label} (${sources.length})</div>
    <div class="sources-grid">${sources.map((r, idx) => {
      const dom = domainOf(r.url);
      const n = Number.isSafeInteger(r.source_id) ? r.source_id : idx + 1;
      return `<div class="src-card" id="${turnPrefix}-src-${n}">
        <div class="src-top"><span class="src-num">${esc(n)}</span>${domainAvatarHtml(dom)}<span class="src-dom">${esc(dom)}</span></div>
        <a class="src-title" href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title || r.url)}</a>
        <div class="src-foot">${authorityBadgeHtml(r)}<button type="button" class="drill-link" onclick="openDrilldown(${esc(JSON.stringify(r.url))})">Inspect</button></div>
      </div>`;
    }).join("")}</div></div>`;
}

// Older saved runs contain one ordered pool. Count only references that the
// Markdown renderer actually links, preserving the original citation numbers.
function renderAgentAnswer(turn, prefix) {
  const rows = (turn.sources || []).map((row, i) => Number.isSafeInteger(row.source_id) ? row : {...row, source_id: i + 1});
  const citedIds = new Set();
  const md = renderMarkdown(turn.answer, rows, prefix, turn.media || {}, citedIds);
  const cited = rows.filter(row => citedIds.has(row.source_id));
  const consulted = [...(turn.otherSources || []), ...rows.filter(row => !citedIds.has(row.source_id))];
  return {md, sources: renderSourcesGridHtml(cited, prefix, "Cited sources") + renderConsultedSources(consulted), count: cited.length};
}

function renderConsultedSources(rows) {
  if (!rows?.length) return "";
  return `<details class="consulted-sources"><summary>Other pages consulted (${rows.length})</summary><ul>${rows
    .filter(r => /^https?:\/\//i.test(r.url)).map(r => `<li><a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.title || domainOf(r.url))}</a></li>`).join("")}</ul></details>`;
}

function renderAgentAssets(media, citations) {
  const pictures = (media?.images || []).filter(im => im.evidence_origin === "page" && im.evidence_text && publicImageUrl(im.url) && publicImageUrl(im.source_url));
  const gallery = pictures.length ? `<div class="answer-pictures">${pictures.map(im => `<figure>
    <a href="${esc(im.url)}" target="_blank" rel="noopener noreferrer"><img loading="lazy" referrerpolicy="no-referrer" src="${esc(im.url)}" alt="${esc(im.evidence_text)}" onerror="this.hidden=true;this.nextElementSibling.hidden=false"><span hidden>Open original image ↗</span></a>
    <figcaption>${esc(im.evidence_text)}<a href="${esc(im.source_url)}" target="_blank" rel="noopener noreferrer">[${esc(im.source_index)}] ${esc(im.source_title || domainOf(im.source_url))} ↗</a></figcaption>
  </figure>`).join("")}</div>` : "";
  return gallery + renderAssetBoxHtml({ ...media, images: [] }, citations);
}

function renderForensicCardHtml(analysis, showHandoff = false) {
  if (!analysis) return "";
  const ents = analysis.entities || [];
  const ocr = analysis.ocr_text || [];
  const qs = analysis.search_queries || [];
  const meta = analysis.metadata || {};
  const metaItems = [];
  if (meta.width && meta.height) metaItems.push(`${meta.width}×${meta.height}`);
  if (meta.exif?.camera_model) metaItems.push(`Camera: ${meta.exif.camera_model}`);
  if (meta.exif?.datetime_original) metaItems.push(`Date: ${meta.exif.datetime_original}`);
  if (meta.exif?.gps) metaItems.push(`GPS: ${meta.exif.gps.lat}, ${meta.exif.gps.lon}`);

  return `<div class="forensic-card">
    <div class="forensic-head">
      <span>Visual Forensics · ${esc(analysis.category || "image")}</span>
      ${showHandoff ? `<button type="button" class="btn-secondary btn-xs" onclick="handoffVisualToAgent()">Continue in Agent →</button>` : ""}
    </div>
    ${analysis.summary ? `<div class="dim" style="margin-bottom:6px">${esc(analysis.summary)}</div>` : ""}
    ${ents.length ? `<div class="forensic-row"><span class="forensic-label">Entities</span>${ents.map((e) => `<span class="chip-entity">${esc(e.name)}</span>`).join("")}</div>` : ""}
    ${ocr.length ? `<div class="forensic-row"><span class="forensic-label">OCR Text</span>${ocr.slice(0, 8).map((t) => `<span class="chip-soft">${esc(t)}</span>`).join("")}</div>` : ""}
    ${metaItems.length ? `<div class="forensic-row"><span class="forensic-label">EXIF / Meta</span>${metaItems.map((m) => `<span class="chip-soft">${esc(m)}</span>`).join("")}</div>` : ""}
    ${qs.length ? `<div class="forensic-row"><span class="forensic-label">Queries</span>${qs.map((q) => `<span class="chip-soft">${esc(q)}</span>`).join("")}</div>` : ""}
  </div>`;
}

function formatToolArg(name, args = {}) {
  if (name === "read_webpage") return args.url || "";
  if (name === "visual_search") return args.focus_query || "Visual provenance";
  return args.query ? `"${args.query}"` : JSON.stringify(args);
}

function manualSearchLinksHtml(links = []) {
  return links.filter(link => /^https?:\/\//i.test(link.url)).map(link =>
    `<a href="${esc(link.url)}" target="_blank" rel="noopener noreferrer">Search ${esc(link.label)} in browser ↗</a>`
  ).join(" ");
}

function renderTimelineHtml(steps = []) {
  return steps
    .map((st) => {
      const meta = TOOL_LABELS[st.name] || { label: st.name };
      const right = st.done
        ? `<span class="trace-meta">${esc(st.summary || "done")} · ${((st.ms || 0) / 1000).toFixed(1)}s</span>`
        : `<span class="spin" style="margin-left:auto"></span>`;
      return `<div class="trace-row ${st.done ? "done" : ""}" id="${esc(st.domId || "")}">
        <span class="trace-dot"></span>
        <span class="trace-tool">${esc(meta.label)}</span>
        <span class="trace-arg">${esc(formatToolArg(st.name, st.args))}</span>
        ${right}${manualSearchLinksHtml(st.manualSearchLinks)}
      </div>`;
    })
    .join("");
}

function renderActiveSession() {
  const sess = activeSession();
  const stream = $("chatStream");
  if (!stream) return;
  if (!sess || !sess.turns.length) {
    $("agentEmptyHero")?.classList.remove("hidden");
    stream.innerHTML = "";
    return;
  }
  $("agentEmptyHero")?.classList.add("hidden");
  stream.innerHTML = sess.turns
    .map((t, idx) => {
      const pfx = `t${idx}`;
      const answer = renderAgentAnswer(t, pfx);
      const imgsHtml = (t.userImages || []).length
        ? `<div class="turn-user-imgs">${t.userImages.map((im) => `<img class="turn-user-img" src="${esc(im)}" onclick="openLightbox(${esc(JSON.stringify(im))}, 'Uploaded image')" />`).join("")}</div>`
        : "";
      return `<article class="turn-block" id="${pfx}">
        <h2 class="turn-query-text">${esc(t.user)}</h2>
        ${imgsHtml}
        ${(t.steps || []).length ? `<details class="research-trace"><summary><span>${esc(t.traceSummary || "Completed")}</span><span class="trace-chev">›</span></summary><div class="trace-list">${renderTimelineHtml(t.steps)}</div></details>` : ""}
        ${t.visualAnalysis ? renderForensicCardHtml(t.visualAnalysis, false) : ""}
        <div class="md-body">${answer.md}</div>
        ${renderAgentAssets(t.media, t.citations)}
        ${answer.sources}
      </article>`;
    })
    .join("");
}

function readImageFileToDataUrl(file, maxDim = 1400) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(new Error("Failed to read image"));
    reader.onload = () => {
      const rawUrl = reader.result;
      if (file.size <= 1.2 * 1024 * 1024) {
        resolve({ dataUrl: rawUrl, name: file.name || "image", size: file.size });
        return;
      }
      const img = new Image();
      img.onload = () => {
        const scale = Math.min(1, maxDim / Math.max(img.width, img.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.max(1, Math.round(img.width * scale));
        canvas.height = Math.max(1, Math.round(img.height * scale));
        canvas.getContext("2d").drawImage(img, 0, 0, canvas.width, canvas.height);
        resolve({ dataUrl: canvas.toDataURL("image/jpeg", 0.88), name: file.name || "image.jpg", size: file.size });
      };
      img.onerror = () => resolve({ dataUrl: rawUrl, name: file.name || "image", size: file.size });
      img.src = rawUrl;
    };
    reader.readAsDataURL(file);
  });
}

function renderChatAttachments() {
  const strip = $("chatAttachPreview");
  if (!strip) return;
  if (!state.chatImages.length) {
    strip.classList.add("hidden");
    strip.innerHTML = "";
    return;
  }
  strip.classList.remove("hidden");
  strip.innerHTML = state.chatImages
    .map((im, idx) => `<div class="attach-chip"><img src="${esc(im.dataUrl)}" /><button type="button" class="attach-remove" onclick="window._rmChatImg(${idx})">×</button></div>`)
    .join("");
}
window._rmChatImg = (idx) => { state.chatImages.splice(idx, 1); renderChatAttachments(); };

async function addChatImageFiles(files) {
  for (const f of Array.from(files || [])) {
    if (!f.type.startsWith("image/") || state.chatImages.length >= 3) continue;
    try { state.chatImages.push(await readImageFileToDataUrl(f)); } catch {}
  }
  renderChatAttachments();
}

async function runAgentTurn(ev) {
  ev && ev.preventDefault();
  const q = $("agentInput").value.trim();
  const attached = state.chatImages.map((x) => x.dataUrl);
  if ((!q && !attached.length) || state.abortCtrl) return;

  const displayQ = q || "Deeply analyze this image and find all authoritative primary sources across the web";
  const sess = activeSession();
  if (!sess.turns.length) {
    sess.title = displayQ.slice(0, 28);
    renderSessionList();
  }
  $("agentInput").value = "";
  state.chatImages = [];
  renderChatAttachments();
  $("agentEmptyHero")?.classList.add("hidden");

  const messages = [];
  for (const prev of sess.turns.slice(-6)) {
    messages.push({ role: "user", content: prev.user });
    messages.push({ role: "assistant", content: prev.answer, sources: (prev.sources || []).slice(0, 8).map(({title, url}) => ({title, url})) });
  }
  messages.push({ role: "user", content: displayQ, ...(attached.length ? { images: attached } : {}) });

  const turnIdx = sess.turns.length;
  const pfx = `t${turnIdx}`;
  const turnObj = { user: displayQ, userImages: attached, answer: "", sources: [], media: {}, citations: [], visualAnalysis: null, steps: [], traceSummary: "Planning…" };
  sess.turns.push(turnObj);
  saveSessions();

  const imgsHtml = attached.length
    ? `<div class="turn-user-imgs">${attached.map((im) => `<img class="turn-user-img" src="${esc(im)}" />`).join("")}</div>`
    : "";

  $("chatStream").insertAdjacentHTML(
    "beforeend",
    `<article class="turn-block" id="${pfx}">
      <h2 class="turn-query-text">${esc(displayQ)}</h2>
      ${imgsHtml}
      <details class="research-trace" open id="${pfx}-trace">
        <summary id="${pfx}-sum"><span class="spin"></span><span>Planning multi-hop retrieval…</span><span class="trace-chev">›</span></summary>
        <div class="trace-list" id="${pfx}-tl"></div>
      </details>
      <div id="${pfx}-visual"></div>
      <div class="md-body" id="${pfx}-md"></div>
      <div id="${pfx}-assets"></div>
      <div id="${pfx}-sources"></div>
    </article>`
  );
  const sc = $("chatScroll");
  sc.scrollTop = sc.scrollHeight;

  const ctrl = new AbortController();
  state.abortCtrl = ctrl;
  $("sendBtn").disabled = true;
  $("stopBtn").classList.remove("hidden");

  try {
    const r = await fetch("/agent/chat", {
      method: "POST",
      headers: playgroundHeaders(),
      body: JSON.stringify({ messages, mode: state.agentMode, model: $("globalModelSelect").value || null, stream: true }),
      signal: ctrl.signal,
    });
    if (!r.ok) {
      const ej = await r.json().catch(() => ({}));
      throw new Error(ej.detail || r.statusText);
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
          if (line.startsWith("data: ")) handleAgentEvent(JSON.parse(line.slice(6)), turnObj, pfx);
        }
      }
    }
  } catch (e) {
    turnObj.answer += e.name === "AbortError" ? "\n\n*(Stopped)*" : `\n\nError: ${e.message}`;
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx, turnObj.media || {});
  } finally {
    state.abortCtrl = null;
    $("sendBtn").disabled = false;
    $("stopBtn").classList.add("hidden");
    const tr = $(`${pfx}-trace`);
    if (tr && turnObj.steps.length) tr.open = false;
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
  } else if (ev.type === "step_start") {
    for (const c of ev.calls || []) {
      const domId = `${pfx}-call-${c.id}`;
      turnObj.steps.push({ id: c.id, domId, name: c.name, args: c.args || {}, done: false });
      const meta = TOOL_LABELS[c.name] || { label: c.name };
      tlEl.insertAdjacentHTML("beforeend", `<div class="trace-row" id="${esc(domId)}"><span class="trace-dot"></span><span class="trace-tool">${esc(meta.label)}</span><span class="trace-arg">${esc(formatToolArg(c.name, c.args))}</span><span class="spin" style="margin-left:auto"></span></div>`);
    }
  } else if (ev.type === "step_result") {
    const st = turnObj.steps.find((s) => s.id === ev.id);
    if (st) {
      st.done = true; st.summary = ev.summary; st.ms = ev.ms;
      st.manualSearchLinks = ev.manual_search_links || [];
      const row = document.getElementById(st.domId);
      if (row) {
        row.classList.add("done");
        row.querySelector(".spin")?.remove();
        row.insertAdjacentHTML("beforeend", `<span class="trace-meta">${esc(ev.summary || "done")} · ${((ev.ms || 0) / 1000).toFixed(1)}s</span>`);
        row.insertAdjacentHTML("beforeend", manualSearchLinksHtml(st.manualSearchLinks));
      }
    }
  } else if (ev.type === "sources") {
    turnObj.sources = ev.results || [];
    turnObj.otherSources = ev.other_results || [];
    turnObj.media = ev.media || {};
    turnObj.citations = ev.citations || [];
    $(`${pfx}-sources`).innerHTML = renderSourcesGridHtml(turnObj.sources, pfx) + renderConsultedSources(turnObj.otherSources);
    $(`${pfx}-assets`).innerHTML = renderAgentAssets(turnObj.media, turnObj.citations);
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx, turnObj.media || {});
  } else if (ev.type === "token") {
    turnObj.answer += ev.text || "";
    // Wait for a whole answer before requesting any remote image URL.
    $(`${pfx}-md`).innerHTML = renderMarkdown(turnObj.answer, turnObj.sources, pfx);
    sc.scrollTop = sc.scrollHeight;
  } else if (ev.type === "done") {
    const answer = renderAgentAnswer(turnObj, pfx);
    $(`${pfx}-sources`).innerHTML = answer.sources;
    $(`${pfx}-md`).innerHTML = answer.md;
    turnObj.traceSummary = `${turnObj.steps.length} tool calls · ${answer.count} cited · ${((ev.latency_ms || 0) / 1000).toFixed(1)}s`;
    sumEl.innerHTML = `<span>✓ ${esc(turnObj.traceSummary)}</span><span class="trace-chev">›</span>`;
  }
}

/* Visual Search Studio */
async function setVisualFile(file) {
  if (!file || !file.type.startsWith("image/")) return;
  const info = await readImageFileToDataUrl(file);
  state.visImageDataUrl = info.dataUrl;
  $("visPreviewImg").src = info.dataUrl;
  $("visFileMeta").textContent = `${info.name} · ${(info.size / 1024).toFixed(0)} KB`;
  $("visDropPlaceholder").classList.add("hidden");
  $("visPreviewWrap").classList.remove("hidden");
  $("visImageUrl").value = "";
}

async function runVisualSearch() {
  const imgUrl = $("visImageUrl").value.trim();
  if (!state.visImageDataUrl && !imgUrl) return alert("Upload/paste an image or enter an image URL first.");
  $("visGoBtn").disabled = true;
  $("visMetrics").innerHTML = `<span class="spin"></span> Extracting EXIF/OCR &amp; tracing web provenance…`;
  try {
    const r = await fetch("/v1/search/image", {
      method: "POST",
      headers: playgroundHeaders(),
      body: JSON.stringify({
        imageBase64: state.visImageDataUrl || null,
        imageUrl: state.visImageDataUrl ? null : imgUrl,
        query: $("visQuery").value.trim() || null,
        numResults: 10,
        deep: $("visDeep").checked,
        includeText: $("visFulltext").checked,
        model: $("globalModelSelect").value || null,
      }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "Visual search failed");
    $("visJsonCode").textContent = JSON.stringify(d, null, 2);
    $("visMetrics").innerHTML = `<span class="badge-neutral">${(d.results || []).length} sources</span> <span class="badge-neutral mono">${d.latency_ms || 0} ms</span>`;
    $("visOutVisual").innerHTML =
      renderForensicCardHtml(d.visual_analysis, true) +
      (d.results || []).map((it, i) => renderResultCardHtml(it, i, $("visFulltext").checked)).join("");
  } catch (e) {
    $("visMetrics").innerHTML = `<span style="color:var(--danger)">${esc(e.message)}</span>`;
  } finally {
    $("visGoBtn").disabled = false;
  }
}

window.handoffVisualToAgent = async () => {
  const img = state.visImageDataUrl || $("visImageUrl").value.trim();
  const focus = $("visQuery").value.trim();
  await navigateTo("/playground/agent");
  if (img) {
    state.chatImages = [{ dataUrl: img, name: "visual.jpg" }];
    renderChatAttachments();
  }
  $("agentInput").value = focus || "请结合这张照片的所有视觉线索、文字水印和元数据，全面深挖并总结它的背景与一手权威出处。";
  runAgentTurn();
};

/* ------------------------------------------------------------------ 11. Overlays: Drilldown, Citations, Lightbox, Command Palette */
window.openLightbox = (imgUrl, caption = "", sourceUrl = "") => {
  $("lbImg").src = imgUrl;
  $("lbCaption").innerHTML = esc(caption) + (sourceUrl ? ` · <a href="${esc(sourceUrl)}" target="_blank" rel="noopener" style="color:#93c5fd">Open source ↗</a>` : "");
  $("lightbox").classList.remove("hidden");
};

window.showCitePopover = (ev, turnPrefix, n) => {
  const src = (state.turnSourcesMap[turnPrefix] || []).find((row, i) => (row.source_id || i + 1) === n);
  if (!src) return;
  const pop = $("citePopover");
  const dom = domainOf(src.url);
  const snip = (src.highlights && src.highlights[0]) || src.snippet || "";
  pop.innerHTML = `<div class="cp-dom"><span class="src-num">${esc(n)}</span><span>${esc(dom)}</span></div><div class="cp-title">${esc(src.title || src.url)}</div>${snip ? `<div class="cp-snip">${esc(snip)}</div>` : ""}`;
  pop.classList.remove("hidden");
  const rect = ev.target.getBoundingClientRect();
  pop.style.left = `${Math.min(window.innerWidth - 326, Math.max(12, rect.left - 80))}px`;
  pop.style.top = `${Math.max(10, rect.top > 150 ? rect.top - pop.offsetHeight - 8 : rect.bottom + 8)}px`;
};
window.hideCitePopover = () => $("citePopover")?.classList.add("hidden");
window.focusSourceCard = (cardId, fallbackUrl) => {
  window.hideCitePopover();
  const el = document.getElementById(cardId);
  if (el) {
    el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    el.classList.add("highlight-flash");
    setTimeout(() => el.classList.remove("highlight-flash"), 1300);
  } else if (fallbackUrl) window.open(fallbackUrl, "_blank", "noopener");
};

window.openDrilldown = async (url, pushHistory = true) => {
  if (!url) return;
  if (pushHistory) state.drillStack.push(url);
  $("drillBackdrop").classList.remove("hidden");
  $("drillDrawer").classList.remove("hidden");
  $("ddBackBtn").classList.toggle("hidden", state.drillStack.length <= 1);
  $("ddBody").innerHTML = `<div style="display:flex;align-items:center;gap:10px"><span class="spin"></span><span>Crawling &amp; parsing ${esc(url)}…</span></div>`;
  try {
    const r = await fetch("/drilldown", {
      method: "POST",
      headers: playgroundHeaders(),
      body: JSON.stringify({ url, maxSubpages: 4, summarize: true }),
    });
    const d = await r.json();
    if (!r.ok) throw new Error(d.detail || "Drilldown failed");
    const p = d.page || {};
    $("ddBody").innerHTML = `
      <div class="dd-section">
        <div class="muted mono">${esc(domainOf(p.url))} · ${d.latency_ms}ms</div>
        <h3 style="margin:6px 0">${esc(p.title || p.url)}</h3>
        <a href="${esc(p.url)}" target="_blank" rel="noopener" class="mono" style="font-size:11.5px;word-break:break-all">${esc(p.url)} ↗</a>
      </div>
      ${d.summary ? `<div class="dd-section"><h4>AI Summary</h4><div class="md-body">${renderMarkdown(d.summary)}</div></div>` : ""}
      ${renderAssetBoxHtml(p.media, p.links?.citations)}
      <div class="dd-section"><h4>Extracted Text (${(p.text || "").length.toLocaleString()} chars)</h4><div style="white-space:pre-wrap;font-size:12.5px;max-height:340px;overflow:auto;color:var(--text-soft)">${esc(p.text || "")}</div></div>
    `;
  } catch (e) {
    $("ddBody").innerHTML = `<div class="dim">${esc(e.message)}</div>`;
  }
};

function closeDrilldown() {
  state.drillStack = [];
  $("drillBackdrop").classList.add("hidden");
  $("drillDrawer").classList.add("hidden");
}

function openMcpModal() {
  const origin = location.origin;
  const key = activeSecretOrPlaceholder();
  $("mcpModalJson").textContent = JSON.stringify(
    { mcpServers: { wideseek: { url: `${origin}/mcp`, headers: { Authorization: `Bearer ${key}` } } } },
    null,
    2
  );
  $("mcpModalOpenai").textContent = `from openai import OpenAI

client = OpenAI(base_url="${origin}/v1", api_key="${key}")
res = client.chat.completions.create(
    model="wideseek-agent",
    messages=[{"role": "user", "content": "Compare vLLM and SGLang with primary citations"}],
)
print(res.choices[0].message.content)`;
  $("mcpModalBackdrop").classList.remove("hidden");
}

function openCommandPalette() {
  $("cmdModalBackdrop").classList.remove("hidden");
  $("cmdSearchInput").value = "";
  renderCommandList("");
  $("cmdSearchInput").focus();
}

function renderCommandList(filter) {
  const q = (filter || "").toLowerCase();
  const allRoutes = [
    ...Object.entries(ROUTE_META),
    ["/docs", { title: "Docs", sub: "Developer usage & API integration guides" }],
  ];
  const entries = allRoutes.filter(
    ([path, m]) => !q || m.title.toLowerCase().includes(q) || m.sub.toLowerCase().includes(q) || path.includes(q)
  );
  $("cmdListBody").innerHTML = entries
    .map(
      ([path, m]) => `<button type="button" class="sb-item cmd-jump" data-to="${esc(path)}" style="padding:8px 10px">
        <span style="font-weight:600">${esc(m.title)}</span>
        <span class="muted">${esc(m.sub)}</span>
      </button>`
    )
    .join("");
  $("cmdListBody").querySelectorAll(".cmd-jump").forEach((b) => {
    b.addEventListener("click", () => {
      $("cmdModalBackdrop").classList.add("hidden");
      navigateTo(b.dataset.to);
    });
  });
}

async function initEngineMetadata() {
  try {
    const [rm, rp] = await Promise.all([fetch("/models"), fetch("/providers")]);
    const provCnt = rp.ok ? ((await rp.json()) || []).length : 0;
    if (rm.ok) {
      const mj = await rm.json();
      if (mj.configured) {
        const active = mj.active_model || mj.models?.[0]?.id || "Ready";
        $("engineStatusBadge").textContent = `${active.slice(0, 20)} · ${provCnt} providers`;
        const models = mj.models || [];
        if (models.length > 1) {
          const sel = $("globalModelSelect");
          sel.innerHTML = models.map((m) => `<option value="${esc(m.id)}" ${m.id === active ? "selected" : ""}>${esc(m.display_name || m.id)}</option>`).join("");
          sel.classList.remove("hidden");
        }
      } else {
        $("engineStatusBadge").textContent = `Search Only · ${provCnt} providers`;
      }
    }
  } catch {}
}

/* ------------------------------------------------------------------ Event Bindings & Bootstrap */
document.addEventListener("DOMContentLoaded", async () => {
  initTheme();
  window.WideSeekPublic?.init();
  window.WideSeekDocs?.init();
  initEngineMetadata();

  window.addEventListener("storage", (event) => {
    if (event.key === AUTH_CHANGE && event.newValue !== (state.user?.id || "")) location.reload();
  });
  await fetchAuthState();
  loadSessions();
  await navigateTo(resolveInitialPath(), { push: false });
  window.addEventListener("pageshow", (event) => {
    if (event.persisted) location.reload();
  });
  window.addEventListener("popstate", () => navigateTo(location.pathname + location.search, { push: false }));

  // Intercept `[data-spa-nav]` links globally
  document.addEventListener("click", (e) => {
    const navEl = e.target.closest("[data-spa-nav]");
    if (navEl) {
      e.preventDefault();
      navigateTo(navEl.getAttribute("data-spa-nav"));
      return;
    }
    if (!e.target.closest(".row-menu-wrap") && state.openActionMenuId) {
      state.openActionMenuId = null;
      renderKeysTable();
    }
    if (!e.target.closest(".sb-bottom")) {
      $("sbUserMenu")?.classList.add("hidden");
    }
  });

  // Sidebar items & Collapse
  const compact = window.matchMedia("(max-width: 760px)");
  const setSidebarCollapsed = (closed) => {
    $("exaSidebar").classList.toggle("collapsed", closed);
    $("expandSbBtn").classList.toggle("hidden", !closed);
  };
  const setCompactLayout = () => {
    setSidebarCollapsed(compact.matches);
    $("agentHistoryRail").classList.toggle("collapsed", compact.matches);
  };
  setCompactLayout();
  compact.addEventListener("change", setCompactLayout);
  document.querySelectorAll(".sb-item[data-route]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (compact.matches) setSidebarCollapsed(true);
      navigateTo(btn.dataset.route);
    });
  });
  $("collapseSbBtn").addEventListener("click", () => setSidebarCollapsed(true));
  $("expandSbBtn").addEventListener("click", () => setSidebarCollapsed(false));
  $("sbTeamBtn").addEventListener("click", () => navigateTo("/team-settings"));
  $("sbOpenMcpBtn").addEventListener("click", openMcpModal);
  $("sbFindBtn").addEventListener("click", openCommandPalette);

  // User Account Menu & OIDC Logout
  $("sbUserBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    $("sbUserMenu").classList.toggle("hidden");
  });
  $("menuToggleThemeBtn").addEventListener("click", toggleTheme);
  $("menuGoWebsiteBtn").addEventListener("click", () => {
    $("sbUserMenu").classList.add("hidden");
    navigateTo("/");
  });
  $("menuTeamSettingsBtn").addEventListener("click", () => {
    $("sbUserMenu").classList.add("hidden");
    navigateTo("/team-settings");
  });
  $("menuLogoutBtn").addEventListener("click", async () => {
    $("sbUserMenu").classList.add("hidden");
    try {
      const r = await fetch("/auth/logout", { method: "POST" });
      if (!r.ok) return;
      const j = await r.json().catch(() => ({}));
      publishAuthOwner("");
      location.replace(j.logout_url || "/");
    } catch {}
  });

  // Topbar actions
  $("topbarAiChatBtn").addEventListener("click", () => navigateTo("/playground/agent"));
  $("homeChatHistBtn").addEventListener("click", () => navigateTo("/playground/agent"));
  $("copyForAiBtn").addEventListener("click", (e) => {
    const key = activeSecretOrPlaceholder();
    const spec = `Use WideSeek API (${location.origin}) with header "x-api-key: ${key}".\nActive endpoint for ${state.route}: see ${location.origin}/docs`;
    copyText(spec, e.currentTarget);
  });

  // Home interactions
  $("homeAskForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const q = $("homeAskInput").value.trim();
    if (!q) return;
    $("homeAskInput").value = "";
    await navigateTo("/playground/agent");
    $("agentInput").value = q;
    runAgentTurn();
  });
  $("homeAskInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      $("homeAskForm").requestSubmit();
    }
  });
  $("homePhotoJumpBtn").addEventListener("click", () => navigateTo("/playground/visual"));
  document.querySelectorAll(".home-chip").forEach((chip) => {
    chip.addEventListener("click", async () => {
      if (chip.dataset.homeNav) return navigateTo(chip.dataset.homeNav);
      if (chip.dataset.homeQ) {
        await navigateTo("/playground/agent");
        $("agentInput").value = chip.dataset.homeQ;
        runAgentTurn();
      }
    });
  });
  $("homeRevealKeyBtn").addEventListener("click", async () => {
    if (!state.defaultKey) return;
    if (state.homeKeyVisible) {
      state.homeKeyVisible = false;
      renderHomeKeyBox();
      return;
    }
    try {
      await ensureRevealedKey(state.defaultKey.id);
      state.homeKeyVisible = true;
      renderHomeKeyBox();
      renderHomeBuildSnippet();
    } catch (err) {
      alert(err.message);
    }
  });
  $("homeCopyKeyBtn").addEventListener("click", async (e) => {
    if (!state.defaultKey) return;
    const btn = e.currentTarget;
    try {
      const raw = await ensureRevealedKey(state.defaultKey.id);
      copyText(raw, btn);
      renderHomeBuildSnippet();
    } catch (err) {
      alert(err.message);
    }
  });
  document.querySelectorAll("#homeBuildTabs .u-tab").forEach((b) => {
    b.addEventListener("click", () => {
      state.homeBuildTab = b.dataset.hb;
      document.querySelectorAll("#homeBuildTabs .u-tab").forEach((x) => x.classList.toggle("active", x === b));
      renderHomeBuildSnippet();
    });
  });
  $("homeCopyBuildBtn").addEventListener("click", (e) => copyText($("homeBuildCode").textContent, e.currentTarget));

  // Search Playground
  $("pgSearchForm").addEventListener("submit", runPlaygroundSearch);
  document.querySelectorAll(".pg-preset").forEach((b) => {
    b.addEventListener("click", () => {
      $("pgQuery").value = b.dataset.q;
      state.pgMode = b.dataset.mode || "auto";
      document.querySelectorAll("#pgModeGroup .stype-card").forEach((c) => c.classList.toggle("active", c.dataset.val === state.pgMode));
      runPlaygroundSearch();
    });
  });
  document.querySelectorAll("#pgModeGroup .stype-card").forEach((c) => {
    c.addEventListener("click", () => {
      state.pgMode = c.dataset.val;
      document.querySelectorAll("#pgModeGroup .stype-card").forEach((x) => x.classList.toggle("active", x === c));
      updateSearchCodeSnippet();
    });
  });
  $("pgNumDec").addEventListener("click", () => {
    state.pgNum = Math.max(1, state.pgNum - 2);
    $("pgNumVal").textContent = String(state.pgNum);
    updateSearchCodeSnippet();
  });
  $("pgNumInc").addEventListener("click", () => {
    state.pgNum = Math.min(30, state.pgNum + 2);
    $("pgNumVal").textContent = String(state.pgNum);
    updateSearchCodeSnippet();
  });
  document.querySelectorAll("#pgTimeGroup .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.pgTimeDays = b.dataset.days || "";
      document.querySelectorAll("#pgTimeGroup .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
      updateSearchCodeSnippet();
    });
  });
  ["pgQuery", "pgHighlights", "pgFulltext", "pgMedia", "pgDedup", "pgStrict", "pgSubpages", "pgLivecrawl", "pgCategory", "pgIncludeDomains", "pgExcludeDomains"].forEach((id) => {
    $(id)?.addEventListener("input", updateSearchCodeSnippet);
    $(id)?.addEventListener("change", updateSearchCodeSnippet);
  });
  $("pgResetBtn").addEventListener("click", () => {
    state.pgMode = "auto"; state.pgNum = 10; state.pgTimeDays = "";
    $("pgNumVal").textContent = "10";
    $("pgCategory").value = ""; $("pgIncludeDomains").value = ""; $("pgExcludeDomains").value = "";
    $("pgHighlights").checked = true; $("pgFulltext").checked = false; $("pgDedup").checked = true; $("pgStrict").checked = true;
    document.querySelectorAll("#pgModeGroup .stype-card").forEach((c) => c.classList.toggle("active", c.dataset.val === "auto"));
    document.querySelectorAll("#pgTimeGroup .seg-pill").forEach((b) => b.classList.toggle("active", !b.dataset.days));
    updateSearchCodeSnippet();
  });
  document.querySelectorAll(".pg-main-tab").forEach((b) => {
    b.addEventListener("click", () => { state.pgMainTab = b.dataset.pgtab; syncSearchTabs(); });
  });
  document.querySelectorAll("#pgOutSubTabs .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.pgOutSub = b.dataset.out;
      document.querySelectorAll("#pgOutSubTabs .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
      syncSearchTabs();
    });
  });
  document.querySelectorAll("#pgCodeSubTabs .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.pgCodeLang = b.dataset.lang;
      document.querySelectorAll("#pgCodeSubTabs .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
      updateSearchCodeSnippet();
    });
  });
  $("pgCopyJsonBtn").addEventListener("click", (e) => copyText($("pgJsonCode").textContent, e.currentTarget));
  $("pgCopyCodeBtn").addEventListener("click", (e) => copyText($("pgLiveCode").textContent, e.currentTarget));

  // Agent Playground
  $("newChatBtn").addEventListener("click", () => createNewSession(true));
  $("toggleAgentHistBtn").addEventListener("click", () => $("agentHistoryRail").classList.toggle("collapsed"));
  $("agentForm").addEventListener("submit", runAgentTurn);
  $("agentInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); runAgentTurn(); }
  });
  $("stopBtn").addEventListener("click", () => state.abortCtrl?.abort());
  $("chatAttachBtn").addEventListener("click", () => $("chatImageInput").click());
  $("chatImageInput").addEventListener("change", (e) => { addChatImageFiles(e.target.files); e.target.value = ""; });
  document.querySelectorAll("#agentEffortBar .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      state.agentMode = b.dataset.agentMode;
      document.querySelectorAll("#agentEffortBar .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
    });
  });

  // Contents Playground
  $("ctSampleBtn").addEventListener("click", () => {
    $("ctUrlsInput").value = "https://docs.python.org/3/whatsnew/3.13.html";
    updateContentsCodeSnippet();
  });
  $("ctRunBtn").addEventListener("click", runContentsPlayground);
  document.querySelectorAll("#ctTabBar .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      const t = b.dataset.ctout;
      document.querySelectorAll("#ctTabBar .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
      $("ctOutVisual").classList.toggle("hidden", t !== "visual");
      $("ctOutJson").classList.toggle("hidden", t !== "json");
      $("ctOutCode").classList.toggle("hidden", t !== "code");
      if (t === "code") updateContentsCodeSnippet();
    });
  });
  $("ctCopyJsonBtn").addEventListener("click", (e) => copyText($("ctJsonCode").textContent, e.currentTarget));
  $("ctCopyCodeBtn").addEventListener("click", (e) => copyText($("ctLiveCode").textContent, e.currentTarget));

  // Answer Playground
  $("ansRunBtn").addEventListener("click", runAnswerPlayground);
  document.querySelectorAll("#ansTabBar .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      const t = b.dataset.ansout;
      document.querySelectorAll("#ansTabBar .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
      $("ansOutVisual").classList.toggle("hidden", t !== "visual");
      $("ansOutJson").classList.toggle("hidden", t !== "json");
      $("ansOutCode").classList.toggle("hidden", t !== "code");
      if (t === "code") updateAnswerCodeSnippet();
    });
  });
  $("ansCopyJsonBtn").addEventListener("click", (e) => copyText($("ansJsonCode").textContent, e.currentTarget));
  $("ansCopyCodeBtn").addEventListener("click", (e) => copyText($("ansLiveCode").textContent, e.currentTarget));

  // Visual Search Playground
  const dz = $("visDropzone");
  dz.addEventListener("click", () => $("visFileInput").click());
  $("visFileInput").addEventListener("change", (e) => e.target.files?.[0] && setVisualFile(e.target.files[0]));
  ["dragenter", "dragover"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag-over"); }));
  ["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => {
    e.preventDefault(); dz.classList.remove("drag-over");
    if (ev === "drop" && e.dataTransfer?.files?.[0]) setVisualFile(e.dataTransfer.files[0]);
  }));
  $("visClearBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    state.visImageDataUrl = null;
    $("visPreviewWrap").classList.add("hidden");
    $("visDropPlaceholder").classList.remove("hidden");
  });
  $("visGoBtn").addEventListener("click", runVisualSearch);
  document.querySelectorAll("#visViewSwitch .seg-pill").forEach((b) => {
    b.addEventListener("click", () => {
      const t = b.dataset.visOut;
      document.querySelectorAll("#visViewSwitch .seg-pill").forEach((x) => x.classList.toggle("active", x === b));
      $("visOutVisual").classList.toggle("hidden", t !== "visual");
      $("visOutJson").classList.toggle("hidden", t !== "json");
    });
  });
  $("visCopyJsonBtn").addEventListener("click", (e) => copyText($("visJsonCode").textContent, e.currentTarget));

  // Global Clipboard Image Paste
  document.addEventListener("paste", (e) => {
    const imgFiles = Array.from(e.clipboardData?.items || []).filter((it) => it.type.startsWith("image/")).map((it) => it.getAsFile()).filter(Boolean);
    if (!imgFiles.length) return;
    if (state.route === "/playground/visual") setVisualFile(imgFiles[0]);
    else if (state.route === "/playground/agent") addChatImageFiles(imgFiles);
  });

  // Usage Page controls
  document.querySelectorAll("#usageModeBar .um-btn").forEach((b) => {
    b.addEventListener("click", () => {
      state.usageMode = b.dataset.umode;
      document.querySelectorAll("#usageModeBar .um-btn").forEach((x) => x.classList.toggle("active", x === b));
      if (state.usageData) renderUsageView(state.usageData);
    });
  });
  document.querySelectorAll("#usgBreakTabs .u-tab").forEach((b) => {
    b.addEventListener("click", () => {
      state.usageBreakTab = b.dataset.bktab;
      document.querySelectorAll("#usgBreakTabs .u-tab").forEach((x) => x.classList.toggle("active", x === b));
      if (state.usageData) renderUsageBreakdown(state.usageData.breakdown || {}, state.usageMode === "spend");
    });
  });
  ["usgFilterEndpoint", "usgFilterKey", "usgFilterMember", "usgStartDate", "usgEndDate"].forEach((id) => {
    $(id)?.addEventListener("change", loadUsageAnalytics);
  });
  document.querySelectorAll(".usg-csv-btn").forEach((b) => {
    b.addEventListener("click", () => {
      const kind = b.dataset.csv === "volume" && state.usageMode === "spend" ? "spend" : b.dataset.csv;
      const qs = new URLSearchParams({
        kind,
        start_date: $("usgStartDate").value || "",
        end_date: $("usgEndDate").value || "",
        endpoint: $("usgFilterEndpoint").value || "all",
        api_key_id: $("usgFilterKey").value || "all",
        member_id: $("usgFilterMember").value || "all",
      });
      window.open(`/api/console/usage/export?${qs}`, "_blank");
    });
  });

  // Request History controls
  document.querySelectorAll("#reqWindowBar .seg-pill").forEach((b) => {
    b.addEventListener("click", () => { state.reqWindow = b.dataset.win; loadRequestHistory(); });
  });
  document.querySelectorAll("#reqEndpointTabs .u-tab").forEach((b) => {
    b.addEventListener("click", () => { state.reqEndpoint = b.dataset.reqep; loadRequestHistory(); });
  });
  ["reqFilterSource", "reqFilterStatus", "reqFilterType", "reqFilterKey"].forEach((id) => {
    $(id)?.addEventListener("change", loadRequestHistory);
  });
  let reqTimer = null;
  $("reqSearchInput").addEventListener("input", () => {
    clearTimeout(reqTimer);
    reqTimer = setTimeout(loadRequestHistory, 240);
  });
  $("reqRefreshBtn").addEventListener("click", loadRequestHistory);
  $("closeReqDrawerBtn").addEventListener("click", closeRequestDrawer);
  $("reqDrawerBackdrop").addEventListener("click", closeRequestDrawer);

  // API Keys controls
  $("copyTeamIdBtn").addEventListener("click", (e) => copyText($("keysTeamId").textContent, e.currentTarget));
  $("openCreateKeyBtn").addEventListener("click", () => openKeyModal(null));
  $("closeKeyModalBtn").addEventListener("click", closeKeyModal);
  $("cancelKeyModalBtn").addEventListener("click", closeKeyModal);
  $("keyModalBackdrop").addEventListener("click", (e) => e.target === $("keyModalBackdrop") && closeKeyModal());
  $("keyModalForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const editId = $("keyModalId").value.trim();
    const payload = {
      name: $("keyModalName").value.trim(),
      qpsLimit: Number($("keyModalQps").value || 10),
      quotaTotal: $("keyModalQuota").value ? Number($("keyModalQuota").value) : null,
    };
    const r = await fetch(editId ? `/api/console/keys/${encodeURIComponent(editId)}` : "/api/console/keys", {
      method: editId ? "PATCH" : "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (r.ok) {
      const j = await r.json();
      if (j.key) state.revealedKeys[j.id] = j.key;
      closeKeyModal();
      await loadApiKeys();
      if (j.key) {
        const created = state.keysList.find((x) => x.id === j.id);
        if (created) { created._visible = true; renderKeysTable(); }
      }
    }
  });

  // Team Rename
  $("teamRenameForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const name = $("teamNameInput").value.trim();
    if (!name) return;
    const r = await fetch("/api/console/team", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ teamName: name }),
    });
    if (r.ok) {
      const j = await r.json();
      if (j.user) { state.user = j.user; syncUserChrome(); }
    }
  });

  // Drawers, Modals & Keyboard shortcuts
  $("ddCloseBtn").addEventListener("click", closeDrilldown);
  $("drillBackdrop").addEventListener("click", closeDrilldown);
  $("ddBackBtn").addEventListener("click", () => {
    if (state.drillStack.length > 1) {
      state.drillStack.pop();
      window.openDrilldown(state.drillStack[state.drillStack.length - 1], false);
    }
  });
  $("closeMcpModalBtn").addEventListener("click", () => $("mcpModalBackdrop").classList.add("hidden"));
  $("mcpModalBackdrop").addEventListener("click", (e) => e.target === $("mcpModalBackdrop") && $("mcpModalBackdrop").classList.add("hidden"));
  document.querySelectorAll(".mcp-copy-btn").forEach((b) => {
    b.addEventListener("click", () => copyText($(b.dataset.target)?.textContent || "", b));
  });
  $("cmdModalBackdrop").addEventListener("click", (e) => e.target === $("cmdModalBackdrop") && $("cmdModalBackdrop").classList.add("hidden"));
  $("cmdSearchInput").addEventListener("input", (e) => renderCommandList(e.target.value));
  $("lbClose").addEventListener("click", () => $("lightbox").classList.add("hidden"));
  $("lightbox").addEventListener("click", (e) => e.target === $("lightbox") && $("lightbox").classList.add("hidden"));

  document.addEventListener("keydown", (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k" && state.authenticated) {
      e.preventDefault();
      openCommandPalette();
    } else if (e.key === "Escape") {
      closeRequestDrawer();
      closeDrilldown();
      closeKeyModal();
      $("mcpModalBackdrop").classList.add("hidden");
      $("cmdModalBackdrop").classList.add("hidden");
      $("lightbox").classList.add("hidden");
      $("sbUserMenu").classList.add("hidden");
      window.hideCitePopover();
    }
  });
});

// SSO callbacks arrive by full-page navigation. Publish the owner confirmed by /auth/me
// so already-open tabs reload their own histories and clear in-memory results and keys.
function publishAuthOwner(owner) {
  try {
    if (localStorage.getItem(AUTH_CHANGE) !== owner) localStorage.setItem(AUTH_CHANGE, owner);
  } catch {}
}

window.WideSeekApp = {
  navigateTo,
  getRevealedKey: () => activeSecretOrPlaceholder(),
  revealDefaultKey: () => (state.defaultKey ? ensureRevealedKey(state.defaultKey.id) : Promise.resolve(null)),
  async onAuthSuccess(nextPath = "/home") {
    const next = new URL(nextPath, location.origin);
    location.replace(next.origin === location.origin ? next.href : "/home");
  },
};
