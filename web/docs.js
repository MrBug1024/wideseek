/* ==========================================================================
   WideSeek Developer Documentation Center (/docs & /docs/:slug)
   Public Usage & Integration Guides Only — Zero Internal Endpoint Exposure
   ========================================================================== */
(function () {
  const escH = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  let activeSlug = "quickstart";
  let injectedKey = null;

  function currentKey() {
    if (injectedKey) return injectedKey;
    if (window.WideSeekApp?.getRevealedKey) {
      const k = window.WideSeekApp.getRevealedKey();
      if (k && k.startsWith("wsk_")) return k;
    }
    return "wsk_your_api_key";
  }

  function paramTable(rows) {
    return `<table class="docs-param-table">
      <thead>
        <tr>
          <th>参数名</th>
          <th>类型</th>
          <th>必填</th>
          <th>说明</th>
        </tr>
      </thead>
      <tbody>
        ${rows
          .map(
            ([name, type, req, desc]) => `<tr>
              <td class="docs-pname">${escH(name)}</td>
              <td class="docs-ptype">${escH(type)}</td>
              <td class="docs-preq">${req ? "必填" : "可选"}</td>
              <td>${desc}</td>
            </tr>`
          )
          .join("")}
      </tbody>
    </table>`;
  }

  let codeBoxSeq = 0;
  function codeTabs(tabs) {
    const id = `dcb_${++codeBoxSeq}`;
    const buttons = tabs
      .map(
        (t, idx) =>
          `<button type="button" class="docs-cl-btn ${idx === 0 ? "active" : ""}" data-box="${id}" data-idx="${idx}">${escH(t.label)}</button>`
      )
      .join("");
    const panes = tabs
      .map(
        (t, idx) =>
          `<pre class="${idx === 0 ? "" : "hidden"}" data-pane="${id}_${idx}"><code>${escH(t.code)}</code></pre>`
      )
      .join("");
    return `<div class="docs-codebox" id="${id}">
      <div class="docs-codebox-bar">
        <div class="docs-code-tabs">${buttons}</div>
        <button type="button" class="btn-secondary btn-xs docs-copy-code" data-box="${id}">Copy</button>
      </div>
      ${panes}
    </div>`;
  }

  function buildCatalog() {
    const origin = location.origin;
    const key = currentKey();

    return [
      /* ==================== GROUP 1: GET STARTED ==================== */
      {
        slug: "quickstart",
        group: "快速开始",
        topGroup: "start",
        title: "平台概览与快速接入",
        navTitle: "平台概览与快速开始",
        lead: "WideSeek 是面向 AI Agent 与企业级智能应用的搜索引擎与数据基础设施，提供多源并发检索、同源权威去重、句级高亮提取、多跳深度研究与多模态视觉溯源能力。",
        keywords: "quickstart overview 快速开始 接入 概览 安装 python curl typescript",
        render: () => `
          <h2 id="qs-core">核心能力一览</h2>
          <p>与传统面向人类点击设计的关键词搜索不同，WideSeek 针对大模型上下文窗口（Context Window）的信噪比与 Token 效率进行了端到端重构：</p>
          <ul>
            <li><strong>智能意图与 26 垂类路由</strong>：自动识别技术文档、学术论文、开源代码、公司财报、新闻动态等意图，并发调度最权威的数据源。</li>
            <li><strong>同源转载指纹去重（Canonical Deduplication）</strong>：自动识别并折叠全网洗稿、采集站与镜像转载，优先保留官方文档、arXiv/DOI 原文与上游 GitHub 仓库。</li>
            <li><strong>查询聚焦句级高亮（Highlights）</strong>：剥离网页广告、导航栏与无关段落，仅返回与查询高度相关的证据片段，平均节省 90%+ LLM 输入 Token。</li>
            <li><strong>全生态标准兼容</strong>：同时提供 RESTful API（<code>/v1/*</code>）、OpenAI SDK 无缝兼容接口（<code>/v1/chat/completions</code>）与原生 MCP Server（<code>/mcp</code>）。</li>
          </ul>

          <h2 id="qs-steps">三步完成接入</h2>
          <ol>
            <li><strong>登录控制台</strong>：使用公司内部人和统一认证账号（<code>sso.rhdata.cn</code>）登录 WideSeek 控制台。</li>
            <li><strong>获取 API Key</strong>：在控制台 <strong>Home</strong> 或 <strong>API Keys</strong> 页面复制默认密钥（以 <code>wsk_</code> 开头），或新建业务专属密钥并配置 QPS 限额。</li>
            <li><strong>发起首次调用</strong>：所有接口统一使用 Base URL <code>${escH(origin)}</code>，通过请求头 <code>x-api-key</code> 或 <code>Authorization: Bearer</code> 传入密钥。</li>
          </ol>

          <h2 id="qs-first-call">发起第一条检索请求</h2>
          ${codeTabs([
            {
              label: "Python",
              code: `import httpx

resp = httpx.post(
    "${origin}/v1/search",
    headers={"x-api-key": "${key}"},
    json={
        "query": "vLLM PagedAttention architecture paper and docs",
        "type": "auto",
        "numResults": 5,
        "dedupCanonical": True,
        "strictFilter": True,
        "contents": {
            "highlights": {"maxCharacters": 320}
        },
    },
    timeout=30.0,
)
data = resp.json()
for item in data["results"]:
    print(f"[{item['score']:.2f}] {item['title']} -> {item['url']}")`,
            },
            {
              label: "TypeScript",
              code: `const response = await fetch("${origin}/v1/search", {
  method: "POST",
  headers: {
    "Content-Type": "application/json",
    "x-api-key": "${key}",
  },
  body: JSON.stringify({
    query: "vLLM PagedAttention architecture paper and docs",
    type: "auto",
    numResults: 5,
    dedupCanonical: true,
    contents: { highlights: { maxCharacters: 320 } },
  }),
});

const { results } = await response.json();
console.log(results);`,
            },
            {
              label: "cURL",
              code: `curl -X POST "${origin}/v1/search" \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -d '{
    "query": "vLLM PagedAttention architecture paper and docs",
    "type": "auto",
    "numResults": 5,
    "dedupCanonical": true,
    "contents": { "highlights": { "maxCharacters": 320 } }
  }'`,
            },
          ])}

          <div class="docs-callout">
            <strong>在线可视化联调：</strong>在编写代码前，您可以直接前往控制台 <strong>API Playground</strong> 在线调整过滤参数、预览返回结构并一键生成对应语言的调用代码。
          </div>
        `,
      },

      {
        slug: "authentication",
        group: "快速开始",
        topGroup: "start",
        title: "身份鉴权与密钥管理",
        navTitle: "身份鉴权 (Authentication)",
        lead: "所有对外业务 API 与 MCP 工具调用均采用基于 API Key（wsk_ 前缀）的无状态鉴权机制，支持细粒度速率限制与无感密钥轮换。",
        keywords: "authentication api key wsk bearer x-api-key 鉴权 密钥 轮换 rotate",
        render: () => `
          <h2 id="auth-headers">支持的鉴权传参方式</h2>
          <p>服务端同时支持以下两种标准 HTTP 请求头格式（任选其一即可）：</p>
          ${paramTable([
            ["x-api-key", "Header", true, "推荐方式（原生兼容 Exa SDK 习惯），例如：<code>x-api-key: wsk_xxxxxx</code>。"],
            ["Authorization", "Header", true, "标准 Bearer 令牌方式（兼容 OpenAI SDK 与 MCP 客户端），例如：<code>Authorization: Bearer wsk_xxxxxx</code>。"],
          ])}

          ${codeTabs([
            {
              label: "Header: x-api-key",
              code: `curl -X POST "${origin}/v1/search" \\
  -H "x-api-key: ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"query": "Python 3.13 PEP 703"}'`,
            },
            {
              label: "Header: Bearer",
              code: `curl -X POST "${origin}/v1/search" \\
  -H "Authorization: Bearer ${key}" \\
  -H "Content-Type: application/json" \\
  -d '{"query": "Python 3.13 PEP 703"}'`,
            },
          ])}

          <h2 id="auth-best-practices">企业安全最佳实践</h2>
          <ul>
            <li><strong>按服务拆分独立 Key</strong>：建议为不同业务线或 Agent 应用分别创建独立的 API Key（如 <code>crm-enrichment-prod</code>、<code>coding-agent-dev</code>），以便在 <strong>Usage</strong> 与 <strong>Requests</strong> 面板中按 Key 独立统计流量与排查异常。</li>
            <li><strong>禁止前端硬编码</strong>：请始终通过后端环境变量（如 <code>WIDESEEK_CLIENT_KEY</code>）注入密钥，切勿提交至 Git 代码库或暴露在公网浏览器脚本中。</li>
            <li><strong>定期无感轮换（Rotate）</strong>：当发生人员变动或疑似泄露时，可在控制台 <strong>API Keys</strong> 页面点击操作菜单中的 <code>Rotate</code> 立即生成新密钥并使旧密钥失效。</li>
          </ul>
        `,
      },

      /* ==================== GROUP 2: CORE API REFERENCE ==================== */
      {
        slug: "search",
        group: "核心接口参考",
        topGroup: "api",
        method: "POST",
        endpoint: "/v1/search",
        playground: "/playground/search",
        title: "全网智能检索 (Search API)",
        navTitle: "全网智能检索",
        lead: "按查询语义并发调度多路检索引擎与权威直连源，支持同源转载折叠、严格相关性过滤、域名/时间窗口约束以及句级高亮提取。",
        keywords: "search /v1/search 检索 auto fast deep neural highlights dedupCanonical includeDomains category",
        render: () => `
          <h2 id="sr-modes">检索模式选型 (<code>type</code>)</h2>
          ${paramTable([
            ["auto", "默认推荐 (~1s)", false, "智能分析中英文查询意图与垂类，融合多源召回 + 同源权威去重 + 语义分级重排，兼顾精度与响应速度。"],
            ["fast", "极速模式 (~200-500ms)", false, "跳过重型大模型重排，采用词法相关性评分与快速指纹去重，适合高并发实时对话补全。"],
            ["deep", "深度多跳 (4–15s)", false, "自动拆解复合子查询 -> 首跳抓取高价值原页并提取上游引用链 -> 二跳追踪一手论文/官方文档 -> 交叉去重合并。"],
            ["neural", "本地索引检索", false, "仅在已沉淀的本地 Qdrant 向量与 BM25 混合知识库中检索，零外部网络请求。"],
          ])}

          <h2 id="sr-params">请求体参数说明 (JSON Body)</h2>
          ${paramTable([
            ["query", "string", true, "自然语言问题、实体名称或技术关键词查询。"],
            ["type", "string", false, "检索模式：<code>auto</code>（默认）、<code>fast</code>、<code>deep</code>、<code>neural</code>。"],
            ["numResults", "integer", false, "返回结果条数，默认 <code>10</code>，最大支持 <code>50</code>。"],
            ["category", "string", false, "限定垂类路由（如 <code>research paper</code>、<code>github</code>、<code>documentation</code>、<code>news</code>、<code>finance</code> 等，详见 26 垂类枚举表）。"],
            ["dedupCanonical", "boolean", false, "默认 <code>true</code>。自动折叠同源转载与采集镜像站，仅保留权威首发来源。"],
            ["strictFilter", "boolean", false, "默认 <code>true</code>。启用严格相关性门控，剔除偏题与低信息量噪音页。"],
            ["includeDomains", "string[]", false, "白名单域名列表，例如 <code>[\"arxiv.org\", \"github.com\"]</code>。"],
            ["excludeDomains", "string[]", false, "黑名单排除域名列表，例如 <code>[\"csdn.net\", \"baijiahao.baidu.com\"]</code>。"],
            ["startPublishedDate", "string", false, "起始发布日期（ISO <code>YYYY-MM-DD</code>），仅保留该日期之后发布的内容。"],
            ["endPublishedDate", "string", false, "截止发布日期（ISO <code>YYYY-MM-DD</code>）。"],
            ["contents", "object", false, "附加内容提取配置：<code>{\"highlights\": {\"maxCharacters\": 320}, \"text\": {\"maxCharacters\": 3000}, \"media\": true, \"links\": true}</code>。"],
            ["subpages", "integer", false, "对命中结果额外抓取的站内关联子页数量（默认 <code>0</code>）。"],
            ["livecrawl", "string", false, "实时抓取策略：<code>fallback</code>（默认，缓存未命中时抓取）、<code>preferred</code>（强制实时抓取）、<code>never</code>。"],
          ])}

          <h2 id="sr-example">调用示例</h2>
          ${codeTabs([
            {
              label: "Python",
              code: `import httpx

resp = httpx.post(
    "${origin}/v1/search",
    headers={"x-api-key": "${key}"},
    json={
        "query": "Python 3.13 free-threaded GIL PEP 703",
        "type": "auto",
        "numResults": 8,
        "category": "documentation",
        "excludeDomains": ["csdn.net"],
        "contents": {
            "highlights": {"maxCharacters": 320},
            "text": False,
        },
    },
)
print(resp.json())`,
            },
            {
              label: "cURL",
              code: `curl -X POST "${origin}/v1/search" \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -d '{
    "query": "Python 3.13 free-threaded GIL PEP 703",
    "type": "auto",
    "numResults": 8,
    "category": "documentation",
    "contents": { "highlights": { "maxCharacters": 320 } }
  }'`,
            },
          ])}

          <h2 id="sr-resp">响应结构示例</h2>
          ${codeTabs([
            {
              label: "Response JSON",
              code: `{
  "requestId": "req_8a91d40c2f1b7e03",
  "query": "Python 3.13 free-threaded GIL PEP 703",
  "searchType": "auto",
  "latencyMs": 412,
  "totalCandidates": 34,
  "dedupedCount": 9,
  "filteredNoiseCount": 6,
  "results": [
    {
      "title": "What's New In Python 3.13 — Free-threaded CPython",
      "url": "https://docs.python.org/3/whatsnew/3.13.html",
      "score": 0.97,
      "category": "documentation",
      "published_date": "2024-10-07",
      "highlights": [
        "CPython 3.13 introduces experimental support for running with the global interpreter lock (GIL) disabled (PEP 703)."
      ],
      "authority": { "tier": "official", "label": "Official Docs" },
      "duplicate_count": 6,
      "also_seen_on": ["realpython.com", "cnblogs.com"]
    }
  ]
}`,
            },
          ])}
        `,
      },

      {
        slug: "contents",
        group: "核心接口参考",
        topGroup: "api",
        method: "POST",
        endpoint: "/v1/contents",
        playground: "/playground/contents",
        title: "网页正文提取与深度下钻 (Contents & Drilldown)",
        navTitle: "网页正文提取",
        lead: "给定已知的一个或多个 URL，直接并发提取去噪后的结构化正文、聚焦高亮、媒体资源、引用外链以及站内关联子页面。",
        keywords: "contents drilldown /v1/contents /v1/drilldown 抓取 正文 提取 markdown subpages",
        render: () => `
          <h2 id="ct-batch">1. 批量网页提取 <code>POST /v1/contents</code></h2>
          <p>支持单次传入最多 <code>100</code> 个目标 URL 并发抓取并清洗正文：</p>
          ${paramTable([
            ["urls", "string[]", true, "待提取的完整 URL 列表（单次最多 100 个）。"],
            ["text", "boolean | object", false, "默认 <code>true</code>。也可传入 <code>{\"maxCharacters\": 5000}</code> 限制单页最大字符数。"],
            ["highlights", "boolean | object", false, "是否提取核心摘要句，可传 <code>{\"query\": \"关注主题\", \"maxCharacters\": 360}</code>。"],
            ["media", "boolean", false, "默认 <code>true</code>。同时提取页面内的有效大图、视频及 PDF 附件链接。"],
            ["links", "boolean", false, "默认 <code>true</code>。同时提取正文引用的外部权威链接与站内子页链接。"],
            ["subpages", "integer", false, "自动顺延抓取的站内高相关子页面数量（默认 <code>0</code>）。"],
            ["livecrawl", "string", false, "<code>fallback</code> | <code>preferred</code>（强制实时抓取最新网页）。"],
          ])}

          ${codeTabs([
            {
              label: "Python (/v1/contents)",
              code: `import httpx

resp = httpx.post(
    "${origin}/v1/contents",
    headers={"x-api-key": "${key}"},
    json={
        "urls": [
            "https://docs.python.org/3/whatsnew/3.13.html",
            "https://peps.python.org/pep-0703/",
        ],
        "text": {"maxCharacters": 4000},
        "highlights": {"query": "performance overhead and thread safety"},
        "livecrawl": "preferred",
    },
)
print(resp.json()["results"])`,
            },
            {
              label: "cURL (/v1/contents)",
              code: `curl -X POST "${origin}/v1/contents" \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -d '{
    "urls": ["https://docs.python.org/3/whatsnew/3.13.html"],
    "text": true,
    "media": true
  }'`,
            },
          ])}

          <h2 id="ct-drill">2. 单页深度下钻 <code>POST /v1/drilldown</code></h2>
          <p>当 Agent 需要对某一篇重点文档进行深读（解析 H1–H3 章节大纲、自动抓取关联子页并生成 AI 结构化摘要）时，可调用 <code>POST /v1/drilldown</code>：</p>
          ${paramTable([
            ["url", "string", true, "目标单页 URL。"],
            ["maxSubpages", "integer", false, "自动下钻抓取的站内子页面数量，默认 <code>5</code>。"],
            ["maxCharacters", "integer", false, "主页面正文最大保留字符数，默认 <code>5000</code>。"],
            ["summarize", "boolean", false, "默认 <code>false</code>。设为 <code>true</code> 时由推理模型生成核心要点解读。"],
          ])}
        `,
      },

      {
        slug: "find-similar",
        group: "核心接口参考",
        topGroup: "api",
        method: "POST",
        endpoint: "/v1/find_similar",
        playground: "/playground/search",
        title: "相似网页发现 (Find Similar)",
        navTitle: "相似网页发现",
        lead: "无需编写关键词，直接传入一篇标杆文章 URL 或一段参考文本，自动发现主题、领域深度高度相似的其他权威网页（同时兼容 /v1/findSimilar 别名）。",
        keywords: "find_similar findSimilar 相似 推荐 种子 url",
        render: () => `
          <h2 id="fs-params">请求参数说明</h2>
          ${paramTable([
            ["url", "string", false, "参考种子网页 URL（<code>url</code> 与 <code>text</code> 二选一必填）。"],
            ["text", "string", false, "参考段落文本（当没有现成 URL 时可直接按文本语义找相似权威页）。"],
            ["numResults", "integer", false, "返回条数，默认 <code>10</code>。"],
            ["excludeDomains", "string[]", false, "排除域名列表（例如排除种子 URL 自身所在域名以发现外部独立佐证）。"],
            ["contents", "object", false, "例如 <code>{\"text\": true}</code>，在返回相似结果时附带正文。"],
          ])}

          <h2 id="fs-code">调用示例</h2>
          ${codeTabs([
            {
              label: "Python",
              code: `import httpx

resp = httpx.post(
    "${origin}/v1/find_similar",
    headers={"x-api-key": "${key}"},
    json={
        "url": "https://arxiv.org/abs/2309.06180",
        "numResults": 6,
        "excludeDomains": ["arxiv.org"],
    },
)
print(resp.json()["results"])`,
            },
            {
              label: "cURL",
              code: `curl -X POST "${origin}/v1/find_similar" \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -d '{"url": "https://arxiv.org/abs/2309.06180", "numResults": 6}'`,
            },
          ])}
        `,
      },

      {
        slug: "answer",
        group: "核心接口参考",
        topGroup: "api",
        method: "POST",
        endpoint: "/v1/answer",
        playground: "/playground/answer",
        title: "实时溯源问答 (Answer API)",
        navTitle: "实时溯源问答",
        lead: "一次请求自动完成实时全网权威检索与大模型事实综合，返回带有句级引用角标 [1][2] 的准确答案及对应的证据网页列表。",
        keywords: "answer /v1/answer rag 问答 引用 stream sse",
        render: () => `
          <h2 id="ans-params">请求参数说明</h2>
          ${paramTable([
            ["query", "string", true, "需要回答的自然语言问题。"],
            ["stream", "boolean", false, "是否开启 Server-Sent Events 流式输出（默认 <code>true</code>；同步获取完整 JSON 请传 <code>false</code>）。"],
            ["numResults", "integer", false, "参考的权威网页数量，默认 <code>8</code>。"],
            ["category", "string", false, "可选垂类限定（如 <code>research paper</code>、<code>documentation</code>）。"],
            ["includeDomains", "string[]", false, "限定仅从指定的权威域名中检索依据并作答。"],
          ])}

          <h2 id="ans-sync">方式一：同步 JSON 调用 (<code>stream: false</code>)</h2>
          ${codeTabs([
            {
              label: "Python",
              code: `import httpx

resp = httpx.post(
    "${origin}/v1/answer",
    headers={"x-api-key": "${key}"},
    json={
        "query": "FlashAttention-3 相比 FlashAttention-2 有哪些核心硬件优化？",
        "stream": False,
        "numResults": 6,
    },
    timeout=60.0,
)
data = resp.json()
print(data["answer"])
print("Sources:", [r["url"] for r in data["results"]])`,
            },
            {
              label: "cURL",
              code: `curl -X POST "${origin}/v1/answer" \\
  -H "Content-Type: application/json" \\
  -H "x-api-key: ${key}" \\
  -d '{"query": "FlashAttention-3 核心优化点", "stream": false}'`,
            },
          ])}

          <h2 id="ans-sse">方式二：流式 SSE 事件格式 (<code>stream: true</code>)</h2>
          <p>开启流式响应时，响应 <code>Content-Type</code> 为 <code>text/event-stream</code>，依次推送三类 JSON 事件帧：</p>
          ${codeTabs([
            {
              label: "SSE Event Frames",
              code: `data: {"type": "results", "model": "deepseek-v4-flash", "results": [{"title": "...", "url": "..."}]}

data: {"type": "token", "text": "FlashAttention-3 针对 Hopper H100 架构引入了三大核心优化 [1]：..."}

data: {"type": "done", "model": "deepseek-v4-flash"}`,
            },
          ])}
        `,
      },

      {
        slug: "agent",
        group: "核心接口参考",
        topGroup: "api",
        method: "POST",
        endpoint: "/v1/agent/chat",
        playground: "/playground/agent",
        title: "多跳研究 Agent (Agent API)",
        navTitle: "多跳研究 Agent",
        lead: "自主规划检索策略的多步 ReAct 研究智能体，支持多轮上下文追问、工具并发调用（搜索 + 深读原网页 + 视觉识图）以及完整推理轨迹流输出。",
        keywords: "agent /v1/agent/chat 多跳 研究 多轮 multimodal images",
        render: () => `
          <h2 id="ag-params">请求参数说明</h2>
          ${paramTable([
            ["messages", "Message[]", true, "多轮对话历史数组：<code>[{\"role\": \"user\", \"content\": \"...\", \"images\": [\"data:image/jpeg;base64,...\"]}]</code>。"],
            ["mode", "string", false, "研究深度：<code>auto</code>（标准精准多步检索）或 <code>deep</code>（深度多跳交叉核验与原页下钻）。"],
            ["stream", "boolean", false, "默认 <code>true</code>（推送完整思考步骤、工具调用耗时与流式正文）；传 <code>false</code> 则一次性返回最终 JSON。"],
            ["category", "string", false, "可选垂类偏好。"],
            ["includeDomains", "string[]", false, "限定检索域名范围。"],
          ])}

          <h2 id="ag-code">调用示例</h2>
          ${codeTabs([
            {
              label: "Python (Sync JSON)",
              code: `import httpx

resp = httpx.post(
    "${origin}/v1/agent/chat",
    headers={"x-api-key": "${key}"},
    json={
        "messages": [
            {"role": "user", "content": "对比 vLLM 与 SGLang 的 KV Cache 复用机制，并引用官方论文与文档"}
        ],
        "mode": "deep",
        "stream": False,
    },
    timeout=120.0,
)
res = resp.json()
print(res["answer"])
for idx, src in enumerate(res.get("results", []), 1):
    print(f"[{idx}] {src['title']} - {src['url']}")`,
            },
            {
              label: "SSE Stream Events",
              code: `// stream=true 时推送的事件类型说明：
// 1. {"type": "status", "message": "正在规划检索策略..."}
// 2. {"type": "step_start", "step": 1, "calls": [{"id": "...", "name": "web_search", "args": {...}}]}
// 3. {"type": "step_result", "id": "...", "summary": "精选 8 条权威结果", "ms": 620}
// 4. {"type": "sources", "results": [...], "media": {...}}
// 5. {"type": "token", "text": "..."}
// 6. {"type": "done", "latency_ms": 5420}`,
            },
          ])}
        `,
      },

      {
        slug: "visual-search",
        group: "核心接口参考",
        topGroup: "api",
        method: "POST",
        endpoint: "/v1/search/image",
        playground: "/playground/visual",
        title: "以图深搜与视觉溯源 (Visual Search)",
        navTitle: "以图深搜与视觉溯源",
        lead: "上传图片 Base64 或传入公开图片 URL，自动解析底层 EXIF/GPS/XMP 元数据、画面 OCR 文字水印与视觉实体，并发发起多角度全网溯源。",
        keywords: "visual image /v1/search/image 以图深搜 图片 exif ocr 溯源",
        render: () => `
          <h2 id="vis-params">请求参数说明</h2>
          ${paramTable([
            ["imageUrl", "string", false, "公开可访问的图片 URL（与 <code>imageBase64</code> 二选一必填）。"],
            ["imageBase64", "string", false, "图片 Base64 Data URL（如 <code>data:image/jpeg;base64,...</code>），传入原始文件字节可保留完整拍摄 EXIF 与 GPS 信息。"],
            ["query", "string", false, "可选的补充关注点（例如：<code>\"查清图中芯片型号与首发评测出处\"</code>）。"],
            ["deep", "boolean", false, "默认 <code>true</code>，开启多角度线索交叉检索。"],
            ["numResults", "integer", false, "返回权威网页数量，默认 <code>10</code>（最大 <code>25</code>）。"],
            ["includeText", "boolean", false, "默认 <code>false</code>，是否附带命中网页提取正文。"],
          ])}

          <h2 id="vis-code">调用示例</h2>
          ${codeTabs([
            {
              label: "Python",
              code: `import base64
import httpx

with open("sample.jpg", "rb") as f:
    b64_url = "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()

resp = httpx.post(
    "${origin}/v1/search/image",
    headers={"x-api-key": "${key}"},
    json={
        "imageBase64": b64_url,
        "query": "查找该图片的一手原始报道出处",
        "deep": True,
        "numResults": 8,
    },
    timeout=60.0,
)
data = resp.json()
print("视觉线索解析:", data["visual_analysis"])
print("溯源网页:", data["results"])`,
            },
          ])}
        `,
      },

      /* ==================== GROUP 3: SDK & AGENT ECOSYSTEM ==================== */
      {
        slug: "openai-sdk",
        group: "SDK 与 Agent 生态",
        topGroup: "sdk",
        method: "POST",
        endpoint: "/v1/chat/completions",
        playground: "/playground/answer",
        title: "OpenAI SDK 无缝接入",
        navTitle: "OpenAI SDK 兼容",
        lead: "WideSeek 原生实现标准 OpenAI Chat Completions 协议。只需修改两行配置（base_url 与 api_key），即可为任何现有大模型应用赋予实时全网权威检索能力。",
        keywords: "openai sdk /v1/chat/completions langchain dify cursor 兼容",
        render: () => `
          <h2 id="oai-usage">使用官方 OpenAI SDK 调用</h2>
          <p>将 <code>base_url</code> 指向 <code>${escH(origin)}/v1</code>，模型名指定为 <code>wideseek-agent</code>（或任意已配置的推理模型名），支持同步返回与 <code>stream=True</code> 标准块流式输出：</p>
          ${codeTabs([
            {
              label: "Python (openai)",
              code: `from openai import OpenAI

client = OpenAI(
    base_url="${origin}/v1",
    api_key="${key}",
)

stream = client.chat.completions.create(
    model="wideseek-agent",
    messages=[
        {"role": "user", "content": "总结近期 MCP 协议最重要的技术更新，并附上原始权威链接"}
    ],
    stream=True,
)

for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)`,
            },
            {
              label: "Node.js / TypeScript",
              code: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${origin}/v1",
  apiKey: "${key}",
});

const completion = await client.chat.completions.create({
  model: "wideseek-agent",
  messages: [{ role: "user", content: "Python 3.13 PEP 703 核心变更总结" }],
});

console.log(completion.choices[0].message.content);`,
            },
          ])}

          <div class="docs-callout">
            <strong>第三方编排平台接入（Dify / FastGPT / LangChain / LobeChat）：</strong>在自定义 OpenAI 兼容模型供应商中填入接口地址 <code>${escH(origin)}/v1</code>、API Key <code>${escH(key)}</code> 与模型名称 <code>wideseek-agent</code> 即可即刻使用。
          </div>
        `,
      },

      {
        slug: "mcp",
        group: "SDK 与 Agent 生态",
        topGroup: "sdk",
        method: "MCP",
        endpoint: "/mcp",
        title: "Model Context Protocol (MCP) 接入",
        navTitle: "MCP Server 接入",
        lead: "WideSeek 内置符合 JSON-RPC 2.0 标准的 Streamable HTTP 与 SSE 双传输 MCP Server，支持 Claude Code、Cursor、Antigravity 等智能体原生调用。",
        keywords: "mcp claude cursor antigravity tools json-rpc streamable http sse",
        render: () => `
          <h2 id="mcp-config">客户端标准配置 (Streamable HTTP)</h2>
          <p>在您的 AI 编程助手或 Agent 运行时的 <code>mcp_config.json</code> / <code>.cursor/mcp.json</code> 中添加以下配置：</p>
          ${codeTabs([
            {
              label: "mcp_config.json",
              code: `{
  "mcpServers": {
    "wideseek": {
      "url": "${origin}/mcp",
      "headers": {
        "Authorization": "Bearer ${key}"
      }
    }
  }
}`,
            },
            {
              label: "Legacy SSE (/mcp/sse)",
              code: `{
  "mcpServers": {
    "wideseek": {
      "transport": "sse",
      "url": "${origin}/mcp/sse",
      "headers": {
        "Authorization": "Bearer ${key}"
      }
    }
  }
}`,
            },
          ])}

          <h2 id="mcp-tools">暴露的 MCP 工具清单</h2>
          ${paramTable([
            ["wideseek_search", "Tool", false, "全网精准检索（支持 <code>auto</code> / <code>fast</code> / <code>deep</code>、垂类限定、同源去重与域名过滤）。"],
            ["wideseek_read_webpage", "Tool", false, "读取指定网页干净正文、章节大纲与聚焦片段。"],
            ["wideseek_contents", "Tool", false, "批量并发提取多个 URL 的结构化内容。"],
            ["wideseek_drilldown", "Tool", false, "单页深度下钻并自动抓取站内关联子页与外部权威引用。"],
            ["wideseek_visual_search", "Tool", false, "对图片 URL 或 Base64 执行 EXIF/OCR 解析与全网视觉溯源。"],
            ["wideseek_find_similar", "Tool", false, "基于种子 URL 或文本发现同类权威网页。"],
            ["wideseek_answer", "Tool", false, "单次获取带引用依据的实时检索综述回答。"],
            ["wideseek_categories", "Tool", false, "查询平台支持的 26 大结构化垂类枚举说明。"],
          ])}
        `,
      },

      /* ==================== GROUP 4: PLATFORM REFERENCE ==================== */
      {
        slug: "categories",
        group: "规范与附录",
        topGroup: "ref",
        title: "26 大垂类意图枚举表 (Categories)",
        navTitle: "26 大垂类枚举表",
        lead: "在调用 /v1/search、/v1/answer 或 /v1/agent/chat 时，可通过 category 参数显式指定目标垂类（不传时由意图理解引擎自动识别）。",
        keywords: "category categories 垂类 枚举 research paper github news finance people",
        render: () => `
          <h2 id="cat-list">常用核心垂类标识对照</h2>
          ${paramTable([
            ["research paper", "学术论文", false, "优先路由 arXiv、Semantic Scholar、OpenAlex、PubMed 等预印本与期刊源（支持别名 <code>paper</code>、<code>论文</code>）。"],
            ["github", "开源代码", false, "优先路由 GitHub 仓库、Issue、Release 与技术实现源码（支持别名 <code>code</code>、<code>repo</code>）。"],
            ["documentation", "官方文档", false, "优先提权各编程语言、框架与云厂商官方开发文档，压制二手搬运博客（支持别名 <code>docs</code>）。"],
            ["news", "新闻资讯", false, "优先实时新闻源并强化发布时效权重。"],
            ["company", "公司与机构", false, "针对企业官网、产品矩阵与机构背景信息提权。"],
            ["people", "人物与履历", false, "针对学者主页、高管履历与公开领英档案消歧路由（支持别名 <code>linkedin</code>）。"],
            ["finance", "金融与财报", false, "优先监管披露（如 SEC 10-K）、上市公司公告与行业研报（支持别名 <code>财报</code>）。"],
            ["medical", "医学与临床", false, "优先 PubMed、ClinicalTrials 及权威医学指南文献。"],
            ["legal", "法律法规", false, "法规条文、合规标准与裁判文书检索。"],
            ["government", "政务公开", false, "政府机构政策文件与官方统计公报。"],
            ["patent", "技术专利", false, "国内外专利文献与权利要求摘要。"],
            ["dataset", "数据集与模型", false, "优先 HuggingFace Datasets/Models、 PapersWithCode 等开源资产。"],
            ["jobs", "招聘与岗位", false, "技术岗位 JD、职责要求与人才市场趋势。"],
            ["encyclopedia", "百科词条", false, "Wikipedia 及权威百科背景释义。"],
            ["social", "技术社区讨论", false, "HackerNews、StackOverflow、V2EX 等一线开发者讨论。"],
          ])}
          <p class="dim">此外还支持 <code>education</code>（课程教育）、<code>security</code>（安全漏洞 CVE）、<code>product</code>（硬件/产品评测）、<code>event</code>（学术会议/活动）、<code>image</code>、<code>video</code>、<code>audio</code> 等共计 26 类细分标签；可通过公开只读接口 <code>GET /v1/categories</code> 获取完整 JSON 字典。</p>
        `,
      },

      {
        slug: "rate-limits",
        group: "规范与附录",
        topGroup: "ref",
        title: "限流策略与错误码排查",
        navTitle: "限流与状态码排查",
        lead: "了解平台的滑动窗口 QPS/RPM 限流机制、标准 HTTP 状态码含义及客户端高可用重试建议。",
        keywords: "rate limit 429 401 403 500 错误码 状态码 qps rpm 限流",
        render: () => `
          <h2 id="rl-window">QPS / RPM 滑动窗口限流</h2>
          <p>每个 API Key 均采用独立的滑动时间窗口进行流量保护（默认新建密钥为 <code>10 QPS</code> / <code>60 RPM</code>，可在控制台 <strong>API Keys</strong> 页面针对不同业务密钥单独调优，并在 <strong>Usage → Rate limits</strong> 卡片中实时观测峰值占比与趋势）。</p>

          <h2 id="rl-codes">HTTP 状态码对照表</h2>
          ${paramTable([
            ["200 OK", "成功", false, "请求正常完成并返回结果 JSON 或 SSE 事件流。"],
            ["400 Bad Request", "参数错误", false, "缺少必填字段（如 <code>query</code> 或 <code>urls</code> 为空）或 JSON 格式不合法。"],
            ["401 Unauthorized", "未授权", false, "未传递 API Key、密钥格式错误或该密钥已被轮换/删除。"],
            ["403 Forbidden", "权限不足", false, "当前 API Key 未包含访问对应接口所需的 Scope 权限。"],
            ["412 Precondition Failed", "上游未就绪", false, "请求依赖的远程推理模型尚未完成配置。"],
            ["429 Too Many Requests", "触发限流或配额", false, "超过该 API Key 设定的滑动窗口速率上限或总调用配额（Quota），建议采用指数退避（Exponential Backoff）等待 1–3 秒后重试。"],
            ["500 Internal Error", "服务端异常", false, "内部检索或抓取异常；可结合响应中的信息在控制台 <strong>Requests</strong> 页面排查具体请求详情。"],
          ])}

          <h2 id="rl-retry">Python 指数退避重试示例</h2>
          ${codeTabs([
            {
              label: "Python Retry Pattern",
              code: `import time
import httpx

def search_with_retry(query: str, api_key: str, max_retries: int = 3) -> dict:
    for attempt in range(max_retries):
        resp = httpx.post(
            "${origin}/v1/search",
            headers={"x-api-key": api_key},
            json={"query": query, "type": "auto"},
            timeout=30.0,
        )
        if resp.status_code == 429 and attempt < max_retries - 1:
            time.sleep(1.2 * (2 ** attempt))
            continue
        resp.raise_for_status()
        return resp.json()
    raise RuntimeError("Max retries exceeded")`,
            },
          ])}
        `,
      },
    ];
  }

  function renderSidebar(catalog) {
    const sb = document.getElementById("docsSidebar");
    if (!sb) return;
    const groups = [];
    for (const item of catalog) {
      let g = groups.find((x) => x.name === item.group);
      if (!g) {
        g = { name: item.group, items: [] };
        groups.push(g);
      }
      g.items.push(item);
    }

    sb.innerHTML = groups
      .map(
        (g) => `<div class="docs-nav-group">
          <div class="docs-nav-title">${escH(g.name)}</div>
          ${g.items
            .map(
              (it) => `<button type="button" class="docs-nav-item ${it.slug === activeSlug ? "active" : ""}" data-doc-slug="${escH(it.slug)}">
                <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${escH(it.navTitle)}</span>
                ${it.method ? `<span class="docs-method-tag">${escH(it.method)}</span>` : ""}
              </button>`
            )
            .join("")}
        </div>`
      )
      .join("");

    sb.querySelectorAll("[data-doc-slug]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const slug = btn.getAttribute("data-doc-slug");
        if (window.WideSeekApp?.navigateTo) {
          window.WideSeekApp.navigateTo(`/docs/${slug}`);
        } else {
          openDocSlug(slug);
        }
      });
    });
  }

  function renderArticle(catalog) {
    codeBoxSeq = 0;
    const idx = Math.max(0, catalog.findIndex((x) => x.slug === activeSlug));
    const doc = catalog[idx] || catalog[0];
    activeSlug = doc.slug;

    // Highlight top tab
    document.querySelectorAll(".docs-top-tab").forEach((b) => {
      b.classList.toggle("active", b.dataset.topgroup === doc.topGroup);
    });

    const art = document.getElementById("docsArticle");
    if (!art) return;

    const epBar = doc.endpoint
      ? `<div class="docs-endpoint-bar">
          <div class="docs-ep-left">
            <span class="docs-ep-method">${escH(doc.method || "POST")}</span>
            <span class="docs-ep-path">${escH(location.origin)}${escH(doc.endpoint)}</span>
          </div>
          ${
            doc.playground
              ? `<button type="button" class="btn-primary btn-xs" data-spa-nav="${escH(doc.playground)}">在 Playground 中在线调试 →</button>`
              : ""
          }
        </div>`
      : "";

    const prev = idx > 0 ? catalog[idx - 1] : null;
    const next = idx < catalog.length - 1 ? catalog[idx + 1] : null;
    const pagerHtml = `<div class="docs-pager">
      ${
        prev
          ? `<button type="button" class="docs-pager-btn" data-spa-nav="/docs/${escH(prev.slug)}">
              <div class="docs-pager-dir">← 上一篇</div>
              <div class="docs-pager-title">${escH(prev.navTitle)}</div>
            </button>`
          : `<div></div>`
      }
      ${
        next
          ? `<button type="button" class="docs-pager-btn next" data-spa-nav="/docs/${escH(next.slug)}">
              <div class="docs-pager-dir">下一篇 →</div>
              <div class="docs-pager-title">${escH(next.navTitle)}</div>
            </button>`
          : `<div></div>`
      }
    </div>`;

    art.innerHTML = `
      <div class="docs-eyebrow">${escH(doc.group)}</div>
      <h1 class="docs-h1">${escH(doc.title)}</h1>
      <p class="docs-lead">${escH(doc.lead)}</p>
      ${epBar}
      <div id="docsProseBody">${doc.render()}</div>
      ${pagerHtml}
    `;

    // Bind tabbed code boxes inside article
    art.querySelectorAll(".docs-cl-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const boxId = btn.dataset.box;
        const targetIdx = btn.dataset.idx;
        const box = document.getElementById(boxId);
        if (!box) return;
        box.querySelectorAll(".docs-cl-btn").forEach((b) => b.classList.toggle("active", b === btn));
        box.querySelectorAll("pre[data-pane]").forEach((p) => {
          p.classList.toggle("hidden", p.getAttribute("data-pane") !== `${boxId}_${targetIdx}`);
        });
      });
    });

    art.querySelectorAll(".docs-copy-code").forEach((btn) => {
      btn.addEventListener("click", () => {
        const box = document.getElementById(btn.dataset.box);
        const visiblePre = box?.querySelector("pre:not(.hidden) code");
        if (!visiblePre) return;
        navigator.clipboard?.writeText(visiblePre.textContent || "").then(() => {
          const orig = btn.textContent;
          btn.textContent = "Copied ✓";
          setTimeout(() => (btn.textContent = orig), 1300);
        });
      });
    });

    renderRightToc(art);
  }

  function renderRightToc(artEl) {
    const tocBox = document.getElementById("docsTocLinks");
    if (!tocBox) return;
    const headings = Array.from(artEl.querySelectorAll("h2[id]"));
    tocBox.innerHTML = headings
      .map((h) => `<a class="docs-toc-link" href="#${escH(h.id)}" data-toc-id="${escH(h.id)}">${escH(h.textContent)}</a>`)
      .join("");
    tocBox.querySelectorAll("[data-toc-id]").forEach((a) => {
      a.addEventListener("click", (e) => {
        e.preventDefault();
        document.getElementById(a.dataset.tocId)?.scrollIntoView({ behavior: "smooth", block: "start" });
      });
    });
  }

  function syncDocsAuthActions(isAuthenticated) {
    const injectBtn = document.getElementById("docsInjectKeyBtn");
    const backBtn = document.getElementById("docsBackConsoleBtn");
    if (injectBtn) injectBtn.classList.toggle("hidden", !isAuthenticated);
    if (backBtn) {
      if (isAuthenticated) {
        backBtn.textContent = "← 返回控制台";
        backBtn.setAttribute("data-spa-nav", "/home");
      } else {
        backBtn.textContent = "登录控制台 →";
        backBtn.setAttribute("data-spa-nav", "/login");
      }
    }
  }

  function openDocSlug(slug, isAuthenticated = false) {
    const catalog = buildCatalog();
    const target = catalog.find((x) => x.slug === slug) ? slug : "quickstart";
    activeSlug = target;
    syncDocsAuthActions(isAuthenticated);
    renderSidebar(catalog);
    renderArticle(catalog);
    window.scrollTo(0, 0);
  }

  function bindDocsHeaderEvents() {
    // Top category tabs
    document.querySelectorAll(".docs-top-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const g = btn.dataset.topgroup;
        const firstSlug = g === "api" ? "search" : (g === "sdk" ? "openai-sdk" : "quickstart");
        window.WideSeekApp?.navigateTo(`/docs/${firstSlug}`);
      });
    });

    // Live instant search in docs
    const sInput = document.getElementById("docsSearchInput");
    const sRes = document.getElementById("docsSearchResults");
    sInput?.addEventListener("input", () => {
      const q = sInput.value.trim().toLowerCase();
      if (!q) {
        sRes?.classList.add("hidden");
        return;
      }
      const catalog = buildCatalog();
      const hits = catalog.filter(
        (c) =>
          c.title.toLowerCase().includes(q) ||
          c.lead.toLowerCase().includes(q) ||
          c.keywords.toLowerCase().includes(q) ||
          (c.endpoint && c.endpoint.toLowerCase().includes(q))
      );
      if (!hits.length) {
        sRes.innerHTML = `<div class="muted" style="padding:10px">未找到匹配的文档章节</div>`;
      } else {
        sRes.innerHTML = hits
          .map(
            (h) => `<button type="button" class="docs-sr-item" data-sr-slug="${escH(h.slug)}">
              <div class="docs-sr-title">${escH(h.title)} ${h.endpoint ? `<code style="margin-left:4px">${escH(h.endpoint)}</code>` : ""}</div>
              <div class="docs-sr-sub">${escH(h.lead.slice(0, 66))}…</div>
            </button>`
          )
          .join("");
        sRes.querySelectorAll("[data-sr-slug]").forEach((b) => {
          b.addEventListener("click", () => {
            sRes.classList.add("hidden");
            sInput.value = "";
            window.WideSeekApp?.navigateTo(`/docs/${b.getAttribute("data-sr-slug")}`);
          });
        });
      }
      sRes?.classList.remove("hidden");
    });

    document.addEventListener("click", (e) => {
      if (!e.target.closest(".docs-search-wrap")) sRes?.classList.add("hidden");
    });

    // Inject User's Real API Key into all doc snippets
    document.getElementById("docsInjectKeyBtn")?.addEventListener("click", async (e) => {
      const btn = e.currentTarget;
      if (injectedKey) {
        injectedKey = null;
        btn.textContent = "填入我的 API Key";
        openDocSlug(activeSlug, true);
        return;
      }
      if (window.WideSeekApp?.revealDefaultKey) {
        try {
          const raw = await window.WideSeekApp.revealDefaultKey();
          if (raw) {
            injectedKey = raw;
            btn.textContent = "已填入真实 Key (点击隐藏)";
            openDocSlug(activeSlug, true);
          }
        } catch (err) {
          alert(err.message);
        }
      }
    });

    // Copy Current Doc Page as Markdown for AI Agents (Cursor / Claude)
    document.getElementById("docsCopyPageBtn")?.addEventListener("click", (e) => {
      const btn = e.currentTarget;
      const art = document.getElementById("docsArticle");
      if (!art) return;
      const txt = `# WideSeek Integration Docs (${location.origin})\n\n` + (art.innerText || "").trim();
      navigator.clipboard?.writeText(txt).then(() => {
        const orig = btn.textContent;
        btn.textContent = "Copied ✓";
        setTimeout(() => (btn.textContent = orig), 1400);
      });
    });
  }

  window.WideSeekDocs = {
    init() {
      bindDocsHeaderEvents();
    },
    open(slug, isAuthenticated) {
      openDocSlug(slug || "quickstart", isAuthenticated);
    },
  };
})();
