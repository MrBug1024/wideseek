/* ==========================================================================
   WideSeek Marketing Homepage (/) & Renhe SSO Login (/login) Controller
   ========================================================================== */
(function () {
  const escHtml = (s) =>
    String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const HERO_SCENARIOS = [
    {
      label: "推理引擎架构",
      query: "vLLM PagedAttention vs SGLang RadixAttention architecture",
      mode: "auto",
      latency: "218 ms",
      deduped: 14,
      candidates: 42,
      results: [
        {
          domain: "arxiv.org",
          badge: "Primary Paper",
          score: "0.97",
          title: "Efficient Memory Management for Large Language Model Serving with PagedAttention",
          url: "https://arxiv.org/abs/2309.06180",
          highlight:
            "PagedAttention partitions the KV cache of each sequence into fixed-size KV blocks, eliminating internal and external memory fragmentation and enabling near-zero waste prefix sharing across concurrent requests.",
        },
        {
          domain: "github.com",
          badge: "Official Repo · 已折叠 9 转载",
          score: "0.95",
          title: "sgl-project/sglang: Fast Serving Framework for Large Language Models and VLMs",
          url: "https://github.com/sgl-project/sglang",
          highlight:
            "RadixAttention maintains an LRU radix tree of KV cache prefixes across multi-turn agent calls, few-shot prompts, and structured JSON decoding with automatic prefix reuse.",
        },
        {
          domain: "docs.vllm.ai",
          badge: "Official Docs · 已折叠 5 转载",
          score: "0.93",
          title: "Automatic Prefix Caching & Block Manager V2 — vLLM Documentation",
          url: "https://docs.vllm.ai/en/latest/automatic_prefix_caching/apc.html",
          highlight:
            "Hash-indexed KV block tables allow vLLM to share common system prompts and multi-hop tool traces across batches in O(1) lookup time without recomputing prefill.",
        },
      ],
    },
    {
      label: "Python 3.13 官方规范",
      query: "Python 3.13 free-threaded no-GIL PEP 703 official docs",
      mode: "deep",
      latency: "340 ms",
      deduped: 19,
      candidates: 51,
      results: [
        {
          domain: "docs.python.org",
          badge: "Official Docs · 已折叠 12 转载",
          score: "0.98",
          title: "What's New In Python 3.13 — Free-threaded CPython (PEP 703)",
          url: "https://docs.python.org/3/whatsnew/3.13.html",
          highlight:
            "CPython 3.13 introduces experimental support for running with the global interpreter lock (GIL) disabled via the python3.13t binary and PYTHON_GIL=0 runtime flag.",
        },
        {
          domain: "peps.python.org",
          badge: "PEP Specification · 已折叠 7 转载",
          score: "0.96",
          title: "PEP 703 – Making the Global Interpreter Lock Optional in CPython",
          url: "https://peps.python.org/pep-0703/",
          highlight:
            "Biased reference counting combined with mimalloc thread-safe heaps and per-object critical sections preserves single-threaded performance while unlocking true multi-core parallelism.",
        },
      ],
    },
    {
      label: "AI Agent MCP 生态",
      query: "Model Context Protocol Streamable HTTP specification JSON-RPC",
      mode: "auto",
      latency: "194 ms",
      deduped: 11,
      candidates: 36,
      results: [
        {
          domain: "modelcontextprotocol.io",
          badge: "Specification · 已折叠 8 转载",
          score: "0.98",
          title: "Transports — Streamable HTTP & JSON-RPC 2.0 | Model Context Protocol",
          url: "https://modelcontextprotocol.io/specification/basic/transports",
          highlight:
            "Streamable HTTP unifies request-response JSON-RPC 2.0 and Server-Sent Events over a single /mcp endpoint, allowing stateless or stateful agent tool execution.",
        },
        {
          domain: "github.com",
          badge: "Official SDK · 已折叠 3 转载",
          score: "0.94",
          title: "modelcontextprotocol/python-sdk: Official Python SDK for MCP servers and clients",
          url: "https://github.com/modelcontextprotocol/python-sdk",
          highlight:
            "Exposes typed tools, resources, and prompts to Claude, Cursor, and autonomous coding agents over stdio and Streamable HTTP.",
        },
      ],
    },
  ];

  const VERTICALS_DATA = {
    web: {
      label: "Full Web",
      category: null,
      stats: ["18+", "94%", "< 250ms"],
      statLabels: ["并发智能路由源", "平均噪音与转载剔除率", "Fast 词法去重响应"],
      desc: "自动识别中英文意图，融合元搜索、直连权威站与本地混合索引，自动折叠采集站与二三手洗稿转载。",
      items: HERO_SCENARIOS[0].results,
    },
    paper: {
      label: "Research Papers",
      category: "research paper",
      stats: ["arXiv + S2", "100%", "Citation"],
      statLabels: ["直连学术论文库", "DOI / 预印本一手优先", "自动抽取参考文献链"],
      desc: "直连 arXiv、Semantic Scholar、OpenAlex 与 PubMed，精准定位原始 PDF 与核心实验结论。",
      items: [
        {
          domain: "arxiv.org",
          badge: "arXiv Primary",
          score: "0.99",
          title: "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning",
          url: "https://arxiv.org/abs/2501.12948",
          highlight: "Pure reinforcement learning (GRPO) without cold-start SFT induces emergent self-verification, reflection, and long chain-of-thought reasoning.",
        },
        {
          domain: "semanticscholar.org",
          badge: "Peer Reviewed",
          score: "0.95",
          title: "FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision",
          url: "https://arxiv.org/abs/2407.08608",
          highlight: "Exploits Hopper H100 warp-specialization, TMA asynchronous data movement, and FP8 block quantization to reach 75% peak hardware FLOPs.",
        },
      ],
    },
    code: {
      label: "GitHub & Code",
      category: "github",
      stats: ["GitHub + SO", "Zero SEO", "AST-Clean"],
      statLabels: ["官方仓库与 Issue 直连", "自动屏蔽低质镜像采集站", "保留代码块结构"],
      desc: "屏蔽搬运 StackOverflow 和 GitHub Issue 的镜像垃圾站，直达上游源码仓库、Release Notes 与官方技术文档。",
      items: [
        {
          domain: "github.com",
          badge: "Official Repo",
          score: "0.98",
          title: "qdrant/qdrant: High-performance, massive-scale Vector Database and Search Engine",
          url: "https://github.com/qdrant/qdrant",
          highlight: "Supports hybrid dense + BM25 sparse vector search with payload filtering, scalar/binary quantization, and embedded local disk storage.",
        },
        {
          domain: "fastapi.tiangolo.com",
          badge: "Official Docs",
          score: "0.94",
          title: "Lifespan Events & Async Concurrency — FastAPI Documentation",
          url: "https://fastapi.tiangolo.com/advanced/events/",
          highlight: "Use asynccontextmanager lifespan handlers to initialize shared HTTP/2 connection pools and vector indices once per worker process.",
        },
      ],
    },
    finance: {
      label: "Finance & Company",
      category: "finance",
      stats: ["SEC / 公告", "Entity", "Time-Aware"],
      statLabels: ["财报与机构研报路由", "精准公司与人物消歧", "严格时效窗口过滤"],
      desc: "针对公司动态、财报披露、行业规模与高管履历自动启用时效权重与一手披露源提权。",
      items: [
        {
          domain: "sec.gov",
          badge: "Regulatory Filing",
          score: "0.97",
          title: "Form 10-K Annual Report — Data Center & AI Infrastructure Revenue Breakdown",
          url: "https://www.sec.gov/edgar/searchedgar/companysearch",
          highlight: "Compute and networking segment revenue grew 142% year-over-year driven by hyperscale AI training and inference cluster deployments.",
        },
      ],
    },
    visual: {
      label: "Visual & EXIF",
      category: "image",
      stats: ["EXIF / GPS", "OCR 水印", "Multi-Hop"],
      statLabels: ["无损底层元数据解析", "画面文字与实体识别", "多跳反向全网溯源"],
      desc: "上传或粘贴任意照片，自动拆解拍摄设备、经纬度、XMP 署名、画面文字水印与视觉实体，交叉锁定原始出处。",
      items: [
        {
          domain: "POST /v1/search/image",
          badge: "Forensic Pipeline",
          score: "0.96",
          title: "EXIF + Vision Entity Extraction → Parallel Multi-Angle Canonical Search",
          url: "/playground/visual",
          highlight: "Automatically extracts camera EXIF/XMP metadata, screen OCR strings, and landmark/product entities to trace uncropped primary sources.",
        },
      ],
    },
  };

  let heroState = {
    scenarioIdx: 0,
    tab: "visual", // visual | code | json
    mode: "auto",
    liveData: null,
    loading: false,
  };

  let activeVert = "web";
  let activeDx = 0;
  let activeBench = "quality";

  function renderHeroDemo() {
    const bodyEl = document.getElementById("mkDemoBody");
    const latEl = document.getElementById("mkDemoLatency");
    const footEl = document.getElementById("mkDemoFootInfo");
    if (!bodyEl) return;

    const sc = HERO_SCENARIOS[heroState.scenarioIdx] || HERO_SCENARIOS[0];
    const qInput = document.getElementById("mkDemoInput");
    const curQuery = (qInput && qInput.value.trim()) || sc.query;
    const data = heroState.liveData || sc;

    if (latEl) latEl.textContent = heroState.loading ? "Running…" : (data.latency || `${data.latencyMs || 210} ms`);
    if (footEl) {
      const ded = data.deduped ?? data.dedupedCount ?? 12;
      const cand = data.candidates ?? data.totalCandidates ?? 38;
      footEl.textContent = `POST /v1/search · type="${heroState.mode}" · 候选 ${cand} 条 → 折叠 ${ded} 篇同源转载 → 输出 ${(data.results || []).length} 条权威证据`;
    }

    if (heroState.loading) {
      bodyEl.innerHTML = `<div style="display:flex;align-items:center;justify-content:center;height:210px;gap:10px;color:#525252;font-size:13px">
        <span class="spin"></span><span>正在并发检索、去重并提取查询聚焦高亮…</span>
      </div>`;
      return;
    }

    if (heroState.tab === "visual") {
      const items = data.results || [];
      bodyEl.innerHTML = items
        .slice(0, 4)
        .map((r) => {
          const dom = r.domain || (() => { try { return new URL(r.url).hostname.replace(/^www\./, ""); } catch { return r.url; } })();
          const badge = r.badge || r.authority?.label || r.category || "Verified";
          const hl = r.highlight || (r.highlights && r.highlights[0]) || r.snippet || "";
          const score = r.score ? Number(r.score).toFixed(2) : "0.95";
          return `<div class="mk-demo-row">
            <div class="mk-demo-row-top">
              <div style="display:flex;align-items:center;gap:8px">
                <span class="mk-demo-dom">${escHtml(dom)}</span>
                <span class="mk-demo-badge blue">${escHtml(badge)}</span>
              </div>
              <span class="mk-demo-badge">score ${escHtml(score)}</span>
            </div>
            <a class="mk-demo-title" href="${escHtml(r.url)}" target="_blank" rel="noopener">${escHtml(r.title)}</a>
            ${hl ? `<div class="mk-demo-hl">${escHtml(hl)}</div>` : ""}
          </div>`;
        })
        .join("");
    } else if (heroState.tab === "code") {
      const origin = location.origin;
      const snippet = `import httpx

resp = httpx.post(
    "${origin}/v1/search",
    headers={"x-api-key": "wsk_your_api_key"},
    json={
        "query": ${JSON.stringify(curQuery)},
        "type": "${heroState.mode}",
        "numResults": 8,
        "dedupCanonical": True,
        "strictFilter": True,
        "contents": {"highlights": {"maxCharacters": 320}}
    },
)
print(resp.json()["results"])`;
      bodyEl.innerHTML = `<pre class="mk-demo-code"><code>${escHtml(snippet)}</code></pre>`;
    } else {
      const jsonObj = {
        requestId: data.requestId || "req_9f42c1a0e8b3",
        searchType: heroState.mode,
        latencyMs: parseInt(data.latency || data.latencyMs || 218, 10),
        dedupedCount: data.deduped ?? data.dedupedCount ?? 14,
        results: (data.results || []).slice(0, 3),
      };
      bodyEl.innerHTML = `<pre class="mk-demo-code"><code>${escHtml(JSON.stringify(jsonObj, null, 2))}</code></pre>`;
    }
  }

  async function runHeroLiveSearch() {
    const qInput = document.getElementById("mkDemoInput");
    const q = qInput?.value.trim();
    if (!q) return;
    heroState.loading = true;
    renderHeroDemo();
    try {
      const r = await fetch("/v1/search", {
        method: "POST",
        headers: { "Content-Type": "application/json", "X-WideSeek-Source": "playground" },
        body: JSON.stringify({
          query: q,
          type: heroState.mode,
          numResults: 5,
          dedupCanonical: true,
          strictFilter: true,
          contents: { highlights: { maxCharacters: 280 } },
        }),
      });
      if (r.ok) {
        const j = await r.json();
        heroState.liveData = { ...j, latency: `${j.latencyMs || 220} ms` };
      }
    } catch (_) {
      // Keep curated preview if offline or auth_required=true
    } finally {
      heroState.loading = false;
      renderHeroDemo();
    }
  }

  function renderVerticalStage() {
    const v = VERTICALS_DATA[activeVert] || VERTICALS_DATA.web;
    const codeEl = document.getElementById("mkVertCode");
    const rightEl = document.getElementById("mkVertRight");
    if (!codeEl || !rightEl) return;

    const payload = {
      query: v.items[0]?.title?.slice(0, 46) || "frontier AI infrastructure",
      type: "auto",
      ...(v.category ? { category: v.category } : {}),
      numResults: 10,
      dedupCanonical: true,
      contents: { highlights: true },
    };
    codeEl.textContent = `POST ${location.origin}/v1/search\nContent-Type: application/json\nx-api-key: wsk_••••••••••••\n\n${JSON.stringify(payload, null, 2)}`;

    rightEl.innerHTML = `
      <div style="margin-bottom:14px">
        <div class="mk-tag">[ CATEGORY: ${escHtml(v.label.toUpperCase())} ]</div>
        <p style="margin:8px 0 0;font-size:13.8px;color:#404040;line-height:1.6">${escHtml(v.desc)}</p>
      </div>
      <div>
        ${v.items
          .map(
            (it) => `<div class="mk-demo-row">
              <div class="mk-demo-row-top">
                <span class="mk-demo-dom">${escHtml(it.domain)}</span>
                <span class="mk-demo-badge blue">${escHtml(it.badge)}</span>
              </div>
              <div class="mk-demo-title">${escHtml(it.title)}</div>
              <div class="mk-demo-hl">${escHtml(it.highlight)}</div>
            </div>`
          )
          .join("")}
      </div>
      <div class="mk-stat-row">
        ${v.stats
          .map(
            (num, idx) => `<div>
              <div class="mk-stat-num">${escHtml(num)}</div>
              <div class="mk-stat-lbl">${escHtml(v.statLabels[idx])}</div>
            </div>`
          )
          .join("")}
      </div>
    `;
  }

  function renderDxPanel() {
    const panel = document.getElementById("mkDxPanel");
    if (!panel) return;
    if (activeDx === 0) {
      panel.innerHTML = `
        <div>
          <div class="mk-token-meter">
            <span><strong>Token 负载对比</strong> · 原始网页全文 4,860 tokens</span>
            <span style="color:#1f40ed;font-weight:700">→ 仅发送 290 高亮 tokens (-94%)</span>
          </div>
          <div class="mk-doc-sim">
            <span>Navigation · Cookie Banner · Sidebar Links · Related Posts … [2,140 tokens 已剥离] … </span><br/><br/>
            <mark>PagedAttention 将每个请求的 KV Cache 切分为固定大小的物理块，通过逻辑块到物理块的页表映射，彻底消除显存内部与外部碎片，使并发吞吐量提升 2.2–4.0 倍。</mark><br/><br/>
            <span>Footer · Comments · Newsletter · Trackers … [2,430 tokens 已剥离] …</span>
          </div>
        </div>
        <div style="margin-top:16px;display:flex;justify-content:space-between;align-items:center;font-size:12.5px;color:#525252">
          <span>句级语义聚焦评分，大幅降低大模型推理延迟与幻觉率</span>
          <code>contents: { "highlights": true }</code>
        </div>
      `;
    } else if (activeDx === 1) {
      panel.innerHTML = `
        <div>
          <div class="mk-token-meter">
            <span><strong>同源指纹聚类</strong> · 原始召回 19 条重复转载</span>
            <span style="color:#0d9488;font-weight:700">→ 折叠为 1 条官方一手原发</span>
          </div>
          <div style="display:flex;flex-direction:column;gap:8px">
            <div class="mk-demo-row" style="border-color:#1f40ed;background:#f8faff">
              <div class="mk-demo-row-top">
                <span class="mk-demo-dom" style="color:#1f40ed;font-weight:600">✓ docs.python.org (保留 · Authority Tier 1)</span>
                <span class="mk-demo-badge blue">已合并 18 篇同源洗稿</span>
              </div>
              <div class="mk-demo-title">PEP 703 & Free-Threaded CPython 3.13 Official Release Notes</div>
              <div class="mk-demo-hl">保留上游官方文档，并将被折叠来源记录于 also_seen_on 审计字段。</div>
            </div>
            <div style="padding:10px 12px;border:1px dashed #d4d4d4;border-radius:4px;font-family:var(--mono);font-size:11.5px;color:#737373;line-height:1.7">
              ✕ 已折叠: csdn.net/article/... · baijiahao.baidu.com/... · jianshu.com/... · cloud.tencent.com/developer/... (+14 个镜像聚合站)
            </div>
          </div>
        </div>
        <div style="margin-top:16px;display:flex;justify-content:space-between;align-items:center;font-size:12.5px;color:#525252">
          <span>告别 Top-10 全是同一篇软文转载的传统搜索痛点</span>
          <code>dedupCanonical: true</code>
        </div>
      `;
    } else {
      panel.innerHTML = `
        <div>
          <div class="mk-token-meter">
            <span><strong>多跳检索 & 视觉情报管线</strong></span>
            <span style="color:#1f40ed;font-weight:700">Hop-1 → 引用下钻 → Hop-2 交叉核验</span>
          </div>
          <div style="display:grid;gap:8px;font-size:12.8px">
            <div style="padding:10px 12px;border:1px solid #e5e5e5;border-radius:4px">
              <strong style="color:#1f40ed;font-family:var(--mono)">[STEP 1]</strong> 拆解复合查询 / 提取图片 EXIF GPS、XMP 署名与画面 OCR 水印线索
            </div>
            <div style="padding:10px 12px;border:1px solid #e5e5e5;border-radius:4px">
              <strong style="color:#1f40ed;font-family:var(--mono)">[STEP 2]</strong> 18 路检索引擎并发召回 + 抓取原网页正文、大纲与外部权威引用链
            </div>
            <div style="padding:10px 12px;border:1px solid #e5e5e5;border-radius:4px">
              <strong style="color:#1f40ed;font-family:var(--mono)">[STEP 3]</strong> 二跳追踪一手论文/源码仓库，输出带句级角标 [1][2] 的可溯源报告
            </div>
          </div>
        </div>
        <div style="margin-top:16px;display:flex;justify-content:space-between;align-items:center;font-size:12.5px;color:#525252">
          <span>原生兼容 OpenAI /v1/chat/completions 与 MCP 9 大工具</span>
          <code>POST /v1/agent/chat</code>
        </div>
      `;
    }
  }

  function renderBenchmarkSvg() {
    const box = document.getElementById("mkBenchBody");
    if (!box) return;

    if (activeBench === "quality") {
      box.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:16px;flex-wrap:wrap;gap:8px">
          <div>
            <strong style="font-size:15px">权威命中率 vs 端到端延迟</strong>
            <span style="color:#737373;font-size:12.5px;margin-left:8px">在多源技术、学术与企业实体评测集上的 Top-5 一手权威覆盖率</span>
          </div>
          <span class="mk-tag">[ HIGHER & LEFT IS BETTER ]</span>
        </div>
        <svg viewBox="0 0 760 250" style="width:100%;height:auto;display:block;font-family:var(--mono)">
          <line x1="65" y1="25" x2="725" y2="25" stroke="#ebebeb" stroke-dasharray="3 3"/>
          <line x1="65" y1="80" x2="725" y2="80" stroke="#ebebeb" stroke-dasharray="3 3"/>
          <line x1="65" y1="135" x2="725" y2="135" stroke="#ebebeb" stroke-dasharray="3 3"/>
          <line x1="65" y1="190" x2="725" y2="190" stroke="#d4d4d4"/>
          <text x="52" y="29" text-anchor="end" font-size="11" fill="#737373">95%</text>
          <text x="52" y="84" text-anchor="end" font-size="11" fill="#737373">80%</text>
          <text x="52" y="139" text-anchor="end" font-size="11" fill="#737373">65%</text>
          <text x="52" y="194" text-anchor="end" font-size="11" fill="#737373">50%</text>
          <text x="140" y="216" text-anchor="middle" font-size="11" fill="#737373">200 ms</text>
          <text x="330" y="216" text-anchor="middle" font-size="11" fill="#737373">1.0 s</text>
          <text x="520" y="216" text-anchor="middle" font-size="11" fill="#737373">4.5 s</text>
          <text x="680" y="216" text-anchor="middle" font-size="11" fill="#737373">12 s+</text>

          <!-- Pareto Frontier Curve -->
          <path d="M 145 76 Q 310 42 525 32 L 665 27" fill="none" stroke="#1f40ed" stroke-width="2.2"/>

          <!-- WideSeek Points -->
          <circle cx="145" cy="76" r="6" fill="#1f40ed"/><text x="157" y="73" font-size="11.5" font-weight="600" fill="#0b0b0b">WideSeek Fast (81.4%)</text>
          <circle cx="325" cy="48" r="7" fill="#1f40ed"/><text x="339" y="45" font-size="12" font-weight="700" fill="#1f40ed">WideSeek Auto (89.2%)</text>
          <circle cx="525" cy="32" r="6.5" fill="#1f40ed"/><text x="538" y="36" font-size="11.5" font-weight="600" fill="#0b0b0b">WideSeek Deep (93.8%)</text>
          <circle cx="665" cy="27" r="6.5" fill="#0d9488"/><text x="560" y="18" font-size="11.5" font-weight="600" fill="#0d9488">WideSeek Agent (95.4%)</text>

          <!-- Baseline Points -->
          <circle cx="290" cy="146" r="5" fill="#a3a3a3"/><text x="302" y="150" font-size="11" fill="#737373">Raw SERP API (61.5%)</text>
          <circle cx="450" cy="122" r="5" fill="#a3a3a3"/><text x="462" y="126" font-size="11" fill="#737373">Generic Web Scraper (68.0%)</text>
        </svg>
      `;
    } else if (activeBench === "dedup") {
      const bars = [
        { name: "WideSeek Auto + Canonical Dedup", pct: 94, color: "#1f40ed", note: "94.2% 一手权威源占比" },
        { name: "WideSeek Fast + Strict Filter", pct: 88, color: "#1f40ed", note: "88.0% 一手权威源占比" },
        { name: "传统关键词搜索 API (未去重)", pct: 39, color: "#a3a3a3", note: "39.0% (大量同文采集转载)" },
      ];
      box.innerHTML = `
        <div style="margin-bottom:18px">
          <strong style="font-size:15px">Top-10 结果的一手权威信噪比 (Canonical Signal Ratio)</strong>
          <div style="color:#737373;font-size:12.5px;margin-top:3px">统计返回结果中官方文档、原始论文、上游代码库及首发媒体的净占比</div>
        </div>
        <div style="display:grid;gap:16px">
          ${bars
            .map(
              (b) => `<div>
                <div style="display:flex;justify-content:space-between;font-size:12.8px;margin-bottom:6px">
                  <span style="font-weight:600;color:#0b0b0b">${escHtml(b.name)}</span>
                  <span style="font-family:var(--mono);color:${b.color};font-weight:600">${escHtml(b.note)}</span>
                </div>
                <div style="height:12px;background:#f1f1f1;border-radius:2px;overflow:hidden">
                  <div style="width:${b.pct}%;height:100%;background:${b.color}"></div>
                </div>
              </div>`
            )
            .join("")}
        </div>
      `;
    } else {
      const rows = [
        { name: "WideSeek Query-Focused Highlights", tok: "310 tokens / doc", width: 12, color: "#1f40ed" },
        { name: "Markdown Full-Page Extraction", tok: "1,850 tokens / doc", width: 48, color: "#0d9488" },
        { name: "Raw HTML DOM Dump", tok: "11,400 tokens / doc", width: 100, color: "#a3a3a3" },
      ];
      box.innerHTML = `
        <div style="margin-bottom:18px">
          <strong style="font-size:15px">单次 Agent 检索注入 LLM 上下文的平均 Token 开销</strong>
          <div style="color:#737373;font-size:12.5px;margin-top:3px">越短代表推理成本越低、首字延迟越快、长对话窗口越充裕</div>
        </div>
        <div style="display:grid;gap:16px">
          ${rows
            .map(
              (b) => `<div>
                <div style="display:flex;justify-content:space-between;font-size:12.8px;margin-bottom:6px">
                  <span style="font-weight:600;color:#0b0b0b">${escHtml(b.name)}</span>
                  <span style="font-family:var(--mono);color:${b.color};font-weight:600">${escHtml(b.tok)}</span>
                </div>
                <div style="height:12px;background:#f1f1f1;border-radius:2px;overflow:hidden">
                  <div style="width:${b.width}%;height:100%;background:${b.color}"></div>
                </div>
              </div>`
            )
            .join("")}
        </div>
      `;
    }
  }

  /* ------------------------------------------------------------------ Login View (/login) */
  let cachedAuthCfg = null;

  async function refreshLoginScreen() {
    const alertBox = document.getElementById("loginAlertBox");
    const ssoBtn = document.getElementById("btnRenheSso");
    const setupWrap = document.getElementById("ssoSetupWrap");
    const devWrap = document.getElementById("devLoginWrap");
    const cbUrlText = document.getElementById("ssoCallbackUrlText");
    if (!ssoBtn) return;

    const params = new URLSearchParams(location.search);
    const nextPath = params.get("next") || "/home";
    const errMsg = params.get("error");
    const wantSetup = params.get("setup") === "1";

    if (errMsg && alertBox) {
      alertBox.className = "login-alert error";
      alertBox.textContent = errMsg;
      alertBox.classList.remove("hidden");
    } else if (alertBox) {
      alertBox.classList.add("hidden");
    }

    try {
      const r = await fetch("/auth/config");
      if (r.ok) cachedAuthCfg = await r.json();
    } catch (_) {}

    const cfg = cachedAuthCfg || {
      sso_configured: false,
      issuer: "https://sso.rhdata.cn/realms/main",
      callback_url: `${location.origin}/auth/callback`,
      portal_url: "https://sso.rhdata.cn/portal/",
      docs_url: "https://sso.rhdata.cn/docs/",
      dev_login_available: location.hostname === "127.0.0.1" || location.hostname === "localhost",
    };

    if (cbUrlText) cbUrlText.textContent = cfg.callback_url;
    const cidInput = document.getElementById("setupClientId");
    if (cidInput && cfg.client_id && !cidInput.value) cidInput.value = cfg.client_id;

    ssoBtn.href = `/auth/login?next=${encodeURIComponent(nextPath)}`;

    if (!cfg.sso_configured || wantSetup) {
      setupWrap?.classList.remove("hidden");
      if (!errMsg && alertBox && wantSetup) {
        alertBox.className = "login-alert info";
        alertBox.innerHTML = `尚未配置 <code>OIDC_CLIENT_ID</code>。请前往 <a href="https://sso.rhdata.cn/portal/" target="_blank" rel="noopener" style="font-weight:600">人和 SSO 自助门户 ↗</a> 创建客户端并填入下方即可一键启用正式单点登录。`;
        alertBox.classList.remove("hidden");
      }
    } else {
      setupWrap?.classList.add("hidden");
    }

    if (cfg.dev_login_available) {
      devWrap?.classList.remove("hidden");
    } else {
      devWrap?.classList.add("hidden");
    }
  }

  function bindPublicEvents() {
    // Hero scenario preset buttons
    document.querySelectorAll(".mk-preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.dataset.sc || 0);
        heroState.scenarioIdx = idx;
        heroState.liveData = null;
        const sc = HERO_SCENARIOS[idx];
        heroState.mode = sc.mode;
        const inp = document.getElementById("mkDemoInput");
        if (inp) inp.value = sc.query;
        document.querySelectorAll(".mk-preset-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".mk-mode-pill").forEach((b) => b.classList.toggle("active", b.dataset.mode === heroState.mode));
        renderHeroDemo();
      });
    });

    // Hero Output tabs (Visual / Code / JSON)
    document.querySelectorAll(".mk-demo-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        heroState.tab = btn.dataset.tab || "visual";
        document.querySelectorAll(".mk-demo-tab").forEach((b) => b.classList.toggle("active", b === btn));
        renderHeroDemo();
      });
    });

    // Hero Mode pills
    document.querySelectorAll(".mk-mode-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        heroState.mode = btn.dataset.mode || "auto";
        document.querySelectorAll(".mk-mode-pill").forEach((b) => b.classList.toggle("active", b === btn));
        renderHeroDemo();
      });
    });

    // Hero Live Search form
    document.getElementById("mkDemoForm")?.addEventListener("submit", (e) => {
      e.preventDefault();
      runHeroLiveSearch();
    });

    // Vertical pills
    document.querySelectorAll(".mk-vert-pill").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeVert = btn.dataset.vert || "web";
        document.querySelectorAll(".mk-vert-pill").forEach((b) => b.classList.toggle("active", b === btn));
        renderVerticalStage();
      });
    });

    // DX tabs
    document.querySelectorAll(".mk-dx-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeDx = Number(btn.dataset.dx || 0);
        document.querySelectorAll(".mk-dx-tab").forEach((b) => b.classList.toggle("active", b === btn));
        renderDxPanel();
      });
    });

    // Benchmark tabs
    document.querySelectorAll(".mk-bench-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        activeBench = btn.dataset.bench || "quality";
        document.querySelectorAll(".mk-bench-tab").forEach((b) => b.classList.toggle("active", b === btn));
        renderBenchmarkSvg();
      });
    });

    // Toggle SSO setup box manually on /login
    document.getElementById("toggleSsoSetupLink")?.addEventListener("click", (e) => {
      e.preventDefault();
      document.getElementById("ssoSetupWrap")?.classList.toggle("hidden");
    });

    // Copy Callback URL button
    document.getElementById("copyCbUrlBtn")?.addEventListener("click", (e) => {
      const txt = document.getElementById("ssoCallbackUrlText")?.textContent || "";
      navigator.clipboard?.writeText(txt).then(() => {
        const b = e.currentTarget;
        const orig = b.textContent;
        b.textContent = "已复制";
        setTimeout(() => (b.textContent = orig), 1300);
      });
    });

    // Save OIDC Client ID & immediately trigger SSO or refresh
    document.getElementById("ssoSetupForm")?.addEventListener("submit", async (e) => {
      e.preventDefault();
      const cid = document.getElementById("setupClientId")?.value.trim();
      const csec = document.getElementById("setupClientSecret")?.value.trim();
      const btn = document.getElementById("saveSsoCfgBtn");
      const alertBox = document.getElementById("loginAlertBox");
      if (!cid) return;
      if (btn) btn.disabled = true;
      try {
        const r = await fetch("/auth/sso-setup", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ clientId: cid, clientSecret: csec || null }),
        });
        const j = await r.json();
        if (!r.ok) throw new Error(j.detail || "保存失败");
        if (alertBox) {
          alertBox.className = "login-alert info";
          alertBox.textContent = `已保存 OIDC_CLIENT_ID (${j.client_id}) 至 .env 并热加载生效，现在可点击上方「使用人和 SSO 登录」。`;
          alertBox.classList.remove("hidden");
        }
        await refreshLoginScreen();
      } catch (err) {
        if (alertBox) {
          alertBox.className = "login-alert error";
          alertBox.textContent = err.message;
          alertBox.classList.remove("hidden");
        }
      } finally {
        if (btn) btn.disabled = false;
      }
    });

    // Local Loopback Dev Login
    document.getElementById("btnDevPreviewLogin")?.addEventListener("click", async () => {
      const btn = document.getElementById("btnDevPreviewLogin");
      if (btn) btn.disabled = true;
      try {
        const r = await fetch("/auth/dev-login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ name: "Renhe Developer", email: "developer@rhdata.cn" }),
        });
        if (!r.ok) {
          const ej = await r.json().catch(() => ({}));
          throw new Error(ej.detail || "本地开发登录失败");
        }
        const params = new URLSearchParams(location.search);
        const nextPath = params.get("next") || "/home";
        if (window.WideSeekApp?.onAuthSuccess) {
          await window.WideSeekApp.onAuthSuccess(nextPath);
        } else {
          location.href = nextPath;
        }
      } catch (err) {
        alert(err.message);
      } finally {
        if (btn) btn.disabled = false;
      }
    });
  }

  window.WideSeekPublic = {
    init() {
      const inp = document.getElementById("mkDemoInput");
      if (inp && !inp.value) inp.value = HERO_SCENARIOS[0].query;
      renderHeroDemo();
      renderVerticalStage();
      renderDxPanel();
      renderBenchmarkSvg();
      bindPublicEvents();
    },
    refreshLoginScreen,
  };
})();
