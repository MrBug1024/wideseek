# WideSeek —— 面向第三方开放的 Exa 式搜索引擎与多轮对话 Agent 平台

WideSeek 是一个**自托管、零本地模型推理负担、面向第三方开发者与 AI Agent 开放**的深度搜索服务平台：
- **26 个全行业细分搜索类目**：全面覆盖**人物/领英 (`people`)**、**招聘/求职 (`jobs`)**、**公司商业 (`company`)**、**金融财报 (`finance`)**、**学术论文 (`research paper`)**、**开源代码 (`github`)**、**技术文档 (`documentation`)**、**政务政策 (`government`)**、**法律法规 (`legal`)**、**专利产权 (`patent`)**、**医疗健康 (`medical`)**、**教育课程 (`education`)**、**新闻 (`news`)**、**社交 (`social`)**、**问答 (`qa`)**、**博客 (`blog`)**、**视频 (`video`)**、**音频播客 (`audio`)**、**图片设计 (`image`)**、**商品产品 (`product`)**、**数据集 (`dataset`)**、**百科 (`encyclopedia`)**、**PDF 白皮书 (`pdf`)**、**会议活动 (`event`)**、**出行生活 (`travel`)**。
- **富媒体、引用外链与原网页深度下钻**：不仅返回正文与高亮，还自动抽取网页内的**图片、视频、音频、可下载 PDF/数据附件 (`media`)**、**原文引用的外部参考链接 (`links.citations`)**、**章节标题大纲 (`outline`)**，并提供 `/drilldown` 接口与 `subpages` 参数一键下钻抓取站内关联子页面。
- **开箱即用的第三方开放能力**：内置 **API Key 签发/鉴权/RPM 限流/配额计量**（兼容 `Authorization: Bearer wsk_...` 与 Exa 风格 `x-api-key: wsk_...`）、**OpenAI 兼容 `/v1/chat/completions` 接口**（零代码接入 LangChain / Dify / FastGPT / Cursor）以及标准 **MCP (Model Context Protocol) 服务**（同时支持远程 HTTP/SSE `/mcp` 与本地 Stdio）。
- **交互式多轮 Agent 体验页**：内置 Web 工作台（`http://127.0.0.1:8000`），支持多会话历史、上下文指代消解、实时检索轨迹、Markdown 表格/代码渲染、图片视频附件画廊以及滑出式**原网页深度下钻抽屉**。

---

## 1. 快速启动（Windows / Linux / macOS）

```bash
conda activate wideseek
pip install -e ".[dev]"

# 1) 配置远程 AI 模型服务 (.env)
cp .env.example .env

# 2) 检测远程模型目录与连通性，查看 26 个支持类目
python -m wideseek.cli models
python -m wideseek.cli categories

# 3) 首次初始化 SearXNG 元搜索层（强烈建议，见下方说明）
python -m wideseek.cli searxng setup

# 4) 启动完整平台（API + 多轮 Agent Web UI + HTTP MCP，默认端口 8000）
python -m wideseek.cli serve
```

> **SearXNG 不是“可选项”而是主检索源**：多数类目（通用/新闻/学术/技术等）依赖它；未初始化时只剩少量 fallback provider（如 arXiv、GitHub），搜索质量与覆盖率会明显下降。端口默认 `8000`，可用 `WIDESEEK_PORT` 或 `wideseek serve --port` 修改。

启动后访问：
- **多轮对话 Agent 体验台**：`http://127.0.0.1:8000`
- **交互式 API 文档 (Swagger)**：`http://127.0.0.1:8000/api/docs`（OpenAPI schema：`/openapi.json`）
- **SPA 使用文档**：`http://127.0.0.1:8000/docs`
- **远程 MCP 端点**：`http://127.0.0.1:8000/mcp`（Streamable HTTP）或 `http://127.0.0.1:8000/mcp/sse`

---

### 指定公众号文章来源

在 Playground 的 **Include domains** 填 `mp.weixin.qq.com`，或向 `/v1/search` 发送以下请求。

```json
{"query": "敦煌壁画", "includeDomains": ["mp.weixin.qq.com"], "type": "fast"}
```

该范围会并行查询现有索引及 SearXNG 的 `sogou wechat` 引擎，`site:mp.weixin.qq.com` 也可指定相同范围。引擎按查询显式调用，普通搜索没有这笔请求。`/providers` 展示已注册来源。搜狗上游使用公开搜索页面，实际收录随网络和上游状态变化。垂直结果保留上游提供的标题、摘要、日期及署名，跳转只接受能确认的公众号文章地址。指定来源搜索为空时，`manualSearchLinks` 提供浏览器查询入口，`results` 记录可引用的结果。


## 2. 第三方接入方式

### 2.1 签发与管理第三方 API Key

```bash
# 为外部调用方签发密钥（指定每分钟限流 RPM 与总配额）
python -m wideseek.cli keys create partner-app --rpm 120 --quota 50000
python -m wideseek.cli keys list
python -m wideseek.cli keys revoke <key_id>
```

在生产环境 `.env` 中开启 `WIDESEEK_AUTH_REQUIRED=true` 后，所有数据接口与 MCP 接口均强制校验 `wsk_...` 密钥。

### 2.2 REST API（搜索 / 媒体与外链 / 原网页深度下钻）

```bash
# 1) 垂直类目检索（支持中英文类目别名，如 jobs/招聘、people/linkedin、finance/财报 等）
curl -X POST http://127.0.0.1:8000/v1/search \
  -H "Authorization: Bearer wsk_your_key" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "大模型推理优化工程师 北京",
    "category": "jobs",
    "numResults": 8,
    "subpages": 2,
    "contents": {"text": {"maxCharacters": 2000}, "media": true, "links": true}
  }'

# 2) 原网页深度下钻（提取章节大纲 + 图片视频PDF + 外部引用连接 + 自动抓取子页面 + AI 解读）
curl -X POST http://127.0.0.1:8000/v1/drilldown \
  -H "x-api-key: wsk_your_key" \
  -H "Content-Type: application/json" \
  -d '{"url": "https://arxiv.org/abs/2309.06180", "maxSubpages": 4, "summarize": true}'
```

### 2.3 OpenAI SDK 兼容多轮联网 Agent（`/v1/chat/completions`）

任何支持 OpenAI 协议的第三方平台（Dify、FastGPT、LangChain、Cherry Studio 等）可直接将 WideSeek 作为联网对话模型接入：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="wsk_your_key")
resp = client.chat.completions.create(
    model="wideseek-agent",
    messages=[
        {"role": "user", "content": "查找近期 vLLM 相关的推理优化岗位要求"},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": "第1个岗位和SGLang方向有什么区别？"},
    ],
    stream=True,
)
```

### 2.4 MCP (Model Context Protocol) 接入

内置 9 个标准 MCP 工具：`wideseek_search`、`wideseek_visual_search`、`wideseek_read_webpage`、`wideseek_search_images`、`wideseek_drilldown`、`wideseek_contents`、`wideseek_find_similar`、`wideseek_answer`、`wideseek_categories`。

```json
{
  "mcpServers": {
    "wideseek-http": {
      "url": "http://127.0.0.1:8000/mcp",
      "headers": { "Authorization": "Bearer wsk_your_key" }
    },
    "wideseek-stdio": {
      "command": "python",
      "args": ["-m", "wideseek.cli", "mcp", "--server-url", "http://127.0.0.1:8000", "--api-key", "wsk_your_key"]
    }
  }
}
```

### 离线语言资源

检索服务从随包提供的 CC-CEDICT 和中英文维基百科统计数据读取词义与分类特征。固定输入、修订号和重建命令见[构建说明](scripts/lexical_inputs/README.md)，语料署名见[数据许可](wideseek/linguistic_data/NOTICE.md)。

搜索质量对照、冻结候选和人工盲评的使用方法见[搜索盲评](docs/search-evaluation.md)。
