# WideSeek 架构说明（v0.3 远程 AI 解耦版）

## 1. 查询处理流水线（`retrieval/orchestrator.py`）

```
SearchRequest
  │
  ├─ 1. QueryUnderstanding (query_understanding.py)
  │     算子解析 (site:/filetype:/inurl:/-排除) → 语言 → 意图/垂直路由 (academic/code/news/social/company/docs)
  │     → 相对时间范围 → 远程大模型 JSON 改写与中英扩展 (非思考模式 + diskcache 持久化缓存)
  │
  ├─ 2. 并行召回 (providers/registry.py for_query)
  │     searxng (general [+it/news 类目]) ‖ arxiv ‖ github ‖ hackernews ‖ semantic_scholar ‖ openalex ‖ neural(Qdrant)
  │     每路独立超时；中文查询自动复用远程大模型生成的英文扩展词召回 arXiv / OpenAlex / Semantic Scholar / HN / GitHub
  │
  ├─ 3. Fusion (fusion.py)
  │     URL 归一化去重 → 加权 RRF (w / (k + rank)) → 多源命中加成 + 热度微调 → 域名/类目/日期过滤
  │
  ├─ 4. Enrichment (extraction/)
  │     标记已在索引中的页面 → 对前 K 个候选并发抓取 (3.5s 预算) → trafilatura 抽取正文/作者/日期/语言
  │
  ├─ 5. Rerank (rerank.py)
  │     content_query (剔除类型提示词) → 中英文词汇/短语覆盖打分 (<1ms)
  │     → 远程大模型列表重排 (或可选远程 /rerank API) → 融合 RRF 分数输出最终排序
  │
  ├─ 6. 输出：高亮 (查询词覆盖 + 位置) / 全文 / 分数 / 来源 / 流式引用问答 (/answer)
  │
  └─ 7. 后台索引 (indexing/pipeline.py)：候选页异步入队写入 Qdrant（搜索进行时自动礼让）
```

## 2. 核心设计决策

| 决策 | 原因 |
|---|---|
| 彻底移除本地模型推理 | 不再依赖 `fastembed` / `onnxruntime` / 本地模型权重下载，零显存与 CPU 推理负担，环境轻量纯净 |
| 统一远程 AI 网关 + 动态目录 | 通过 `WIDESEEK_API_KEY`、`WIDESEEK_BASE_URL`、`WIDESEEK_MODEL_CATALOG_URL` 自动发现远程 vLLM/OpenAI 模型 |
| 结构化调用默认关闭思考链 | 对 Qwen3 等推理模型自动携带 `chat_template_kwargs.enable_thinking=false`，耗时与 Token 消耗降低 70%+ |
| Qdrant BM25 稀疏优先 + 可选混合 | 默认用 jieba + BM25 IDF 构建稀疏向量索引（零模型依赖），若存在历史密集集合自动无损迁移；配置远程 Embedding 即升混合检索 |
| 规则与双语特征零样本分类 | `indexing/classifier.py` 结合资源类型、标题和摘要的语料特征归类。文本证据稀少时再参考发布者的栏目 |

## 3. 数据模型

- `pages` 集合：`bm25`(sparse) + 可选 `dense`(远程 Embedding)；payload: `url/norm_url/site/title/text/summary/lang/category/published_date/author/source/extra/indexed_at`
- `chunks` 集合：每页按段落/句子切成 ≤600 字块（100 字重叠），payload 含 `page_id`；检索时按页聚合取最高分
- BM25 词表：token MD5 哈希 ID，IDF 统计持久化于 `data/bm25_stats.json`，冷启动内置中英文高频词先验
- 近重过滤：MinHash (`datasketch`) 5-gram 指纹，持久化于 `data/dedup.pkl`

## 4. 扩展点

- 新数据源：继承 `providers/base.py::SearchProvider`，在 `config.providers` 与 `registry.py` 注册
- 新类目：在 `taxonomy.CATALOG` 声明公开 ID、展示信息和兼容输入。查询推断出的类别用于路由和排序，调用方显式填写的类别可以参与过滤
- 远程模型扩展：当远程模型网关上线 Embedding 或 Reranker 模型时，仅需在 `.env` 设置 `WIDESEEK_EMBEDDING_MODEL` 或 `WIDESEEK_RERANKER_MODEL`
- 评测：向 `eval/golden/*.jsonl` 添加测试集，执行 `python -m wideseek.cli eval --judge`
