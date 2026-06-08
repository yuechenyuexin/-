# 企业知识库 RAG 系统

基于 **FastAPI + LangChain + LangGraph** 的中文制造领域知识库问答服务，面向塑胶件设计与自攻螺丝装配等工程技术文档。系统提供 **Metadata 标注管道、Query-time 动态过滤、混合检索、Multi-Query 改写、CrossEncoder Rerank、LangGraph 多轮会话持久化与语义缓存**，并返回可溯源的结构化答案。

> 仓库：[https://github.com/yuechenyuexin/-](https://github.com/yuechenyuexin/-)

## 功能特性

| 模块 | 能力 |
|------|------|
| **Metadata 管道** | `manifest.yaml` 文档级配置 → 动态分块 → 规则 + LLM 混合块级标注 → 质检报告 |
| **Metadata Filter** | Query-time 规则优先 + LLM fallback，材料/缺陷/主题过滤，结果不足时逐级放宽 |
| **混合检索** | Chroma 向量检索 + BM25（jieba 分词），RRF 融合 |
| **Multi-Query** | LLM 改写多条检索 query，扩大召回 |
| **Rerank** | `BAAI/bge-reranker-v2-m3` CrossEncoder 精排，叠加 metadata 软加权 |
| **LangGraph** | Checkpointer 按 `session_id` 持久化多轮对话（`thread_id = session_id`） |
| **语义缓存** | 按 session 隔离的相似问题缓存，减少重复 LLM 调用 |
| **意图识别** | 关键词路由：知识查询 / 闲聊 / 澄清追问 |
| **答案溯源** | 返回引用 PDF 文件名、页码及本次 Filter 上下文 |

## 技术栈

| 类别 | 选型 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| 编排 | LangGraph + langgraph-checkpoint-sqlite |
| LLM / Embedding | OpenAI 兼容 API（如 SiliconFlow） |
| 向量库 | Chroma |
| 检索增强 | rank-bm25、jieba |
| Metadata | PyYAML manifest + 规则 / LLM 混合标注 |
| Rerank | sentence-transformers（CrossEncoder） |
| 会话持久化 | SQLite Checkpointer（`data/checkpoints.db`） |

## 项目结构

```
rag_app_v2/
├── app/
│   ├── main.py                 # FastAPI 入口（lifespan 部署校验）
│   ├── api/v2/                 # REST API
│   │   ├── endpoints.py        # /qa、/sessions/*
│   │   └── schemas.py
│   ├── core/
│   │   ├── config.py           # 全局配置
│   │   ├── loader.py           # PDF 加载
│   │   ├── vectorstore.py      # Chroma 构建 / 加载
│   │   ├── metadata/           # 索引期 metadata 管道
│   │   │   ├── manifest.py     # manifest.yaml 解析
│   │   │   ├── chunking.py     # 动态分块策略
│   │   │   ├── rules.py        # 规则标注
│   │   │   ├── llm_enricher.py # LLM 块级标注
│   │   │   ├── enricher.py     # 混合标注编排
│   │   │   └── qa_sample.py    # metadata 质检抽样
│   │   ├── metadata_filter.py  # Query-time 动态过滤
│   │   ├── retriever.py        # 混合检索 + Multi-Query
│   │   ├── reranker.py         # CrossEncoder + metadata bonus
│   │   ├── generator.py        # RAG 三步流水线（cache/intent → retrieve → generate）
│   │   ├── cache.py            # 语义缓存
│   │   └── intent.py           # 意图识别
│   ├── graph/                  # LangGraph 编排
│   │   ├── rag_graph.py        # 粗粒度 Graph（默认）
│   │   ├── fine_grained_graph.py  # 细粒度 Graph（intent→retrieve→generate）
│   │   ├── checkpointer.py     # memory / sqlite 工厂
│   │   ├── session.py          # 会话历史 / 删除
│   │   ├── state.py
│   │   └── nodes/pipeline.py   # 细粒度节点
│   └── utils/                  # 日志
├── docs/
│   ├── *.pdf                   # 知识库文档
│   ├── manifest.yaml           # 文档级 metadata 清单
│   └── OPS_RUNBOOK.md          # 运维手册
├── data/                       # Checkpointer DB（本地生成，不上传）
├── chroma_db/                  # 向量库（本地生成）
├── scripts/
│   ├── rebuild_index.py        # 重建索引 + metadata 质检
│   ├── test_langgraph.py       # LangGraph 冒烟
│   └── test_sessions.py        # 多轮会话冒烟
├── evaluate/                   # 基线评估与 Dashboard
├── run.py
├── requirements.txt
└── .env.example
```

## 快速开始

### 环境要求

- Python 3.10+
- 可访问的 OpenAI 兼容 API（需支持 Chat 与 Embedding）
- 推荐：NVIDIA GPU（Reranker 默认 `device='cuda'`；无 GPU 请改为 `'cpu'`）

### 1. 克隆并安装依赖

```bash
git clone https://github.com/yuechenyuexin/-.git
cd -

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

如需 GPU 加速 Rerank，请单独安装 CUDA 版 PyTorch：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`：

```env
MY_API_KEY=your_api_key_here
MY_BASE_URL=https://api.siliconflow.cn/v1
MY_MODEL_NAME=deepseek-ai/DeepSeek-V4-Pro
MY_EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5
```

> `.env` 含敏感密钥，切勿提交到 Git。

LangGraph、Metadata Filter 等运行时开关在 `app/core/config.py` 中配置，无需写入 `.env`。

### 3. 构建向量库

首次运行前，需将 `docs/` 下 PDF 向量化（含 metadata 管道与质检报告）：

```bash
python scripts/rebuild_index.py
```

等价流程：加载 PDF → 读取 `manifest.yaml` → 动态分块 → 规则/LLM 混合标注 → 写入 Chroma → 生成质检报告。

**产出文件（均在 `.gitignore` 中，不会上传 Git）：**

| 文件 | 说明 |
|------|------|
| `chroma_db/` | 向量库 |
| `chunks.pkl` | BM25 / RRF 用 chunk 缓存 |
| `metadata_qa_report.json` | 块级 metadata 抽检报告 |

### 4. 启动服务

```bash
python run.py
```

- 根路径：`GET /`
- Swagger 文档：`http://127.0.0.1:8000/docs`

生产环境建议：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## API 使用

### 问答 — `POST /api/v2/qa`

**请求：**

```json
{
  "query": "自攻螺丝锁滑牙的核心原因有哪些？",
  "session_id": "optional-session-id"
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `query` | string | 是 | 用户问题 |
| `session_id` | string | 否 | 会话 ID；不传则自动生成 UUID |

**响应：**

```json
{
  "query": "自攻螺丝锁滑牙的核心原因有哪些？",
  "answer": "...",
  "sources": [
    {
      "chunk_id": "12",
      "file": "自攻螺丝锁滑牙的原因及解决措施.pdf",
      "page": 2
    }
  ],
  "filter": {
    "applied": true,
    "material_types": ["PP"],
    "defect_types": ["stripping"],
    "fallback_level": 0
  },
  "session_id": "a1b2c3d4-..."
}
```

`filter` 字段反映本次 Query-time Metadata Filter 的决策，便于调试与评估。

**cURL：**

```bash
curl -X POST "http://127.0.0.1:8000/api/v2/qa" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"PP材料为什么比ABS更容易出现滑牙问题？\"}"
```

多轮对话：复用同一 `session_id`，LangGraph Checkpointer 自动加载历史。

### 会话历史 — `GET /api/v2/sessions/{session_id}/history`

```json
{
  "session_id": "your-session-id",
  "messages": [
    {"role": "user", "content": "..."},
    {"role": "assistant", "content": "..."}
  ],
  "last_intent": "knowledge",
  "message_count": 4
}
```

### 删除会话 — `DELETE /api/v2/sessions/{session_id}`

删除 LangGraph thread，并清除该 session 的语义缓存条目。

```bash
curl "http://127.0.0.1:8000/api/v2/sessions/your-session-id/history"
curl -X DELETE "http://127.0.0.1:8000/api/v2/sessions/your-session-id"
```

## 知识库与 Metadata

### 内置文档

| PDF | 主题 | manifest 策略 |
|-----|------|---------------|
| `塑胶件设计指南与缺陷规避手册.pdf` | 塑胶件结构设计、缺陷规避 | `heading_aware` |
| `自攻螺丝锁滑牙的原因及解决措施.pdf` | 自攻螺丝装配、滑牙分析 | `default` |

### 新增 / 更新文档

1. 将 PDF 放入 `docs/`
2. 在 `docs/manifest.yaml` 添加条目（`filename` 须与实际文件名完全一致）：

```yaml
documents:
  - filename: "你的文档.pdf"
    doc_category: design_spec      # design_spec | defect_analysis | assembly_process
    product_domain: plastic_part
    material_types: "PP,ABS,PC"
    doc_title: "文档标题"
    doc_version: "v1.0"
    language: zh
    chunk_strategy: default        # default | heading_aware | large
```

3. 重建索引：`python scripts/rebuild_index.py`

详细运维流程见 [`docs/OPS_RUNBOOK.md`](docs/OPS_RUNBOOK.md)。

## 配置说明

主要参数位于 `app/core/config.py`：

### 检索与分块

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE_DEFAULT` | 300 | 默认分块大小 |
| `CHUNK_SIZE_LARGE` | 500 | `large` 策略分块大小 |
| `CHUNK_OVERLAP_DEFAULT` | 40 | 默认重叠 |
| `K` | 30 | 单次 hybrid_search TopK |
| `REBUILD_VECTORSTORE` | False | 是否重建向量库 |

### Metadata

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `MANIFEST_PATH` | docs/manifest.yaml | 文档 metadata 清单 |
| `METADATA_CONFIDENCE_THRESHOLD` | 0.6 | 规则标注置信度阈值，低于则 LLM 补标 |
| `METADATA_FILTER_ENABLED` | True | 是否启用 Query-time Filter |
| `METADATA_FILTER_MIN_RESULTS` | 5 | Filter 后最少保留条数，不足则放宽 |

### 缓存与会话

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CACHE_ENABLED` | True | 语义缓存开关 |
| `CACHE_THRESHOLD` | 0.7 | 缓存相似度阈值 |
| `DIALOGUE_MAX_HISTORY` | 10 | 送入 LLM 的历史轮数上限 |
| `USE_LANGGRAPH` | True | False 时回退 legacy 单轮路径 |
| `CHECKPOINTER_BACKEND` | sqlite | `memory` \| `sqlite` |
| `CHECKPOINT_DB_PATH` | data/checkpoints.db | SQLite 路径 |
| `USE_FINE_GRAINED_GRAPH` | False | True 启用 intent→retrieve→generate 细粒度 Graph |

## 部署与 Checkpointer

| 场景 | Uvicorn Workers | `CHECKPOINTER_BACKEND` | 说明 |
|------|-----------------|------------------------|------|
| 本地开发 | 1 | `memory` | 重启丢失会话，零依赖 |
| 单机生产 | **1** | `sqlite` | 默认，`data/checkpoints.db` |
| 多 worker 扩展 | ≥2 | postgres / redis | **禁止** 多进程共写同一 SQLite |

**回滚开关：**

| 问题 | 操作 |
|------|------|
| LangGraph 异常 | `USE_LANGGRAPH = False` |
| 细粒度 Graph 回归 | `USE_FINE_GRAINED_GRAPH = False` |
| Filter 误杀召回 | `METADATA_FILTER_ENABLED = False` |

## 评估与运维脚本

```bash
# 月度 Dashboard（JSON + HTML）
python evaluate/run_dashboard.py                  # 含 6 题检索评估（约 10-15 分钟）
python evaluate/run_dashboard.py --skip-retrieval   # 仅静态指标
python evaluate/run_dashboard.py --html-only        # 从已有 JSON 重渲染 HTML

# Filter 检索指标（P@5、触发率、Fallback 分布）
python evaluate/filter_metrics.py

# Phase 0 基线（10 题 × basic/enhanced）
python evaluate/run_baseline.py --fast --skip-preflight-chat

# 冒烟测试
python scripts/test_sessions.py
python scripts/test_langgraph.py
```

**评估产出（本地生成，不上传 Git）：**

| 文件 | 说明 |
|------|------|
| `evaluate/monthly_report.json` | 聚合指标 |
| `evaluate/monthly_report.html` | 可视化 Dashboard |
| `evaluate/phase2_filter_metrics.json` | Filter / P@5 明细 |
| `evaluate/baseline_results.json` | 基线评估结果 |

## 问答流程

```
用户问题
  → LangGraph Checkpointer 加载历史（USE_LANGGRAPH=True）
  → step_cache_or_intent：语义缓存命中？意图识别（知识/闲聊/澄清）？
  → step_retrieve：多轮 query 补全 → Metadata Filter → Multi-Query
                  → 混合检索（向量 + BM25，RRF）→ CrossEncoder Rerank（metadata bonus）
  → step_generate：LLM 生成答案（附溯源 + filter 上下文）
  → 写入 Checkpointer 与语义缓存
```

细粒度模式（`USE_FINE_GRAINED_GRAPH=True`）将上述三步拆为独立 LangGraph 节点，便于观测与扩展。

## 常见问题

**Q：启动报错「未找到 chunks.pkl」**  
A：尚未构建向量库。运行 `python scripts/rebuild_index.py`。

**Q：Reranker 报 CUDA 错误**  
A：修改 `app/core/reranker.py` 中 `device='cuda'` 为 `device='cpu'`。

**Q：Embedding 请求失败**  
A：确认 `.env` 中 API Key、Base URL 及 Embedding 模型名与服务商一致。

**Q：首次 Rerank 很慢**  
A：首次运行会从 Hugging Face 下载 `BAAI/bge-reranker-v2-m3`，属正常现象。

**Q：多 worker 部署后会话丢失或报错**  
A：SQLite Checkpointer 不支持多进程并发写入，请使用 `--workers 1` 或切换 postgres/redis backend。

**Q：Filter 导致召回过少**  
A：查看响应中 `filter.fallback_level`；临时关闭 `METADATA_FILTER_ENABLED`，或调整 `METADATA_FILTER_MIN_RESULTS`。

## 许可证

本项目采用 [MIT License](LICENSE) 开源。知识库 PDF 版权归原作者所有，请勿用于商业用途。
