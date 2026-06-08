# 企业知识库 RAG 系统

基于 FastAPI + LangChain 的中文企业知识库问答服务，面向塑胶件设计与自攻螺丝装配等工程技术文档，提供**混合检索、多查询改写、Rerank 精排、多轮对话与语义缓存**能力，并返回可溯源的答案。

## 功能特性

- **混合检索**：向量检索（Chroma + Embedding API）与 BM25（jieba 分词）通过 RRF 融合
- **Multi-Query**：LLM 改写生成多条检索 query，扩大召回范围
- **Rerank**：`BAAI/bge-reranker-v2-m3` CrossEncoder 精排 Top 5
- **多轮对话**：按 `session_id` 维护会话历史，支持上下文补全
- **语义缓存**：相似问题命中缓存，减少重复 LLM 调用
- **意图识别**：简单关键词路由（知识查询 / 闲聊 / 澄清追问）
- **答案溯源**：返回答案引用的 PDF 文件名与页码

## 技术栈

| 类别 | 选型 |
|------|------|
| Web 框架 | FastAPI + Uvicorn |
| LLM / Embedding | OpenAI 兼容 API（如 SiliconFlow） |
| 向量库 | Chroma |
| 检索增强 | rank-bm25、jieba |
| Rerank | sentence-transformers |

## 项目结构

```
rag_app_v2/
├── app/
│   ├── main.py              # FastAPI 入口
│   ├── api/v2/              # REST API（/api/v2/qa）
│   ├── core/                # RAG 核心逻辑
│   │   ├── config.py        # 全局配置
│   │   ├── loader.py        # PDF 文档加载
│   │   ├── vectorstore.py   # 向量库构建与持久化
│   │   ├── retriever.py     # 混合检索 + Multi-Query
│   │   ├── reranker.py      # CrossEncoder 精排
│   │   ├── generator.py     # 问答主流程
│   │   ├── cache.py         # 语义缓存
│   │   ├── conversation.py  # 多轮会话
│   │   └── intent.py        # 意图识别
│   └── utils/               # 日志工具
├── docs/                    # 知识库 PDF（已含示例文档）
├── chroma_db/               # 向量库持久化目录（本地生成）
├── evaluate/                # 基线评估脚本
├── run.py                   # 启动服务
├── requirements.txt
└── .env.example             # 环境变量模板
```

## 快速开始

### 环境要求

- Python 3.10+
- 可访问的 OpenAI 兼容 API（需支持 Chat 与 Embedding）
- 推荐：NVIDIA GPU（Reranker 默认使用 CUDA；无 GPU 需修改 `app/core/reranker.py` 中 `device='cpu'`）

### 1. 克隆并安装依赖

```bash
git clone <your-repo-url>
cd rag_app_v2

python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

如需 GPU 加速 Rerank，请单独安装对应 CUDA 版本的 PyTorch：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
```

### 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入你的 API 信息：

```env
MY_API_KEY=your_api_key_here
MY_BASE_URL=https://api.siliconflow.cn/v1
MY_MODEL_NAME=deepseek-ai/DeepSeek-V4-Pro
MY_EMBEDDING_MODEL=BAAI/bge-large-zh-v1.5
```

> **注意**：`.env` 含敏感密钥，切勿提交到 Git。

### 3. 构建向量库

首次运行前，需将 `docs/` 下的 PDF 向量化。编辑 `app/core/config.py`：

```python
REBUILD_VECTORSTORE = True   # 首次构建设为 True
```

然后执行：

```bash
python -m app.core.vectorstore
```

构建完成后会生成 `chroma_db/` 与 `chunks.pkl`。请将 `REBUILD_VECTORSTORE` 改回 `False`，避免每次启动重复构建。

### 4. 启动服务

```bash
python run.py
```

服务默认监听 `http://0.0.0.0:8000`。

- 健康检查：`GET /`
- 交互式文档：`http://127.0.0.1:8000/docs`

## API 使用

### 问答接口

**POST** `/api/v2/qa`

请求体：

```json
{
  "query": "自攻螺丝锁滑牙的核心原因有哪些？",
  "session_id": "optional-session-id"
}
```

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `query` | string | 是 | 用户问题 |
| `session_id` | string | 否 | 会话 ID；不传则服务端自动生成 UUID |

响应示例：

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
  "session_id": "a1b2c3d4-..."
}
```

### cURL 示例

```bash
curl -X POST "http://127.0.0.1:8000/api/v2/qa" \
  -H "Content-Type: application/json" \
  -d "{\"query\": \"PP材料为什么比ABS更容易出现滑牙问题？\"}"
```

多轮对话时，带上同一 `session_id` 即可延续上下文。

## 内置知识库

`docs/` 目录已包含两份示例 PDF，可直接用于演示与评估：

| 文档 | 主题 |
|------|------|
| `塑胶件设计指南与缺陷规避手册.pdf` | 塑胶件结构设计、缺陷规避 |
| `自攻螺丝锁滑牙的原因及解决措施.pdf` | 自攻螺丝装配、滑牙分析 |

新增文档：将 PDF 放入 `docs/`，设置 `REBUILD_VECTORSTORE = True` 后重新构建向量库。

## 配置说明

主要参数位于 `app/core/config.py`：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `CHUNK_SIZE` | 150 | 文本分块大小 |
| `CHUNK_OVERLAP` | 20 | 分块重叠 |
| `K` | 30 | 单次检索 TopK |
| `REBUILD_VECTORSTORE` | False | 是否重建向量库 |
| `CACHE_ENABLED` | True | 是否启用语义缓存 |
| `CACHE_THRESHOLD` | 0.7 | 缓存相似度阈值 |
| `DIALOGUE_MAX_HISTORY` | 10 | 会话历史轮数上限 |

## 评估脚本

`evaluate/` 目录提供基线评估工具，用于对比 basic / enhanced 两条 pipeline：

```bash
# 冒烟测试（仅 1 题）
python evaluate/run_baseline.py --quick

# 推荐：enhanced + 轻量检索
python evaluate/run_baseline.py --fast

# 全量 10 题 × 2 pipeline（约 15–25 分钟）
python evaluate/run_baseline.py
```

评估结果写入 `evaluate/baseline_results.json`（已在 `.gitignore` 中忽略）。

## 问答流程

```
用户问题
  → 语义缓存命中？
  → 意图识别（知识 / 闲聊 / 澄清）
  → 多轮上下文补全
  → Multi-Query 改写
  → 混合检索（向量 + BM25，RRF 融合）
  → CrossEncoder Rerank
  → LLM 生成答案（附溯源）
  → 写入缓存与会话历史
```

## 常见问题

**Q：启动报错「未找到 chunks.pkl」**  
A：尚未构建向量库。将 `REBUILD_VECTORSTORE` 设为 `True` 并运行 `python -m app.core.vectorstore`。

**Q：Reranker 报 CUDA 错误**  
A：无 NVIDIA GPU 时，修改 `app/core/reranker.py` 中 `device='cuda'` 为 `device='cpu'`。

**Q：Embedding 请求失败**  
A：确认 `.env` 中 API Key、Base URL 及 Embedding 模型名称与服务商文档一致。

**Q：首次 Rerank 很慢**  
A：首次运行会从 Hugging Face 下载 `BAAI/bge-reranker-v2-m3` 模型，属正常现象。

## 许可证

本项目仅供学习与内部演示使用。知识库 PDF 版权归原作者所有，请勿用于商业用途。
