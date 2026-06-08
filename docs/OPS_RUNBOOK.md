# 运维 Runbook：知识库更新与索引重建

> 适用项目：`rag_app_v2` 制造领域 RAG（Metadata + Filter + LangGraph）

## 1. 更新知识库 PDF

1. 将新 PDF 放入 `docs/`
2. 编辑 `docs/manifest.yaml`，新增或修改条目：

```yaml
documents:
  - filename: "你的文档.pdf"
    doc_category: design_spec   # defect_analysis | design_spec | assembly_process
    chunk_strategy: default     # default | heading_aware | large
    material_types: ""          # 文档级默认材料，逗号分隔
    topic_tags: ""
```

3. 确认 `filename` 与 `docs/` 下实际文件名**完全一致**（含中文与扩展名）

## 2. 重建向量索引

```powershell
cd rag_app_v2
.\.venv\Scripts\python.exe scripts\rebuild_index.py
```

脚本等价于：

- 设置 `REBUILD_VECTORSTORE = True`
- 执行 `init_vectorstore()`（加载 → manifest 注入 → 动态分块 → 混合标注 → 写入 Chroma）
- 生成 `metadata_qa_report.json` 抽样质检报告

**产出文件：**

| 文件 | 说明 |
|------|------|
| `chroma_db/` | 向量库 |
| `chunks.pkl` | BM25 + RRF 用 chunk 缓存 |
| `metadata_qa_report.json` | 块级 metadata 质检 |

重建完成后 `config.py` 中 `REBUILD_VECTORSTORE` 会自动回到 `False`（通过脚本内设置，无需手动改回）。

## 3. 重建后验证

```powershell
# 索引统计 + Dashboard（跳过 LLM 检索评估）
.\.venv\Scripts\python.exe evaluate\run_dashboard.py --skip-retrieval

# 完整 Filter 检索指标（6 题，约 10-15 分钟）
.\.venv\Scripts\python.exe evaluate\filter_metrics.py

# LangGraph / 会话冒烟
.\.venv\Scripts\python.exe scripts\test_sessions.py
```

打开 `evaluate/monthly_report.html` 查看 Filter 触发率、P@5、Fallback 分布。

## 4. 服务部署约束

| 场景 | Uvicorn | `CHECKPOINTER_BACKEND` |
|------|---------|--------------------------|
| 本地开发 | `--workers 1` | `memory` 或 `sqlite` |
| 单机生产 | **`--workers 1`** | `sqlite`（默认 `data/checkpoints.db`） |
| 多 worker | `≥2` | **必须** `postgres` / `redis`（不可用 SQLite） |

```powershell
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

## 5. 回滚策略

| 问题 | 操作 |
|------|------|
| 新索引质量差 | 恢复备份的 `chroma_db/` + `chunks.pkl`，或 Git 还原 manifest 后重建 |
| LangGraph 异常 | `config.py` → `USE_LANGGRAPH = False`（legacy 单轮路径） |
| 细粒度 Graph 回归 | `USE_FINE_GRAINED_GRAPH = False`（默认，回粗粒度单节点） |
| Filter 误杀召回 | `METADATA_FILTER_ENABLED = False` |

## 6. 定期评估（建议月度）

```powershell
# 推荐：检索子集 + Dashboard
.\.venv\Scripts\python.exe evaluate\run_dashboard.py

# 可选：10 题答案基线（耗时较长）
.\.venv\Scripts\python.exe evaluate\run_baseline.py --fast --skip-preflight-chat
```

关注指标：

- **材料类 P@5** ≥ Phase 2 基线（参考 `phase2_filter_metrics.json`）
- **Filter 触发率**、**Fallback 原因分布**
- **Filter Hit@5**（Top5 metadata 与 filter 匹配度）

## 7. 会话与缓存清理

```bash
# API 删除单个 session（Checkpointer thread + 语义缓存）
curl -X DELETE "http://127.0.0.1:8000/api/v2/sessions/{session_id}"
```

SQLite checkpoint 文件：`data/checkpoints.db`（已在 `.gitignore` 中忽略）
