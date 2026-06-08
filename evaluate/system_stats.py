"""系统与索引静态指标（无需 LLM）"""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from app.core.config import CHECKPOINT_DB_PATH, CHECKPOINTER_BACKEND, PROJECT_ROOT


def get_index_stats() -> dict[str, Any]:
    chunks_path = PROJECT_ROOT / "chunks.pkl"
    chroma_path = PROJECT_ROOT / "chroma_db"

    stats: dict[str, Any] = {
        "chunk_count": 0,
        "chunks_pkl_exists": chunks_path.exists(),
        "chroma_db_exists": chroma_path.exists(),
    }

    if chunks_path.exists():
        with chunks_path.open("rb") as f:
            chunks = pickle.load(f)
        stats["chunk_count"] = len(chunks)
        categories = {}
        for c in chunks:
            cat = c.metadata.get("doc_category") or "unknown"
            categories[cat] = categories.get(cat, 0) + 1
        stats["doc_category_distribution"] = categories

    qa_report = PROJECT_ROOT / "metadata_qa_report.json"
    if qa_report.exists():
        import json
        stats["metadata_qa_report_exists"] = True
        data = json.loads(qa_report.read_text(encoding="utf-8"))
        stats["metadata_qa_high_confidence_ratio"] = data.get("high_confidence_ratio_in_sample")
    else:
        stats["metadata_qa_report_exists"] = False

    return stats


def get_checkpoint_stats() -> dict[str, Any]:
    db_path = Path(CHECKPOINT_DB_PATH)
    if not db_path.is_absolute():
        db_path = PROJECT_ROOT / db_path

    return {
        "backend": CHECKPOINTER_BACKEND,
        "db_path": str(db_path),
        "db_exists": db_path.exists(),
        "db_bytes": db_path.stat().st_size if db_path.exists() else 0,
    }
