"""Phase 3 LangGraph 冒烟测试：持久化 + checkpoint 体积"""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from app.core.config import CHECKPOINT_DB_PATH, CHECKPOINTER_BACKEND, PROJECT_ROOT as ROOT  # noqa: E402
from app.graph.rag_graph import get_rag_graph, get_thread_messages, invoke_rag_graph  # noqa: E402


def checkpoint_size_bytes() -> int | None:
    if CHECKPOINTER_BACKEND != "sqlite":
        return None
    db_path = Path(CHECKPOINT_DB_PATH)
    if not db_path.is_absolute():
        db_path = ROOT / db_path
    return db_path.stat().st_size if db_path.exists() else 0


def main() -> None:
    session_id = "phase3-smoke-test"
    q = "自攻螺丝锁滑牙的核心原因有哪些？"

    r = invoke_rag_graph(q, session_id)
    msgs = get_thread_messages(session_id)

    report = {
        "session_id": session_id,
        "answer_len": len(r.get("answer") or ""),
        "filter_triggered": (r.get("filter") or {}).get("triggered"),
        "message_count": len(msgs),
        "checkpoint_backend": CHECKPOINTER_BACKEND,
        "checkpoint_db_bytes": checkpoint_size_bytes(),
    }

    # 持久化验证：重新 compile 后读取同一 thread
    graph = get_rag_graph()
    snapshot = graph.get_state(config={"configurable": {"thread_id": session_id}})
    report["restored_message_count"] = len(snapshot.values.get("messages") or [])

    print(json.dumps(report, ensure_ascii=False, indent=2))

    assert report["answer_len"] > 0, "答案为空"
    assert report["message_count"] >= 2, "checkpoint 应含 user+assistant"
    assert report["restored_message_count"] == report["message_count"], "持久化读取不一致"

    if CHECKPOINTER_BACKEND == "sqlite":
        cp_path = ROOT / CHECKPOINT_DB_PATH
        assert cp_path.exists(), "checkpoint db 未创建"


if __name__ == "__main__":
    main()
