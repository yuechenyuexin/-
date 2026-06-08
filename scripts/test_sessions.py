"""Phase 4 会话 API 单元测试（无需 LLM）"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain_core.messages import AIMessage, HumanMessage  # noqa: E402

from app.core.cache import semantic_cache  # noqa: E402
from app.graph.rag_graph import get_rag_graph  # noqa: E402
from app.graph.session import delete_session, get_session_history  # noqa: E402


def main() -> None:
    session_id = "phase4-session-test"

    graph = get_rag_graph()
    graph.update_state(
        config={"configurable": {"thread_id": session_id}},
        values={
            "messages": [
                HumanMessage(content="测试问题"),
                AIMessage(content="测试回答"),
            ],
            "session_id": session_id,
            "query": "测试问题",
            "last_intent": "knowledge",
            "last_answer": "测试回答",
            "last_sources": [],
            "last_filter_applied": None,
        },
    )

    if semantic_cache is not None:
        semantic_cache.set(session_id, "q", {"query": "q", "answer": "a", "sources": []})

    history = get_session_history(session_id)
    assert history["message_count"] == 2, history
    assert history["messages"][0]["role"] == "user"

    result = delete_session(session_id)
    assert result["deleted"] is True
    assert result["cache_entries_cleared"] >= 1

    cleared = get_session_history(session_id)
    assert cleared["message_count"] == 0, cleared

    print("Phase 4 session API tests passed.")


if __name__ == "__main__":
    main()
