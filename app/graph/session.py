"""会话管理：Checkpointer 为唯一真相源"""

from __future__ import annotations

from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from app.core.cache import semantic_cache
from app.graph.checkpointer import get_checkpointer
from app.graph.rag_graph import get_rag_graph
from app.utils.logger import log_info


def _message_to_dict(msg: BaseMessage) -> dict[str, str]:
    if isinstance(msg, HumanMessage) or getattr(msg, "type", None) == "human":
        role = "user"
    elif isinstance(msg, AIMessage) or getattr(msg, "type", None) == "ai":
        role = "assistant"
    else:
        role = getattr(msg, "type", "unknown")
    return {"role": role, "content": str(msg.content)}


def _thread_config(session_id: str) -> dict:
    return {"configurable": {"thread_id": session_id}}


def get_session_state(session_id: str) -> dict[str, Any]:
    graph = get_rag_graph()
    snapshot = graph.get_state(config=_thread_config(session_id))
    return dict(snapshot.values or {})


def get_session_history(session_id: str) -> dict[str, Any]:
    state = get_session_state(session_id)
    messages = state.get("messages") or []
    return {
        "session_id": session_id,
        "messages": [_message_to_dict(m) for m in messages],
        "last_intent": state.get("last_intent"),
        "last_answer": state.get("last_answer"),
        "message_count": len(messages),
    }


def delete_session(session_id: str) -> dict[str, Any]:
    checkpointer = get_checkpointer()
    checkpointer.delete_thread(session_id)

    cache_cleared = 0
    if semantic_cache is not None:
        cache_cleared = semantic_cache.clear_session(session_id)

    log_info(f"已删除会话 {session_id[-6:]}（cache entries={cache_cleared}）")
    return {
        "session_id": session_id,
        "deleted": True,
        "cache_entries_cleared": cache_cleared,
    }
