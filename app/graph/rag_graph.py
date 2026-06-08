"""LangGraph 粗粒度 RAG 包装（单节点 + Checkpointer）"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph

from app.core.config import DIALOGUE_MAX_HISTORY, USE_FINE_GRAINED_GRAPH
from app.core.generator import run_rag_pipeline
from app.graph.checkpointer import get_checkpointer
from app.graph.state import RAGGraphState
from app.utils.logger import log_info


def _messages_to_history(messages: list[BaseMessage]) -> list[dict]:
    history: list[dict] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            history.append({"role": "user", "content": str(msg.content)})
        elif isinstance(msg, AIMessage):
            history.append({"role": "assistant", "content": str(msg.content)})
        elif getattr(msg, "type", None) == "human":
            history.append({"role": "user", "content": str(msg.content)})
        elif getattr(msg, "type", None) == "ai":
            history.append({"role": "assistant", "content": str(msg.content)})
    max_messages = DIALOGUE_MAX_HISTORY * 2
    if len(history) > max_messages:
        history = history[-max_messages:]
    return history


def rag_pipeline_node(state: RAGGraphState) -> dict[str, Any]:
    query = state["query"]
    session_id = state["session_id"]
    history = _messages_to_history(state.get("messages") or [])

    log_info(f"[LangGraph] 处理会话 {session_id[-6:]}: {query}")
    result = run_rag_pipeline(query, session_id=session_id, history=history)

    answer = result["answer"]
    intent = result.get("intent", "knowledge")

    return {
        "messages": [AIMessage(content=answer)],
        "last_intent": intent,
        "last_answer": answer,
        "last_sources": result.get("sources"),
        "last_filter_applied": result.get("filter"),
    }


@lru_cache(maxsize=1)
def get_rag_graph():
    if USE_FINE_GRAINED_GRAPH:
        from app.graph.fine_grained_graph import build_fine_grained_graph
        return build_fine_grained_graph()

    builder = StateGraph(RAGGraphState)
    builder.add_node("rag_pipeline", rag_pipeline_node)
    builder.add_edge(START, "rag_pipeline")
    builder.add_edge("rag_pipeline", END)
    return builder.compile(checkpointer=get_checkpointer())


def invoke_rag_graph(query: str, session_id: str) -> dict:
    """通过 LangGraph 执行一轮问答，thread_id = session_id"""
    graph = get_rag_graph()
    final_state = graph.invoke(
        {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "session_id": session_id,
            "last_intent": None,
            "last_answer": None,
            "last_sources": None,
            "last_filter_applied": None,
            "route": None,
            "history_str": None,
            "retrieved_chunk_ids": None,
        },
        config={"configurable": {"thread_id": session_id}},
    )

    return {
        "query": query,
        "answer": final_state.get("last_answer") or "",
        "sources": final_state.get("last_sources"),
        "filter": final_state.get("last_filter_applied"),
    }


def get_thread_messages(session_id: str) -> list[BaseMessage]:
    graph = get_rag_graph()
    snapshot = graph.get_state(config={"configurable": {"thread_id": session_id}})
    return list(snapshot.values.get("messages") or [])
