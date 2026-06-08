"""LangGraph 细粒度 RAG 节点（Phase 5 可选）"""

from __future__ import annotations

from typing import Any, Literal

from langchain_core.messages import AIMessage

from app.core.generator import step_cache_or_intent, step_generate, step_retrieve
from app.graph.rag_graph import _messages_to_history
from app.graph.state import RAGGraphState
from app.utils.logger import log_info


def intent_cache_node(state: RAGGraphState) -> dict[str, Any]:
    query = state["query"]
    session_id = state["session_id"]
    log_info(f"[FineGraph:intent] 会话 {session_id[-6:]}")

    gate = step_cache_or_intent(query, session_id)
    if early := gate.get("early_result"):
        return {
            "messages": [AIMessage(content=early["answer"])],
            "route": "done",
            "last_intent": early.get("intent", "knowledge"),
            "last_answer": early["answer"],
            "last_sources": early.get("sources"),
            "last_filter_applied": early.get("filter"),
        }

    history = _messages_to_history(state.get("messages") or [])
    history_str = "\n".join([f"{m['role']}: {m['content']}" for m in history])
    return {
        "route": "knowledge",
        "last_intent": "knowledge",
        "history_str": history_str,
    }


def retrieve_node(state: RAGGraphState) -> dict[str, Any]:
    query = state["query"]
    history = _messages_to_history(state.get("messages") or [])
    log_info(f"[FineGraph:retrieve] {query[:40]}...")

    retrieved = step_retrieve(query, history, history_str=state.get("history_str"))
    return {
        "retrieved_chunk_ids": retrieved["chunk_ids"],
        "last_sources": retrieved["sources"],
        "last_filter_applied": retrieved["filter"],
        "history_str": retrieved["history_str"],
    }


def generate_node(state: RAGGraphState) -> dict[str, Any]:
    query = state["query"]
    session_id = state["session_id"]
    log_info(f"[FineGraph:generate] 会话 {session_id[-6:]}")

    result = step_generate(
        query,
        state.get("history_str") or "",
        "",
        state.get("last_sources") or [],
        state.get("last_filter_applied"),
        session_id=session_id,
        chunk_ids=state.get("retrieved_chunk_ids") or [],
    )
    return {
        "messages": [AIMessage(content=result["answer"])],
        "last_answer": result["answer"],
        "last_sources": result.get("sources"),
        "last_filter_applied": result.get("filter"),
        "last_intent": "knowledge",
        "route": "done",
    }


def route_after_intent(state: RAGGraphState) -> Literal["retrieve", "__end__"]:
    if state.get("route") == "done":
        return "__end__"
    return "retrieve"
