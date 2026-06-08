"""LangGraph RAG 状态定义"""

from __future__ import annotations

from typing import Annotated, Optional

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class RAGGraphState(TypedDict):
    """Checkpointer 持久化的结构化会话状态"""

    messages: Annotated[list, add_messages]
    session_id: str
    query: str
    last_intent: Optional[str]
    last_answer: Optional[str]
    last_sources: Optional[list | str]
    last_filter_applied: Optional[dict]

    # Phase 5 细粒度 Graph 路由字段（轻量）
    route: Optional[str]
    history_str: Optional[str]
    retrieved_chunk_ids: Optional[list[str]]
