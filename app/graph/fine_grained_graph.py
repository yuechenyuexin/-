"""Phase 5 细粒度 LangGraph：intent → retrieve → generate"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.graph.checkpointer import get_checkpointer
from app.graph.nodes.pipeline import (
    generate_node,
    intent_cache_node,
    retrieve_node,
    route_after_intent,
)
from app.graph.state import RAGGraphState


def build_fine_grained_graph():
    builder = StateGraph(RAGGraphState)
    builder.add_node("intent_cache", intent_cache_node)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "intent_cache")
    builder.add_conditional_edges("intent_cache", route_after_intent, {
        "retrieve": "retrieve",
        "__end__": END,
    })
    builder.add_edge("retrieve", "generate")
    builder.add_edge("generate", END)

    return builder.compile(checkpointer=get_checkpointer())
