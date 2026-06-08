from uuid import uuid4

from fastapi import APIRouter, HTTPException

from app.api.v2.schemas import (
    AnswerResponse,
    Question,
    SessionDeleteResponse,
    SessionHistoryResponse,
)
from app.core.config import USE_LANGGRAPH
from app.core.generator import chat_with_rag
from app.graph.rag_graph import invoke_rag_graph
from app.graph.session import delete_session, get_session_history

router = APIRouter(prefix="/api/v2", tags=["RAG"])


@router.post("/qa", response_model=AnswerResponse)
async def qa(question: Question):
    """企业知识问答接口"""
    session_id = question.session_id or str(uuid4())
    if USE_LANGGRAPH:
        result = invoke_rag_graph(question.query, session_id=session_id)
    else:
        result = chat_with_rag(question.query, session_id=session_id)
    return {**result, "session_id": session_id}


@router.get("/sessions/{session_id}/history", response_model=SessionHistoryResponse)
async def session_history(session_id: str):
    """获取会话历史（Checkpointer 真相源）"""
    if not session_id.strip():
        raise HTTPException(status_code=400, detail="session_id 不能为空")
    return get_session_history(session_id)


@router.delete("/sessions/{session_id}", response_model=SessionDeleteResponse)
async def session_delete(session_id: str):
    """删除会话 thread 及该 session 的语义缓存"""
    if not session_id.strip():
        raise HTTPException(status_code=400, detail="session_id 不能为空")
    return delete_session(session_id)
