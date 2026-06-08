from uuid import uuid4

from fastapi import APIRouter

from app.api.v2.schemas import AnswerResponse, Question
from app.core.generator import chat_with_rag

router = APIRouter(prefix="/api/v2", tags=["RAG"])


@router.post("/qa", response_model=AnswerResponse)
async def qa(question: Question):
    """企业知识问答接口"""
    session_id = question.session_id or str(uuid4())
    result = chat_with_rag(question.query, session_id=session_id)
    return {**result, "session_id": session_id}
