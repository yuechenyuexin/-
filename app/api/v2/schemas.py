from typing import Optional

from pydantic import BaseModel, Field


class Question(BaseModel):
    query: str
    session_id: Optional[str] = Field(
        default=None,
        description="会话 ID；不传则服务端自动生成",
    )


class AnswerResponse(BaseModel):
    query: str
    answer: str
    sources: list | dict | str | None
    session_id: Optional[str] = None
    filter: Optional[dict] = None


class SessionMessage(BaseModel):
    role: str
    content: str


class SessionHistoryResponse(BaseModel):
    session_id: str
    messages: list[SessionMessage]
    last_intent: Optional[str] = None
    message_count: int = 0


class SessionDeleteResponse(BaseModel):
    session_id: str
    deleted: bool
    cache_entries_cleared: int = 0
