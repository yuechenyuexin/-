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
