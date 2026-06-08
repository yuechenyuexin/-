from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v2.endpoints import router as qa_router
from app.core.config import CHECKPOINTER_BACKEND
from app.utils.logger import log_info


def _validate_deployment_config() -> None:
    backend = CHECKPOINTER_BACKEND.lower()
    if backend == "sqlite":
        log_info(
            "Checkpointer=sqlite：请使用单 worker 启动（uvicorn --workers 1）。"
            "多 worker 请改用 postgres/redis checkpointer。"
        )


@asynccontextmanager
async def lifespan(app: FastAPI):
    _validate_deployment_config()
    yield


app = FastAPI(
    title="企业知识库 RAG 系统",
    version="2.0.0",
    description="支持 Metadata Filter + LangGraph Checkpointer 的智能问答服务",
    lifespan=lifespan,
)

app.include_router(qa_router)


@app.get("/")
async def root():
    return {
        "message": "RAG 系统已启动",
        "docs": "/docs",
        "qa": "/api/v2/qa",
        "session_history": "/api/v2/sessions/{session_id}/history",
    }
