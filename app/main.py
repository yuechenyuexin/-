from fastapi import FastAPI
from app.api.v2.endpoints import router as qa_router

app = FastAPI(
    title="企业知识库 RAG 系统",
    version="1.0.0",
    description="支持多文件 + 混合检索的智能问答服务"
)

app.include_router(qa_router)

@app.get("/")
async def root():
    return {"message": "RAG 系统已启动！访问 /api/v2/qa 进行问答"}
