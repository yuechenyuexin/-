"""Core RAG 模块。避免在包初始化时加载 retriever/generator（防止重建索引时 Chroma 文件锁）。"""

from .config import (
    CHROMA_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DOCS_DIR,
    K,
    REBUILD_VECTORSTORE,
    TEMPERATURE,
)

__all__ = [
    "DOCS_DIR",
    "CHROMA_DIR",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "REBUILD_VECTORSTORE",
    "K",
    "TEMPERATURE",
]
