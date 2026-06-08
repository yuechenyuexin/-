# 标准库优先
import os
import pickle
import shutil

from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

from app.core import config as app_config
from app.core.config import CHROMA_DIR
from app.core.metadata.enricher import build_enriched_chunks
from app.utils import log_info
from typing import Tuple, List


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=os.getenv("MY_API_KEY"),
        base_url=os.getenv("MY_BASE_URL"),
        model=os.getenv("MY_EMBEDDING_MODEL"),
        chunk_size=20,
        max_retries=5,
        request_timeout=60,
        check_embedding_ctx_length=False,
    )


CHUNKS_PATH = os.path.join(os.path.dirname(CHROMA_DIR), "chunks.pkl")


def init_vectorstore() -> Tuple[Chroma, List[Document]]:
    """支持重建 / 非重建模式；重建时走 Metadata + 动态分块 + 混合标注"""
    embeddings = get_embeddings()

    if app_config.REBUILD_VECTORSTORE:
        log_info("=== 重建模式：Metadata 管道 + 创建向量库 ===")

        if os.path.exists(CHROMA_DIR):
            try:
                shutil.rmtree(CHROMA_DIR)
                log_info("已删除旧向量库")
            except Exception as e:
                log_info(f"删除旧向量库失败：{e}，请手动删除 chroma_db 文件夹")
                raise

        chunks = build_enriched_chunks()
        if not chunks:
            raise ValueError("分块后无有效 chunk")

        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = str(i)
            chunk.metadata.pop("_from_manifest", None)

        chunks = filter_complex_metadata(chunks)

        log_info(f"有效分块（含 metadata）：{len(chunks)} 个")

        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DIR,
            collection_name="my_knowledge_base",
            collection_metadata={"hnsw:space": "cosine"},
        )

        with open(CHUNKS_PATH, "wb") as f:
            pickle.dump(chunks, f)
        log_info(f"向量库重建完成！共 {len(chunks)} 个 chunk，已保存 chunks.pkl")

    else:
        log_info("=== 非重建模式：直接加载已有向量库 ===")

        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
            collection_name="my_knowledge_base",
            collection_metadata={"hnsw:space": "cosine"},
        )

        if not os.path.exists(CHUNKS_PATH):
            raise FileNotFoundError("未找到 chunks.pkl！请先把 REBUILD_VECTORSTORE 设置为 True")

        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        log_info(f"已从 chunks.pkl 读取 {len(chunks)} 个 chunks")

    return vectorstore, chunks


if __name__ == "__main__":
    init_vectorstore()
