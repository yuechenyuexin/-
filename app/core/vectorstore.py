# 标准库优先
import os
import pickle
import shutil
# 第三方库
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.utils import filter_complex_metadata
# 本地模型
from app.core.config import CHROMA_DIR, REBUILD_VECTORSTORE, CHUNK_SIZE, CHUNK_OVERLAP
from app.core.loader import load_documents
from app.utils import log_info
# 类型注解
from typing import Tuple, List
from langchain_core.documents import Document


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        api_key=os.getenv("MY_API_KEY"),
        base_url=os.getenv("MY_BASE_URL"),
        model=os.getenv("MY_EMBEDDING_MODEL"),
        chunk_size=20,
        max_retries=5,
        request_timeout=60,
        # SiliconFlow 等 OpenAI 兼容端点不支持 tiktoken 分片，需关闭
        check_embedding_ctx_length=False,
    )

# 保存 chunks 的路径 （放在 chroma_db 同级）
CHUNKS_PATH = os.path.join(os.path.dirname(CHROMA_DIR), "chunks.pkl")

def init_vectorstore() -> Tuple[Chroma, List[Document]]:
    """支持重建 / 非重建模式，彻底解决重复加载问题"""
    embeddings = get_embeddings()

    if REBUILD_VECTORSTORE:
        log_info("=== 重建模式：加载文档并创建向量库 ===")

        # 安全删除向量库
        if os.path.exists(CHROMA_DIR):
            try:
                shutil.rmtree(CHROMA_DIR)
                log_info("已删除旧向量库")
            except Exception as e:
                log_info(f"删除旧向量库失败：{e}，请手动删除 chroma_db 文件夹")
                raise

        # 1. 加载文档
        raw_docs = load_documents()
        if not raw_docs:
            raise ValueError("未加载到任何文档，请检查DOCS_DIR路径")

        # 2. 文本分块
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。","！","？"," ",""]
        )
        chunks = text_splitter.split_documents(raw_docs)

        # 优化：过滤空分块
        chunks = [c for c in chunks if c.page_content.strip()]
        log_info(f"文本分块完成，有效分块：{len(chunks)}个")

        # 3. 绑定 chunk_id
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = str(i)
            # 解决Chroma元组数据兼容问题
            chunk.metadata = filter_complex_metadata(chunk.metadata)

        # 3. 创建向量库
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=CHROMA_DIR,
            collection_name="my_knowledge_base",
            collection_metadata={"hnsw:space": "cosine"}
        )

        with open(CHUNKS_PATH, "wb") as f:
            pickle.dump(chunks, f)
        log_info(f"向量库重建完成！共 {len(chunks)} 个 chunk，已保存 chunks.pkl")

    else:
        log_info("=== 非重建模式：直接加载已有向量库 ===")

        # 加载已有向量库
        vectorstore = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=embeddings,
            collection_name="my_knowledge_base",
            collection_metadata = {"hnsw:space": "cosine"}
        )

        # 读取之前保存的 chunks
        if not os.path.exists(CHUNKS_PATH):
            raise FileNotFoundError("未找到 chunks.pkl！请先把 REBUILD_VECTORSTORE 设置为True")

        with open(CHUNKS_PATH, "rb") as f:
            chunks = pickle.load(f)
        log_info(f"已从 chunks.pkl 读取 {len(chunks)} 个 chunks")

    return vectorstore, chunks

if __name__ == "__main__":
    init_vectorstore()

