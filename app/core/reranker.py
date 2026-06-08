from sentence_transformers import CrossEncoder
from app.utils.logger import log_info


# 加载模型
reranker_model = CrossEncoder(
    'BAAI/bge-reranker-v2-m3',
    device='cuda',
    max_length = 512
)

def rerank_documents(query: str, docs: list, top_n: int = 5):
    """Rerank 后返回 Top N 个Document"""
    log_info(f"Rerank {len(docs)} 个候选 -> Top {top_n}")

    #构造 Pairs: [(query, doc.page_content),...]
    pairs = [[query, doc.page_content] for doc in docs]

    # 计算分数
    scores = reranker_model.predict(pairs)  # 返回 0~1相关性分数

    # 排序
    scored_docs = sorted(zip(docs, scores), key=lambda x: x[1], reverse=True)

    return [doc for doc, _ in scored_docs[:top_n]]


