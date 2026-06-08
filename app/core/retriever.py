import jieba
from rank_bm25 import BM25Okapi
from app.core.config import K
from app.utils.logger import log_info
from app.core.vectorstore import init_vectorstore
from app.core.query_rewriter import generate_multi_queries

# ================== 全局只初始化 1 次 ==================
vectorstore, chunks = init_vectorstore()
corpus = [chunk.page_content for chunk in chunks]
tokenized_corpus = [list(jieba.cut(doc)) for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)


# ================== RRF: 向量+BM25检索 混合检索 ==================
def hybrid_search(query: str, k: int = K):
    """ RRF 混合检索（向量 + BM25） """
    log_info(f"执行混合检索：{query}")

    # 1.向量检索
    vector_results = vectorstore.similarity_search_with_relevance_scores(query, k=k)

    # 2.BM25检索
    bm25_results = get_bm25_score_dict(query)[:k]

    # 3.RRF 融合
    rrf_scores = {}
    k_const = 60

    # 向量排名贡献
    for rank, (doc, _) in enumerate(vector_results):
        doc_id = doc.metadata["chunk_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_const + rank)

    for rank, (doc, _) in enumerate(bm25_results):
        doc_id = doc.metadata["chunk_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_const + rank)

    combined = []
    for doc_id, rrf_score in rrf_scores.items():
        doc = next((c for c in chunks if c.metadata["chunk_id"] == doc_id), None)
        if doc:
            combined.append((doc, rrf_score))

    combined.sort(key=lambda x: x[1], reverse=True)

    return combined[:k]

# 分数排序
def get_bm25_score_dict(query: str):
    bm25_results = []
    tokenized_query = list(jieba.cut(query))
    bm25_scores = bm25.get_scores(tokenized_query)
    for i, score in enumerate(bm25_scores):
        if score > 0:
            bm25_results.append((chunks[i], score))
    bm25_results.sort(key=lambda x: x[1], reverse=True)
    return bm25_results


# ================== 多查询 + 混合检索 ==================
def multi_query_retrieve(original_query: str, n: int = 4, k: int | None = None):
    """
    多查询 + 混合检索
    1. 改写问题
    2. 批量检索
    3. 全局RRF重排 + 自动去重

    Args:
        original_query: 原始问题
        n: Multi-Query 改写数量（不含原始问题时为生成条数上限）
        k: 单次 hybrid_search 的 TopK，默认使用 config.K
    """
    search_k = k if k is not None else K
    queries = generate_multi_queries(original_query, n=n)
    all_rank_results = []

    for q in queries:
        search_results = hybrid_search(q, k=search_k)
        ranked_docs = [doc for doc, _ in search_results]
        all_rank_results.append(ranked_docs)

    # 3. 标准 RRF 融合排序（自动去重 + 分数叠加）
    rrf_scores = {}
    k_const = 60

    # 遍历每个查询的有序结果，计算RRF分数
    for ranked_list in all_rank_results:
        for rank, doc in enumerate(ranked_list, start=1):   # 排名从1开始
            chunk_id = doc.metadata["chunk_id"]
            # RRF 核心公式：自动去重+重复命中加分
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k_const + rank)

    # 4. 排序 + 组装结果
    final_results = []
    # 遍历去重后的文档ID，按分数排序
    for chunk_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        # 找到对应的文档
        doc = next((c for c in chunks if c.metadata["chunk_id"] == chunk_id),None)
        if doc:
            final_results.append((doc, score))

    # 5. 返回TopK
    return final_results



if __name__ == "__main__":
    query = "螺丝滑牙的原因是什么？"
    # test = hybrid_search(query)[:3]
    test = multi_query_retrieve(query)[:3]
    for idx, (doc, score) in enumerate(test, 1):
        print(f"排名第{idx}的分数是：{score}")
        print(f"来源的文件：{doc.metadata.get('filename', '未知文件')}")
        print(f"回答：{doc.page_content}")
        print("-" * 40)
