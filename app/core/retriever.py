import jieba
from rank_bm25 import BM25Okapi

from app.core.config import K, METADATA_FILTER_ENABLED
from app.core.metadata_filter import (
    FilterContext,
    build_chroma_where,
    extract_filter_hybrid,
    get_allowed_chunk_ids,
    resolve_filter_level,
)
from app.core.query_rewriter import generate_multi_queries
from app.core.vectorstore import init_vectorstore
from app.utils.logger import log_info

vectorstore, chunks = init_vectorstore()
corpus = [chunk.page_content for chunk in chunks]
tokenized_corpus = [list(jieba.cut(doc)) for doc in corpus]
bm25 = BM25Okapi(tokenized_corpus)


def _hybrid_rrf(vector_results, bm25_results, k: int, k_const: int = 60):
    rrf_scores = {}
    for rank, (doc, _) in enumerate(vector_results):
        doc_id = doc.metadata["chunk_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_const + rank + 1)

    for rank, (doc, _) in enumerate(bm25_results):
        doc_id = doc.metadata["chunk_id"]
        rrf_scores[doc_id] = rrf_scores.get(doc_id, 0) + 1 / (k_const + rank + 1)

    combined = []
    for doc_id, rrf_score in rrf_scores.items():
        doc = next((c for c in chunks if c.metadata["chunk_id"] == doc_id), None)
        if doc:
            combined.append((doc, rrf_score))

    combined.sort(key=lambda x: x[1], reverse=True)
    return combined[:k]


def get_bm25_results(query: str, allowed_ids: set[str] | None = None, top_k: int = K):
    tokenized_query = list(jieba.cut(query))
    all_scores = bm25.get_scores(tokenized_query)
    results = []
    for i, chunk in enumerate(chunks):
        cid = chunk.metadata["chunk_id"]
        if allowed_ids is not None and cid not in allowed_ids:
            continue
        if all_scores[i] > 0:
            results.append((chunk, all_scores[i]))
    results.sort(key=lambda x: x[1], reverse=True)
    return results[:top_k]


def _hybrid_search_core(
    query: str,
    k: int,
    allowed_ids: set[str] | None,
    chroma_where: dict | None,
):
    log_info(f"执行混合检索：{query[:40]}... (subset={allowed_ids is not None})")

    search_k = min(k * 2, len(chunks))
    kwargs: dict = {"k": search_k}
    if chroma_where:
        kwargs["filter"] = chroma_where

    vector_results = vectorstore.similarity_search_with_relevance_scores(query, **kwargs)
    if allowed_ids is not None:
        vector_results = [
            (doc, score) for doc, score in vector_results
            if doc.metadata["chunk_id"] in allowed_ids
        ]

    bm25_results = get_bm25_results(query, allowed_ids=allowed_ids, top_k=k)
    return _hybrid_rrf(vector_results, bm25_results, k)


def hybrid_search(
    query: str,
    k: int = K,
    filter_context: FilterContext | None = None,
    *,
    active_level: int | None = None,
):
    """RRF 混合检索，可选 metadata filter"""
    if (
        not METADATA_FILTER_ENABLED
        or filter_context is None
        or not filter_context.triggered
    ):
        return _hybrid_search_core(query, k, None, None)

    mf = filter_context.metadata_filter
    level = active_level if active_level is not None else filter_context.fallback_level
    allowed = get_allowed_chunk_ids(mf, level, chunks)
    where = build_chroma_where(mf, level)
    results = _hybrid_search_core(query, k, allowed, where)
    return results


def multi_query_retrieve(
    original_query: str,
    n: int = 4,
    k: int | None = None,
    history: str | None = None,
    filter_context: FilterContext | None = None,
) -> tuple[list, FilterContext]:
    search_k = k if k is not None else K

    if filter_context is None:
        filter_context = extract_filter_hybrid(original_query, history)

    active_level = 0
    if METADATA_FILTER_ENABLED and filter_context.triggered:
        mf = filter_context.metadata_filter

        def count_fn(level: int) -> int:
            allowed = get_allowed_chunk_ids(mf, level, chunks)
            where = build_chroma_where(mf, level)
            return len(_hybrid_search_core(original_query, search_k, allowed, where))

        active_level, reason, count = resolve_filter_level(
            mf, chunks, count_fn, original_query, filter_context.source
        )
        filter_context.fallback_level = active_level
        filter_context.fallback_reason = reason
        filter_context.result_count = count

    queries = generate_multi_queries(original_query, n=n)
    all_rank_results = []

    for q in queries:
        search_results = hybrid_search(
            q, k=search_k, filter_context=filter_context, active_level=active_level
        )
        all_rank_results.append([doc for doc, _ in search_results])

    rrf_scores = {}
    k_const = 60
    for ranked_list in all_rank_results:
        for rank, doc in enumerate(ranked_list, start=1):
            chunk_id = doc.metadata["chunk_id"]
            rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0) + 1 / (k_const + rank)

    final_results = []
    for chunk_id, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True):
        doc = next((c for c in chunks if c.metadata["chunk_id"] == chunk_id), None)
        if doc:
            final_results.append((doc, score))

    return final_results, filter_context


_chunk_index = {c.metadata["chunk_id"]: c for c in chunks}


def hydrate_chunks(chunk_ids: list[str]) -> list:
    """按 chunk_id 从内存索引回填 Document（供细粒度 Graph generate 节点）"""
    return [_chunk_index[cid] for cid in chunk_ids if cid in _chunk_index]


if __name__ == "__main__":
    query = "螺丝滑牙的原因是什么？"
    results, ctx = multi_query_retrieve(query)
    print(f"Filter: {ctx.to_dict()}")
    for idx, (doc, score) in enumerate(results[:3], 1):
        print(f"排名第{idx}的分数是：{score}")
        print(f"来源：{doc.metadata.get('filename')} cat={doc.metadata.get('doc_category')}")
