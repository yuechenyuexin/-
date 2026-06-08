from typing import Dict, Optional

from app.core.cache import semantic_cache
from app.core.intent import detect_intent
from app.core.llm import llm
from app.core.reranker import rerank_documents
from app.core.retriever import hydrate_chunks, multi_query_retrieve
from app.utils.logger import log_info

CHITCHAT_ANSWER = (
    "抱歉哥们，咱目前只是知识库的助手，查查产品结构相关的问题，"
    "比如螺丝为什么滑牙之类的，问知识库外的我也就会这句，没办法，设定是这样的"
)
CLARIFY_ANSWER = "能描述的更仔细具体些吗？学术些我也能听懂"


def _history_str(history: list[dict]) -> str:
    return "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])


def _build_sources_and_context(retrieved_docs: list) -> tuple[list, str]:
    context_part = []
    sources = []
    for i, doc in enumerate(retrieved_docs):
        filename = doc.metadata.get("filename", "未知")
        page = doc.metadata.get("page", "未知页码")
        if page != "未知页码":
            page = int(page) + 1
        context_part.append(f"【来源{i + 1}】的文件：{filename}（第{page}页 \n{doc.page_content}")
        sources.append({
            "chunk_id": doc.metadata.get("chunk_id"),
            "file": filename,
            "page": page,
        })
    return sources, "\n\n---\n\n".join(context_part)


def step_cache_or_intent(query: str, session_id: str) -> Dict:
    """步骤 1：语义缓存 + 意图识别（可短路）"""
    if semantic_cache is not None:
        cached_result = semantic_cache.get(session_id, query)
        if cached_result:
            log_info("命中语义缓存，直接返回")
            cached = dict(cached_result)
            cached.setdefault("intent", "knowledge")
            return {"early_result": cached, "route": "done"}

    intent = detect_intent(query)
    if intent == "chitchat":
        return {
            "early_result": {
                "query": query,
                "answer": CHITCHAT_ANSWER,
                "sources": "这个回答不了",
                "filter": None,
                "intent": "chitchat",
            },
            "route": "done",
        }
    if intent == "clarify":
        return {
            "early_result": {
                "query": query,
                "answer": CLARIFY_ANSWER,
                "sources": "这个没来源，先问问",
                "filter": None,
                "intent": "clarify",
            },
            "route": "done",
        }

    return {"route": "knowledge", "intent": "knowledge"}


def step_retrieve(
    query: str,
    history: list[dict],
    *,
    history_str: Optional[str] = None,
) -> Dict:
    """步骤 2：上下文补全 + 检索 + Rerank"""
    history_str = history_str if history_str is not None else _history_str(history)

    if history:
        rewrite_query_prompt = f"""
            历史对话：{history_str}
            当前用户问题：{query}
            请结合历史，把当前问题补全为完整、独立、清晰的问题，只输出补全后的问题。
            """
        final_query = llm.invoke(rewrite_query_prompt).content.strip()
    else:
        final_query = query

    candidates, filter_context = multi_query_retrieve(
        final_query,
        history=history_str if history else None,
    )
    candidate_docs = [doc for doc, score in candidates]
    retrieved_docs = rerank_documents(query, candidate_docs, filter_context=filter_context)
    sources, context = _build_sources_and_context(retrieved_docs)
    chunk_ids = [doc.metadata.get("chunk_id") for doc in retrieved_docs if doc.metadata.get("chunk_id")]

    return {
        "final_query": final_query,
        "history_str": history_str,
        "sources": sources,
        "context": context,
        "chunk_ids": chunk_ids,
        "filter": filter_context.to_dict(),
        "filter_context": filter_context,
    }


def step_generate(
    query: str,
    history_str: str,
    context: str,
    sources: list,
    filter_payload: Optional[dict],
    *,
    session_id: str = "default",
    chunk_ids: Optional[list[str]] = None,
) -> Dict:
    """步骤 3：LLM 生成答案"""
    if not context and chunk_ids:
        docs = hydrate_chunks(chunk_ids)
        sources, context = _build_sources_and_context(docs)

    prompt = f"""  
        你是一个专业的技术支持助手。请严格依据参考资料回答问题，禁止编造。  
        【输出格式铁律】：
        1. 仅使用纯中文文本，**禁止使用任何Markdown格式**（禁止#、*、-、加粗、标题、列表符号）
        2. 用中文、专业、清晰的语言回答，段落用换行分隔，不用任何特殊符号
        3. 必须结合历史对话上下文回复用户
        3. 从多个维度分析答案，适当分段说明
        4. 无相关资料则输出：无相关资料查询
    
        参考资料：{context}
        历史对话：{history_str}
        问题：{query}
        答案："""

    answer_text = llm.invoke(prompt).content
    result = {
        "query": query,
        "answer": answer_text,
        "sources": sources,
        "filter": filter_payload,
        "intent": "knowledge",
    }

    if semantic_cache is not None:
        semantic_cache.set(session_id, query, result)

    return result


def run_rag_pipeline(
    query: str,
    session_id: str = "default",
    history: list[dict] | None = None,
) -> Dict:
    """核心 RAG 流程（供 LangGraph 节点调用）"""
    history = history or []

    gate = step_cache_or_intent(query, session_id)
    if gate.get("early_result"):
        return gate["early_result"]

    log_info("未查询到相关问题缓存")
    retrieved = step_retrieve(query, history)
    return step_generate(
        query,
        retrieved["history_str"],
        retrieved["context"],
        retrieved["sources"],
        retrieved["filter"],
        session_id=session_id,
        chunk_ids=retrieved["chunk_ids"],
    )


def chat_with_rag(query: str, session_id: str = "default") -> Dict:
    """Legacy 回退：无 Checkpointer 写入，仅单轮/无上下文"""
    log_info(f"[Legacy] 收到用户消息 [会话{session_id[-6:]}: {query}")
    result = run_rag_pipeline(query, session_id=session_id, history=[])
    return {k: v for k, v in result.items() if k != "intent"}
