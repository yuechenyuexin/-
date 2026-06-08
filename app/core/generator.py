from typing import Dict, Optional

from app.core.cache import semantic_cache
from app.core.conversation import conversation_manager
from app.core.intent import detect_intent
from app.core.llm import llm
from app.core.reranker import rerank_documents
from app.core.retriever import multi_query_retrieve
from app.utils.logger import log_info


def chat_with_rag(query: str, session_id: str = "default") -> Dict:
    """生成带溯源的完整答案"""
    log_info(f"收到用户消息 [会话{session_id[-6:]}: {query}")

    conversation_manager.add_message(session_id, "user", query)

    if semantic_cache is not None:
        cached_result = semantic_cache.get(session_id, query)
        if cached_result:
            log_info("命中语义缓存，直接返回")
            conversation_manager.add_message(session_id, "assistant", cached_result["answer"])
            return cached_result
        log_info("未查询到相关问题缓存")

    intent = detect_intent(query)

    if intent == "chitchat":
        answer = {
            "query": query,
            "answer": "抱歉哥们，咱目前只是知识库的助手，查查产品结构相关的问题，比如螺丝为什么滑牙之类的，问知识库外的我也就会这句，没办法，设定是这样的",
            "sources": "这个回答不了",
        }
        conversation_manager.add_message(session_id, "assistant", answer["answer"])
        return answer

    if intent == "clarify":
        answer = {
            "query": query,
            "answer": "能描述的更仔细具体些吗？学术些我也能听懂",
            "sources": "这个没来源，先问问",
        }
        conversation_manager.add_message(session_id, "assistant", answer["answer"])
        return answer

    history = conversation_manager.get_history(session_id)
    history_str = "\n".join([f"{msg['role']}: {msg['content']}" for msg in history])

    if history:
        rewrite_query_prompt = f"""
            历史对话：{history_str}
            当前用户问题：{query}
            请结合历史，把当前问题补全为完整、独立、清晰的问题，只输出补全后的问题。
            """
        final_query = llm.invoke(rewrite_query_prompt).content.strip()
    else:
        final_query = query

    candidates = multi_query_retrieve(final_query)
    candidate_docs = [doc for doc, score in candidates]
    retrieved_docs = rerank_documents(query, candidate_docs)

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

    context = "\n\n---\n\n".join(context_part)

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

    response = llm.invoke(prompt)
    answer_text = response.content

    the_result = {
        "query": query,
        "answer": answer_text,
        "sources": sources,
    }

    conversation_manager.add_message(session_id, "assistant", answer_text)

    if semantic_cache is not None:
        semantic_cache.set(session_id, query, the_result)

    return the_result


if __name__ == "__main__":
    test_question = "螺丝滑牙的原因是什么？"
    result = chat_with_rag(test_question)

    print("\n" + "=" * 80)
    print(f"测试问题：{result['query']}")
    print("=" * 80)
    print(f"\n模型生成答案：\n{result['answer']}")

    print("\n" + "-" * 80)
    print("答案溯源来源（引用文档）：")
    print("-" * 80)
    for index, source in enumerate(result["sources"], 1):
        print(f"【来源{index}】")
        print(f"文档切片ID:{source['chunk_id']}")
        print(f"文档名字：{source['file']}")
        print(f"页码：第{source['page']}页")
        print("-" * 40)
