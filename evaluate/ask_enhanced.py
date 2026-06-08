from app.core.retriever import multi_query_retrieve
from app.core.reranker import rerank_documents
from app.core.llm import llm


def clean_markdown(text: str) -> str:
    """清除文本中的 #、*、-、** 等Markdown格式符号"""
    import re
    # 移除标题符号 #
    text = re.sub(r'#+\s?', '', text)
    text = re.sub(r'\*\*(.*?)\*\*', r'\1', text)
    text = re.sub(r'^\s*[-*]\s?', '', text, flags=re.MULTILINE)
    text = re.sub(r'\n\s*\n', '\n\n', text).strip()
    return text


def enhanced_answer(
    query: str,
    *,
    multi_query_n: int = 4,
    hybrid_k: int | None = None,
) -> str:
    candidates, filter_context = multi_query_retrieve(query, n=multi_query_n, k=hybrid_k)
    candidate_docs = [doc for doc, score in candidates]

    # Rerank 传入的是doc的列表
    retrieved_docs = rerank_documents(query, candidate_docs, filter_context=filter_context)

    context_part = []
    sources = []
    for i, doc in enumerate(retrieved_docs):
        filename = doc.metadata.get("filename", "未知")
        page = doc.metadata.get("page", "未知页码")
        if page != "未知页码":
            page = int(page) + 1  # 转为从 1 开始的页码

        context_part.append(f"【来源{i + 1}】的文件：{filename}（第{page}页 \n{doc.page_content}")
        sources.append({
            "chunk_id": doc.metadata.get("chunk_id"),
            "file": filename,
            "page": page
        })

    context = "\n\n---\n\n".join(context_part)

    prompt = f"""  
    你是一个专业的技术支持助手。请严格依据参考资料回答问题，禁止编造。  
    【输出格式铁律】：
    1. 仅使用纯中文文本，**禁止使用任何Markdown格式**（禁止#、*、-、加粗、标题、列表符号）
    2. 用中文、专业、清晰的语言回答，段落用换行分隔，不用任何特殊符号
    3. 每处关键事实必须标注来源，例如：（根据【来源1】）
    4. 答案末尾列出完整引用列表，纯文本格式
    5. 从多个维度分析答案
    6. 无相关资料则输出：无相关资料查询

    参考资料：{context}
    问题：{query}
    答案："""

    response = llm.invoke(prompt)
    answer = response.content
    answer = clean_markdown(answer)

    return answer


if __name__ == "__main__":
    # 1. 设置测试问题
    test_question = "自攻螺丝锁滑牙的核心原因有哪些？"

    # 2. 调用核心函数生成答案
    result = enhanced_answer(test_question)
    print(f"\n📝 模型生成答案：\n{result}")
