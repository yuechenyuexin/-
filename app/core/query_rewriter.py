from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

from app.utils.logger import log_info
from app.core.llm import llm


# 针对制造业技术文档优化的 Multi-Query Prompt
MULTI_QUERY_PROMPT = PromptTemplate(
    input_variable=["question"],
    template="""
    你是一位专业的制造业技术支持专家。
    用户的问题是：{question}
    
    请生成 ** 4个 不同的查询版本 **，从不同角度帮助检索最相关的技术文档
    请求：
    - 包括4不同视角
    - 保留专业术语，但可以用同义表达或更精确的描述
    - 每个查询独立成行，不要编号
    
    生成 4 个查询：
    """
)

chain = MULTI_QUERY_PROMPT | llm | StrOutputParser()

def generate_multi_queries(query: str, n: int = 4) -> list[str]:
    """生成多个查询版本"""
    log_info(f"Multi-Query 改写原始问题：{query}")

    result = chain.invoke({"question": query})
    queries = [q.strip() for q in result.split("\n") if q.strip() and len(q.strip()) > 5]

    # 确保至少有原始查询 + 生成的
    if not queries:
        queries = [query]
    else:
        queries = queries[:n]
        if query not in queries:
            queries.insert(0, query) # 保留原始查询
    log_info(f"生成 {len(queries)} 个查询版本")
    return queries

if __name__ == "__main__":
    queries = generate_multi_queries("螺丝为什么滑牙")
    for i, query in enumerate(queries):
        print(f"第{i+1}个问题：{query}")
