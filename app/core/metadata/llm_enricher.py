"""低置信度 chunk 的 LLM structured output 标注"""

from langchain_core.prompts import ChatPromptTemplate

from app.core.llm import llm
from app.core.metadata.schema import ChunkMeta, DocumentMeta
from app.utils.logger import log_info

PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        "你是制造业文档 metadata 标注助手。根据 chunk 文本和文档上下文，输出结构化字段。"
        "topic_tags 和 defect_types 用英文逗号分隔；无则 topic_tags 留空、defect_types 填 none。"
        "content_type 只能是 spec_table/narrative/checklist/cause_analysis/general 之一。",
    ),
    (
        "human",
        "文档类别: {doc_category}\n"
        "材料: {material_types}\n"
        "文档标题: {doc_title}\n\n"
        "Chunk 文本:\n{content}\n\n"
        "请提取 metadata。",
    ),
])


def enrich_chunk_with_llm(content: str, doc_meta: DocumentMeta) -> ChunkMeta:
    log_info("LLM fallback 标注 chunk")
    structured = llm.with_structured_output(ChunkMeta)
    chain = PROMPT | structured
    result: ChunkMeta = chain.invoke({
        "doc_category": doc_meta.doc_category,
        "material_types": doc_meta.material_types or "未知",
        "doc_title": doc_meta.doc_title or "未知",
        "content": content[:500],
    })
    result.annotation_source = "llm"
    result.confidence = max(result.confidence, 0.75)
    if not result.defect_types:
        result.defect_types = "none"
    return result
