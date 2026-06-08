import re

from sentence_transformers import CrossEncoder

from app.core.metadata_filter import FilterContext, _extract_materials
from app.utils.logger import log_info

NUMERIC_INTENT_PATTERN = re.compile(
    r"\d|多少|最小|最大|尺寸|规范|要求|角度|扭矩|毫米|mm|°"
)

reranker_model = CrossEncoder(
    "BAAI/bge-reranker-v2-m3",
    device="cuda",
    max_length=512,
)


def _comma_items(value: str) -> set[str]:
    if not value:
        return set()
    return {x.strip() for x in value.split(",") if x.strip() and x.strip() != "none"}


def compute_metadata_bonus(
    query: str,
    doc_meta: dict,
    filter_context: FilterContext | None,
) -> float:
    bonus = 0.0
    query_materials = _extract_materials(query)
    doc_materials = _comma_items(doc_meta.get("material_types", ""))

    if query_materials:
        if doc_materials & set(query_materials):
            bonus += 0.08
        elif doc_materials and not (doc_materials & set(query_materials)):
            bonus -= 0.12

    if filter_context and filter_context.metadata_filter:
        mf = filter_context.metadata_filter
        if mf.defect_types:
            if _comma_items(doc_meta.get("defect_types", "")) & _comma_items(mf.defect_types):
                bonus += 0.10
        if mf.topic_tags:
            if _comma_items(doc_meta.get("topic_tags", "")) & _comma_items(mf.topic_tags):
                bonus += 0.06

    if NUMERIC_INTENT_PATTERN.search(query) and doc_meta.get("has_numeric_spec"):
        bonus += 0.05

    return bonus


def rerank_documents(
    query: str,
    docs: list,
    top_n: int = 5,
    filter_context: FilterContext | None = None,
):
    """CrossEncoder 重排 + metadata 软加权"""
    if not docs:
        return []

    log_info(f"Rerank {len(docs)} 个候选 -> Top {top_n} (metadata bonus)")

    pairs = [[query, doc.page_content] for doc in docs]
    scores = reranker_model.predict(pairs)

    scored = []
    for doc, base_score in zip(docs, scores):
        bonus = compute_metadata_bonus(query, doc.metadata, filter_context)
        scored.append((doc, float(base_score) + bonus))

    scored.sort(key=lambda x: x[1], reverse=True)
    return [doc for doc, _ in scored[:top_n]]
