"""混合标注编排：规则优先 + LLM fallback"""

from langchain_core.documents import Document

from app.core.config import METADATA_CONFIDENCE_THRESHOLD
from app.core.metadata.llm_enricher import enrich_chunk_with_llm
from app.core.metadata.manifest import load_manifest
from app.core.metadata.rules import annotate_chunk_by_rules, infer_doc_meta_from_filename
from app.core.metadata.schema import DocumentMeta, merge_to_flat_dict
from app.core.metadata.chunking import apply_document_metadata, split_documents_with_strategy
from app.core.loader import load_documents
from app.utils.logger import log_info


def _doc_meta_from_chunk_metadata(metadata: dict) -> DocumentMeta:
    return DocumentMeta(
        doc_category=metadata.get("doc_category", "general"),
        product_domain=metadata.get("product_domain", "general"),
        material_types=metadata.get("material_types", ""),
        doc_title=metadata.get("doc_title", ""),
        doc_version=metadata.get("doc_version", "v1.0"),
        language=metadata.get("language", "zh"),
        chunk_strategy=metadata.get("chunk_strategy", "default"),
    )


def enrich_chunks_hybrid(chunks: list[Document]) -> list[Document]:
    """对分块结果执行混合标注"""
    llm_count = 0
    rule_count = 0

    for chunk in chunks:
        doc_meta = _doc_meta_from_chunk_metadata(chunk.metadata)
        from_manifest = chunk.metadata.get("_from_manifest", False)

        chunk_meta, confidence = annotate_chunk_by_rules(
            chunk.page_content,
            doc_meta,
            from_manifest=from_manifest,
        )

        need_llm = (
            confidence < METADATA_CONFIDENCE_THRESHOLD
            or (doc_meta.doc_category == "general" and len(chunk.page_content.strip()) > 50)
        )

        if need_llm:
            try:
                chunk_meta = enrich_chunk_with_llm(chunk.page_content, doc_meta)
                llm_count += 1
            except Exception as exc:
                log_info(f"LLM 标注失败，保留规则结果: {exc}")
                rule_count += 1
        else:
            rule_count += 1

        # 规则 section_title 优先（若 LLM 未填）
        if not chunk_meta.section_title:
            rule_meta, _ = annotate_chunk_by_rules(chunk.page_content, doc_meta)
            chunk_meta.section_title = rule_meta.section_title or chunk.metadata.get("section_title", "")

        flat = merge_to_flat_dict(doc_meta, chunk_meta)
        # 保留 loader 原有字段
        for key in ("source", "filename", "page"):
            if key in chunk.metadata:
                flat[key] = chunk.metadata[key]
        if chunk.metadata.get("section_title") and not flat.get("section_title"):
            flat["section_title"] = chunk.metadata["section_title"]

        chunk.metadata = flat

    total = len(chunks)
    if total:
        log_info(
            f"混合标注完成: total={total}, rule={rule_count}, llm={llm_count}, "
            f"llm_ratio={llm_count / total:.1%}"
        )
    else:
        log_info("混合标注: 0 chunks")
    return chunks


def build_enriched_chunks() -> list[Document]:
    """完整索引管道：加载 -> manifest -> 分块 -> 混合标注"""
    manifest = load_manifest()
    raw_docs = load_documents()
    if not raw_docs:
        raise ValueError("未加载到任何文档")

    doc_meta_map: dict[str, DocumentMeta] = {}
    for doc in raw_docs:
        fn = doc.metadata.get("filename", "")
        if fn in manifest:
            doc_meta_map[fn] = manifest[fn]
            doc.metadata["_from_manifest"] = True
        elif fn not in doc_meta_map:
            doc_meta_map[fn] = infer_doc_meta_from_filename(fn)

    raw_docs = apply_document_metadata(raw_docs, doc_meta_map)
    chunks = split_documents_with_strategy(raw_docs)
    log_info(f"动态分块完成: {len(chunks)} chunks")
    return enrich_chunks_hybrid(chunks)
