"""按文档类型动态分块"""

import re
from collections import defaultdict
from typing import List

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import (
    CHUNK_OVERLAP_DEFAULT,
    CHUNK_OVERLAP_LARGE,
    CHUNK_SIZE_DEFAULT,
    CHUNK_SIZE_LARGE,
)
from app.core.metadata.schema import DocumentMeta
from app.utils.logger import log_info

SEPARATORS = ["\n\n", "\n", "。", "！", "？", " ", ""]

HEADING_SPLIT_PATTERN = re.compile(
    r"(?=(?:^|\n)\s*(?:第[一二三四五六七八九十百]+[章节节]\s|\d+(?:\.\d+){0,3}\s+)[^\n]{2,60})",
    re.MULTILINE,
)


def _make_splitter(chunk_size: int, chunk_overlap: int) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=SEPARATORS,
    )


def _split_by_headings(text: str) -> List[str]:
    parts = HEADING_SPLIT_PATTERN.split(text)
    return [p.strip() for p in parts if p and p.strip()]


def split_documents_with_strategy(docs: List[Document]) -> List[Document]:
    """按文档 chunk_strategy 分块，保留/继承 metadata"""
    by_file: dict[str, list[Document]] = defaultdict(list)
    for doc in docs:
        filename = doc.metadata.get("filename", "")
        by_file[filename].append(doc)

    all_chunks: List[Document] = []

    for filename, file_docs in by_file.items():
        strategy = file_docs[0].metadata.get("chunk_strategy", "default")
        base_meta = {k: v for k, v in file_docs[0].metadata.items() if k != "page"}
        base_meta["page"] = file_docs[0].metadata.get("page", 0)

        if strategy == "heading_aware":
            merged_text = "\n\n".join(d.page_content for d in file_docs)
            sections = _split_by_headings(merged_text)
            splitter = _make_splitter(CHUNK_SIZE_LARGE, CHUNK_OVERLAP_LARGE)
            for section in sections:
                section_title = section.split("\n", 1)[0][:80] if section else ""
                for chunk in splitter.split_text(section):
                    if not chunk.strip():
                        continue
                    meta = {
                        **base_meta,
                        "section_title": section_title or base_meta.get("section_title", ""),
                    }
                    all_chunks.append(Document(page_content=chunk.strip(), metadata=meta))
        elif strategy == "large_spec":
            splitter = _make_splitter(CHUNK_SIZE_LARGE, CHUNK_OVERLAP_LARGE)
            for doc in file_docs:
                for chunk in splitter.split_documents([doc]):
                    if chunk.page_content.strip():
                        all_chunks.append(chunk)
        else:
            splitter = _make_splitter(CHUNK_SIZE_DEFAULT, CHUNK_OVERLAP_DEFAULT)
            for doc in file_docs:
                for chunk in splitter.split_documents([doc]):
                    if chunk.page_content.strip():
                        all_chunks.append(chunk)

        log_info(f"分块 {filename}: strategy={strategy} -> 累计 {len(all_chunks)} chunks")

    return all_chunks


def apply_document_metadata(docs: List[Document], doc_meta_map: dict[str, DocumentMeta]) -> List[Document]:
    """为每页 Document 注入文档级 metadata"""
    result = []
    for doc in docs:
        filename = doc.metadata.get("filename", "")
        if filename in doc_meta_map:
            meta = doc_meta_map[filename]
            from_manifest = doc.metadata.get("_from_manifest", False)
        else:
            from app.core.metadata.rules import infer_doc_meta_from_filename

            meta = infer_doc_meta_from_filename(filename)
            from_manifest = False

        flat = meta.model_dump()
        doc.metadata.update(flat)
        doc.metadata["_from_manifest"] = from_manifest
        result.append(doc)
    return result
