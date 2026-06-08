"""Metadata Schema 定义（Chroma 兼容：值为 str / int / float / bool）"""

from typing import Literal, Optional

from pydantic import BaseModel, Field

DocCategory = Literal[
    "material_guide",
    "defect_analysis",
    "design_spec",
    "assembly_process",
    "fastener_spec",
    "general",
]

ProductDomain = Literal[
    "plastic_part",
    "fastener",
    "assembly",
    "injection_molding",
    "general",
]

ChunkStrategy = Literal["default", "large_spec", "heading_aware"]

ContentType = Literal[
    "spec_table",
    "narrative",
    "checklist",
    "cause_analysis",
    "general",
]

AnnotationSource = Literal["manifest", "rule", "llm"]


class DocumentMeta(BaseModel):
    """文档级 metadata（写入每个 chunk 继承）"""

    doc_category: DocCategory = "general"
    product_domain: ProductDomain = "general"
    material_types: str = ""  # 逗号分隔，如 "PP,ABS,PC"
    doc_title: str = ""
    doc_version: str = "v1.0"
    language: str = "zh"
    chunk_strategy: ChunkStrategy = "default"


class ChunkMeta(BaseModel):
    """块级 metadata"""

    topic_tags: str = ""  # 逗号分隔
    defect_types: str = "none"
    content_type: ContentType = "general"
    section_title: str = ""
    has_numeric_spec: bool = False
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    annotation_source: AnnotationSource = "rule"


class MetadataFilter(BaseModel):
    """Phase 2 动态 Filter 用（Phase 1 仅定义 Schema）"""

    doc_category: Optional[DocCategory] = None
    material_types: Optional[str] = None
    defect_types: Optional[str] = None
    topic_tags: Optional[str] = None
    filter_confidence: float = 0.0


def merge_to_flat_dict(doc: DocumentMeta, chunk: ChunkMeta) -> dict:
    """合并为 Chroma metadata 扁平 dict"""
    return {
        **doc.model_dump(),
        **chunk.model_dump(),
    }
