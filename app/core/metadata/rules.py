"""规则引擎：文件名 / 关键词 / 章节标题 / 数值检测"""

import re
from typing import Tuple

from app.core.metadata.schema import ChunkMeta, DocumentMeta

# 文件名 -> doc_category
FILENAME_CATEGORY_RULES: list[tuple[str, str]] = [
    ("设计指南", "design_spec"),
    ("设计规范", "design_spec"),
    ("缺陷", "defect_analysis"),
    ("滑牙", "defect_analysis"),
    ("装配", "assembly_process"),
    ("螺丝", "fastener_spec"),
    ("自攻", "fastener_spec"),
]

# chunk 关键词 -> (topic_tag, defect_type or None)
TOPIC_KEYWORD_RULES: list[tuple[str, str, str | None]] = [
    ("滑牙", "stripping", "stripping"),
    ("stripping", "stripping", "stripping"),
    ("预孔", "pre_hole", None),
    ("底孔", "pre_hole", None),
    ("扭矩", "torque", None),
    ("拔模", "draft_angle", None),
    ("脱模", "draft_angle", None),
    ("加强筋", "rib", None),
    ("熔接线", "weld_line", "weld_line"),
    ("缩水", "shrinkage", "shrinkage"),
    ("缩痕", "shrinkage", "shrinkage"),
    ("翘曲", "warpage", "warpage"),
    ("变形", "warpage", "warpage"),
    ("玻纤外露", "fiber_exposure", "fiber_exposure"),
    ("壁厚", "wall_thickness", None),
    ("螺纹", "thread", None),
    ("注塑", "injection", None),
]

MATERIAL_PATTERNS: list[tuple[str, str]] = [
    (r"PA-GF|PA66\s*GF|玻纤增强.*PA|GF30", "PA-GF"),
    (r"\bPP\b|聚丙烯", "PP"),
    (r"\bABS\b", "ABS"),
    (r"\bPC\b|聚碳酸酯", "PC"),
    (r"\bPA\b|尼龙|PA66", "PA"),
    (r"\bPE\b|聚乙烯", "PE"),
    (r"PVC", "PVC"),
]

NUMERIC_SPEC_PATTERN = re.compile(
    r"\d+(?:\.\d+)?(?:\s*(?:mm|cm|μm|°|度|N·m|Nm|N\.m|%|MPa|GPa|g|kg))",
    re.IGNORECASE,
)

HEADING_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:第[一二三四五六七八九十百]+章|[\d]+(?:\.[\d]+)*)\s+[^\n]{2,40}",
    re.MULTILINE,
)

SECTION_INLINE_PATTERN = re.compile(
    r"^[\d]+(?:\.[\d]+){0,3}\s+[^\n]{2,50}",
    re.MULTILINE,
)


def infer_doc_meta_from_filename(filename: str) -> DocumentMeta:
    doc_category = "general"
    product_domain = "general"
    chunk_strategy = "default"

    for keyword, category in FILENAME_CATEGORY_RULES:
        if keyword in filename:
            doc_category = category  # type: ignore
            break

    if "设计" in filename or "指南" in filename or "手册" in filename:
        product_domain = "plastic_part"
        chunk_strategy = "heading_aware"
        if doc_category == "general":
            doc_category = "design_spec"
    elif "螺丝" in filename or "自攻" in filename:
        product_domain = "assembly"
        if doc_category == "general":
            doc_category = "defect_analysis"

    materials = extract_materials(filename)
    title = filename.replace(".pdf", "")

    if doc_category in ("design_spec", "fastener_spec"):
        chunk_strategy = "heading_aware" if doc_category == "design_spec" else "large_spec"

    return DocumentMeta(
        doc_category=doc_category,  # type: ignore
        product_domain=product_domain,  # type: ignore
        material_types=materials,
        doc_title=title,
        doc_version="v1.0",
        language="zh",
        chunk_strategy=chunk_strategy,  # type: ignore
    )


def extract_materials(text: str) -> str:
    found: list[str] = []
    for pattern, label in MATERIAL_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            if label not in found:
                found.append(label)
    return ",".join(found)


def extract_section_title(content: str) -> str:
    match = SECTION_INLINE_PATTERN.search(content.strip())
    if match:
        return match.group(0).strip()[:80]
    match = HEADING_PATTERN.search(content)
    if match:
        return match.group(0).strip()[:80]
    return ""


def annotate_chunk_by_rules(
    content: str,
    doc_meta: DocumentMeta,
    *,
    from_manifest: bool = False,
) -> Tuple[ChunkMeta, float]:
    """规则标注 chunk，返回 ChunkMeta 与 confidence"""
    text = content.strip()
    lower = text.lower()

    topic_tags: list[str] = []
    defect_types: list[str] = []

    for keyword, tag, defect in TOPIC_KEYWORD_RULES:
        if keyword.lower() in lower or keyword in text:
            if tag not in topic_tags:
                topic_tags.append(tag)
            if defect and defect not in defect_types:
                defect_types.append(defect)

    chunk_materials = extract_materials(text)
    if chunk_materials:
        merged = set(doc_meta.material_types.split(",")) | set(chunk_materials.split(","))
        merged.discard("")
        doc_meta.material_types = ",".join(sorted(merged))

    has_numeric = bool(NUMERIC_SPEC_PATTERN.search(text))
    content_type = "general"
    if has_numeric and len(re.findall(r"\d", text)) >= 2:
        content_type = "spec_table"
    elif any(k in text for k in ("原因", "导致", "因为")):
        content_type = "cause_analysis"
    elif any(k in text for k in ("要求", "应", "不得", "必须", "建议")):
        content_type = "checklist"
    else:
        content_type = "narrative"

    section_title = extract_section_title(text)

    keyword_hits = len(topic_tags) + (1 if has_numeric else 0) + (1 if section_title else 0)

    if from_manifest:
        confidence = 1.0
    elif keyword_hits >= 2:
        confidence = 0.85
    elif keyword_hits == 1:
        confidence = 0.7
    else:
        confidence = 0.3

    if not defect_types:
        defect_types = ["none"]

    return ChunkMeta(
        topic_tags=",".join(topic_tags),
        defect_types=",".join(defect_types),
        content_type=content_type,  # type: ignore
        section_title=section_title,
        has_numeric_spec=has_numeric,
        confidence=confidence,
        annotation_source="manifest" if from_manifest else "rule",
    ), confidence
