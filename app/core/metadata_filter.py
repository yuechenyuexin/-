"""Query-time 动态 Metadata Filter（规则优先 + LLM fallback + 逐级放宽）"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Optional

from app.core.config import (
    METADATA_CONFIDENCE_THRESHOLD,
    METADATA_FILTER_ENABLED,
    METADATA_FILTER_MIN_RESULTS,
)
from app.core.llm import llm
from app.core.metadata.schema import MetadataFilter
from app.utils.logger import log_info

# ---------- 规则词典 ----------

MATERIAL_RULES: list[tuple[tuple[str, ...], str]] = [
    (("PA-GF", "玻纤增强", "GF30", "GF25"), "PA-GF"),
    (("PP", "聚丙烯"), "PP"),
    (("ABS",), "ABS"),
    (("PC", "聚碳酸酯"), "PC"),
    (("PA66", "PA6", "尼龙", "PA"), "PA"),
    (("PE", "聚乙烯"), "PE"),
    (("PVC",), "PVC"),
]

DEFECT_TOPIC_RULES: list[tuple[tuple[str, ...], str, str]] = [
    (("滑牙", "stripping"), "stripping", "stripping"),
    (("缩水", "缩痕"), "shrinkage", "shrinkage"),
    (("熔接线", "weld line", "welding line"), "weld_line", "weld_line"),
    (("翘曲", "变形"), "warpage", "warpage"),
    (("玻纤外露", "纤维外露"), "fiber_exposure", "fiber_exposure"),
    (("预孔", "底孔"), "pre_hole", ""),
    (("拔模", "脱模斜度", "脱模角"), "draft_angle", ""),
    (("扭矩",), "torque", ""),
    (("加强筋",), "rib", ""),
    (("壁厚",), "wall_thickness", ""),
]

DEFECT_HINT_WORDS = ("滑牙", "缩水", "熔接线", "翘曲", "玻纤", "缺陷", "stripping")

NUMERIC_INTENT_PATTERN = re.compile(r"\d|多少|最小|最大|尺寸|规范|要求|角度|扭矩|毫米|mm|°")

# 结构化 filter 事件，供 evaluate/filter_metrics 统计
filter_events: list[dict[str, Any]] = []


@dataclass
class FilterContext:
    """一次检索使用的 filter 上下文"""

    query: str
    metadata_filter: MetadataFilter
    source: str = "none"  # rule | llm | none
    triggered: bool = False
    fallback_level: int = 0
    fallback_reason: Optional[str] = None
    result_count: int = 0

    def to_dict(self) -> dict:
        mf = self.metadata_filter
        return {
            "triggered": self.triggered,
            "source": self.source,
            "fallback_level": self.fallback_level,
            "fallback_reason": self.fallback_reason,
            "result_count": self.result_count,
            "filter": {
                "doc_category": mf.doc_category,
                "material_types": mf.material_types,
                "defect_types": mf.defect_types,
                "topic_tags": mf.topic_tags,
                "filter_confidence": mf.filter_confidence,
            },
        }


def clear_filter_events() -> None:
    filter_events.clear()


def _text_contains(text: str, keyword: str) -> bool:
    if keyword.isascii() and len(keyword) <= 3:
        return keyword.upper() in text.upper()
    return keyword in text


def _extract_materials(text: str) -> list[str]:
    found: list[str] = []
    for keywords, code in MATERIAL_RULES:
        if any(_text_contains(text, kw) for kw in keywords):
            if code not in found:
                found.append(code)
    return found


def _extract_defects_and_topics(text: str) -> tuple[list[str], list[str]]:
    defects: list[str] = []
    topics: list[str] = []
    for keywords, defect, topic in DEFECT_TOPIC_RULES:
        if any(_text_contains(text, kw) for kw in keywords):
            if defect and defect not in defects:
                defects.append(defect)
            if topic and topic not in topics:
                topics.append(topic)
    return defects, topics


def _infer_doc_category(text: str, defects: list[str]) -> Optional[str]:
    has_defect = bool(defects) or any(w in text for w in DEFECT_HINT_WORDS)
    if has_defect and any(w in text for w in ("原因", "为什么", "如何", "规避", "怎么")):
        return "defect_analysis"
    if any(w in text for w in ("多少", "最小", "尺寸", "规范", "要求", "角度", "关键尺寸")):
        return "design_spec"
    if any(w in text for w in ("对比", "区别", "相比", "差异")) and _extract_materials(text):
        return "material_guide"
    if any(w in text for w in ("装配", "锁紧", "自攻", "螺丝")):
        return "assembly_process"
    return None


def _count_dimensions(mf: MetadataFilter) -> int:
    n = 0
    if mf.doc_category:
        n += 1
    if mf.material_types:
        n += 1
    if mf.defect_types:
        n += 1
    if mf.topic_tags:
        n += 1
    return n


def extract_filter_by_rules(query: str) -> MetadataFilter:
    text = query.strip()
    materials = _extract_materials(text)
    defects, topics = _extract_defects_and_topics(text)
    doc_category = _infer_doc_category(text, defects)

    mf = MetadataFilter(
        doc_category=doc_category,  # type: ignore
        material_types=",".join(materials) if materials else None,
        defect_types=",".join(defects) if defects else None,
        topic_tags=",".join(topics) if topics else None,
    )

    dims = _count_dimensions(mf)
    if dims >= 2:
        mf.filter_confidence = 0.9
    elif dims == 1:
        mf.filter_confidence = 0.7
    else:
        mf.filter_confidence = 0.3

    return mf


def _needs_llm_fallback(query: str, mf: MetadataFilter, history: Optional[str]) -> bool:
    if _count_dimensions(mf) == 0:
        return True
    materials = _extract_materials(query)
    if len(materials) >= 2 and any(w in query for w in ("对比", "区别", "相比", "和", "与")):
        return True
    if _count_dimensions(mf) >= 2 and mf.filter_confidence < 0.7:
        return True
    if history and len(query.strip()) < 12:
        return True
    return False


def extract_filter_by_llm(query: str, history: Optional[str] = None) -> MetadataFilter:
    log_info("Filter LLM fallback")
    prompt = f"""从用户问题中提取检索 filter，用于制造业塑胶件/自攻螺丝知识库。
历史（可为空）：{history or '无'}
问题：{query}

请提取 doc_category、material_types（逗号分隔）、defect_types、topic_tags。
无则对应字段留 null。filter_confidence 填 0.0-1.0。"""
    structured = llm.with_structured_output(MetadataFilter)
    result: MetadataFilter = structured.invoke(prompt)
    if result.filter_confidence <= 0:
        result.filter_confidence = 0.75
    return result


def extract_filter_hybrid(
    query: str,
    history: Optional[str] = None,
) -> FilterContext:
    if not METADATA_FILTER_ENABLED:
        return FilterContext(
            query=query,
            metadata_filter=MetadataFilter(),
            source="none",
            triggered=False,
        )

    mf = extract_filter_by_rules(query)
    source = "rule"

    if _needs_llm_fallback(query, mf, history):
        try:
            mf = extract_filter_by_llm(query, history)
            source = "llm"
        except Exception as exc:
            log_info(f"Filter LLM 失败，保留规则结果: {exc}")

    triggered = _count_dimensions(mf) > 0 or mf.doc_category is not None
    log_info(
        f"Filter 提取 [{source}]: category={mf.doc_category}, "
        f"material={mf.material_types}, defect={mf.defect_types}, "
        f"topic={mf.topic_tags}, conf={mf.filter_confidence}"
    )
    return FilterContext(
        query=query,
        metadata_filter=mf,
        source=source,
        triggered=triggered,
    )


# ---------- Chroma where + 子集匹配 ----------

def build_chroma_where(mf: MetadataFilter, level: int) -> Optional[dict]:
    """构建 Chroma where；材料/缺陷/主题主要靠 post-filter"""
    if level >= 4:
        return None

    parts: list[dict] = [{"confidence": {"$gte": METADATA_CONFIDENCE_THRESHOLD}}]

    if level <= 2 and mf.doc_category:
        parts.append({"doc_category": {"$eq": mf.doc_category}})

    if len(parts) == 1:
        return parts[0]
    return {"$and": parts}


def _comma_contains(field_value: str, target: str) -> bool:
    if not field_value or not target:
        return False
    items = {x.strip() for x in field_value.split(",") if x.strip()}
    targets = {x.strip() for x in target.split(",") if x.strip()}
    return bool(items & targets)


def metadata_matches(mf: MetadataFilter, doc_meta: dict, level: int) -> bool:
    """按 fallback level 判断 chunk metadata 是否匹配"""
    if level >= 4:
        return True

    conf = doc_meta.get("confidence", 0)
    try:
        if float(conf) < METADATA_CONFIDENCE_THRESHOLD:
            return False
    except (TypeError, ValueError):
        return False

    if level <= 2 and mf.doc_category:
        if doc_meta.get("doc_category") != mf.doc_category:
            return False

    if level <= 1 and mf.material_types:
        if not _comma_contains(doc_meta.get("material_types", ""), mf.material_types):
            return False

    if level <= 0:
        if mf.defect_types and mf.defect_types != "none":
            if not _comma_contains(doc_meta.get("defect_types", ""), mf.defect_types):
                return False
        if mf.topic_tags:
            if not _comma_contains(doc_meta.get("topic_tags", ""), mf.topic_tags):
                return False

    return True


def get_allowed_chunk_ids(mf: MetadataFilter, level: int, all_chunks: list) -> set[str]:
    return {
        c.metadata["chunk_id"]
        for c in all_chunks
        if metadata_matches(mf, c.metadata, level)
    }


def record_filter_event(
    query: str,
    level: int,
    result_count: int,
    reason: Optional[str],
    mf: MetadataFilter,
    source: str,
) -> None:
    event = {
        "query": query,
        "level": level,
        "result_count": result_count,
        "reason": reason,
        "source": source,
        "filter": mf.model_dump(exclude_none=True),
    }
    filter_events.append(event)
    log_info(f"Filter L{level}: count={result_count}, reason={reason}")


def resolve_filter_level(
    mf: MetadataFilter,
    all_chunks: list,
    count_fn,
    query: str,
    source: str,
) -> tuple[int, Optional[str], int]:
    """
    逐级放宽 filter，直到结果数 >= MIN 或 level=4。
    count_fn(level) -> result_count
    """
    reasons = {
        1: "drop_defect_topic",
        2: "drop_material",
        3: "confidence_only",
        4: "all_levels_exhausted",
    }

    for level in range(5):
        count = count_fn(level)
        if count >= METADATA_FILTER_MIN_RESULTS or level == 4:
            reason = reasons.get(level) if level > 0 and count < METADATA_FILTER_MIN_RESULTS else None
            if level == 4 and count < METADATA_FILTER_MIN_RESULTS:
                reason = "all_levels_exhausted"
            record_filter_event(query, level, count, reason, mf, source)
            return level, reason, count

    return 4, "all_levels_exhausted", count_fn(4)
