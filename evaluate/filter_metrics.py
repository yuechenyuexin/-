"""Phase 2/5 检索与 Filter 评估指标"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from app.core.metadata_filter import (
    FilterContext,
    clear_filter_events,
    filter_events,
    metadata_matches,
)
from app.core.retriever import multi_query_retrieve

MATERIAL_EVAL_QUESTIONS = [
    "PP材料为什么比ABS更容易出现滑牙问题？",
    "ABS、PP、PC三种材料的最小拔模角度分别是多少？",
    "玻纤增强型PA材料在设计时需要注意什么？",
]

SPEC_EVAL_QUESTIONS = [
    "自攻螺丝预孔过小会导致什么问题？",
    "加强筋设计有哪些关键尺寸要求？",
    "锁紧扭矩超标对塑胶螺纹有什么影响？",
]

ALL_EVAL_QUESTIONS = MATERIAL_EVAL_QUESTIONS + SPEC_EVAL_QUESTIONS


def precision_at_k(retrieved_docs: list, query: str, k: int = 5) -> float:
    """材料类：TopK 中 material_types 与问题所指材料匹配的比例"""
    from app.core.metadata_filter import _extract_materials

    materials = _extract_materials(query)
    if not materials:
        return 0.0

    top = retrieved_docs[:k]
    if not top:
        return 0.0

    hits = 0
    for doc in top:
        doc_mats = {x.strip() for x in doc.metadata.get("material_types", "").split(",") if x.strip()}
        if doc_mats & set(materials):
            hits += 1
    return hits / len(top)


def filter_hit_at_k(docs: list, ctx: FilterContext, k: int = 5) -> float | None:
    """Filter 触发时 TopK 中 metadata 匹配 filter 条件的比例"""
    if not ctx.triggered:
        return None

    mf = ctx.metadata_filter
    level = ctx.fallback_level
    top = docs[:k]
    if not top:
        return 0.0

    hits = sum(1 for doc in top if metadata_matches(mf, doc.metadata, level))
    return hits / len(top)


def summarize_filter_events() -> dict[str, Any]:
    if not filter_events:
        return {
            "filter_event_count": 0,
            "filter_trigger_rate": 0.0,
            "fallback_trigger_rate": 0.0,
        }

    levels = Counter(e["level"] for e in filter_events)
    reasons = Counter(e.get("reason") or "none" for e in filter_events)
    sources = Counter(e.get("source") for e in filter_events)
    triggered = sum(1 for e in filter_events if e.get("filter"))
    fallback = sum(1 for e in filter_events if e.get("level", 0) > 0)

    return {
        "filter_event_count": len(filter_events),
        "fallback_level_distribution": dict(levels),
        "fallback_reason_distribution": dict(reasons),
        "filter_source_distribution": dict(sources),
        "filter_trigger_rate": round(triggered / len(filter_events), 3),
        "fallback_trigger_rate": round(fallback / len(filter_events), 3),
    }


def run_retrieval_metrics(output_path: Path | None = None) -> dict[str, Any]:
    clear_filter_events()
    material_p5: list[float] = []
    filter_hits: list[float] = []
    details = []

    for q in ALL_EVAL_QUESTIONS:
        results, ctx = multi_query_retrieve(q)
        docs = [d for d, _ in results]
        p5 = precision_at_k(docs, q, 5)
        hit = filter_hit_at_k(docs, ctx, 5)

        if q in MATERIAL_EVAL_QUESTIONS:
            material_p5.append(p5)
        if hit is not None:
            filter_hits.append(hit)

        details.append({
            "question": q,
            "subset": "material" if q in MATERIAL_EVAL_QUESTIONS else "spec",
            "precision_at_5": round(p5, 3),
            "filter_hit_at_5": round(hit, 3) if hit is not None else None,
            "filter": ctx.to_dict(),
            "top_categories": [d.metadata.get("doc_category") for d in docs[:5]],
        })

    report = {
        "material_precision_at_5_avg": round(sum(material_p5) / len(material_p5), 3) if material_p5 else 0.0,
        "filter_hit_at_5_avg": round(sum(filter_hits) / len(filter_hits), 3) if filter_hits else 0.0,
        "filter_metrics": summarize_filter_events(),
        "details": details,
    }

    if output_path:
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    return report


# 兼容旧入口
run_phase2_metrics = run_retrieval_metrics


if __name__ == "__main__":
    from app.core.config import PROJECT_ROOT

    path = PROJECT_ROOT / "evaluate" / "phase2_filter_metrics.json"
    report = run_retrieval_metrics(path)
    print(json.dumps(report, ensure_ascii=False, indent=2))
