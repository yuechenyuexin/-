"""metadata 标注质量抽检（输出 metadata_qa_report.json）"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.core.config import PROJECT_ROOT as ROOT  # noqa: E402


def sample_chunks(chunks, sample_size: int = 40) -> list:
    """按 filename 分层抽样"""
    by_file = defaultdict(list)
    for c in chunks:
        by_file[c.metadata.get("filename", "unknown")].append(c)

    if not by_file:
        return []

    per_file = max(1, sample_size // len(by_file))
    sampled = []
    for file_chunks in by_file.values():
        k = min(per_file, len(file_chunks))
        sampled.extend(random.sample(file_chunks, k))

    remaining = sample_size - len(sampled)
    pool = [c for c in chunks if c not in sampled]
    if remaining > 0 and pool:
        sampled.extend(random.sample(pool, min(remaining, len(pool))))

    return sampled[:sample_size]


def build_qa_report(chunks, output_path: Path | None = None) -> dict:
    output_path = output_path or ROOT / "metadata_qa_report.json"
    samples = sample_chunks(chunks, 40)

    entries = []
    for chunk in samples:
        m = chunk.metadata
        entries.append({
            "chunk_id": m.get("chunk_id"),
            "filename": m.get("filename"),
            "page": m.get("page"),
            "annotation_source": m.get("annotation_source"),
            "confidence": m.get("confidence"),
            "fields": {
                "doc_category": m.get("doc_category"),
                "material_types": m.get("material_types"),
                "defect_types": m.get("defect_types"),
                "content_type": m.get("content_type"),
                "has_numeric_spec": m.get("has_numeric_spec"),
                "topic_tags": m.get("topic_tags"),
                "section_title": m.get("section_title"),
            },
            "content_preview": chunk.page_content[:120],
            "manual_review": {
                "pass": None,
                "notes": "请人工核对 fields 是否准确，填写 pass: true/false",
            },
        })

    high_conf = sum(1 for e in entries if (e.get("confidence") or 0) >= 0.6)
    sources = defaultdict(int)
    for e in entries:
        sources[e.get("annotation_source", "unknown")] += 1

    report = {
        "sample_size": len(entries),
        "total_chunks": len(chunks),
        "high_confidence_ratio_in_sample": round(high_conf / len(entries), 3) if entries else 0,
        "annotation_source_distribution": dict(sources),
        "review_instruction": "人工核对后将 manual_review.pass 设为 true/false，目标准确率 >= 85%",
        "samples": entries,
    }

    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    import pickle

    from app.core.config import CHUNKS_PATH

    with open(CHUNKS_PATH, "rb") as f:
        chunks = pickle.load(f)
    report = build_qa_report(chunks)
    print(f"QA report: {ROOT / 'metadata_qa_report.json'}")
    print(f"sample_size={report['sample_size']}, sources={report['annotation_source_distribution']}")
