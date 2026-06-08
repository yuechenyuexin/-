"""Phase 5 月度评估 Dashboard：聚合 Filter/RAG 指标，输出 JSON + HTML

用法：
  python evaluate/run_dashboard.py                 # 检索指标 + 系统状态（约 10-15 分钟）
  python evaluate/run_dashboard.py --skip-retrieval # 仅静态指标 + 已有 JSON 合并
  python evaluate/run_dashboard.py --html-only      # 从 monthly_report.json 重渲染 HTML
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_DIR))

JSON_OUT = EVAL_DIR / "monthly_report.json"
HTML_OUT = EVAL_DIR / "monthly_report.html"
BASELINE_PATH = EVAL_DIR / "baseline_results.json"
PHASE2_PATH = EVAL_DIR / "phase2_filter_metrics.json"


def _load_baseline_summary() -> dict | None:
    if not BASELINE_PATH.exists():
        return None
    data = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    results = data.get("results") or []
    completed = [r for r in results if r.get("status") == "ok"]
    return {
        "overall_status": data.get("overall_status"),
        "question_count": data.get("question_count", len(results)),
        "completed_count": len(completed),
        "pipelines": data.get("pipelines"),
        "created_at": data.get("created_at"),
    }


def build_report(*, run_retrieval: bool = True) -> dict:
    from render_html import write_dashboard_html  # noqa: E402
    from system_stats import get_checkpoint_stats, get_index_stats  # noqa: E402

    report = {
        "phase": "Phase 5 monthly dashboard",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "index_stats": get_index_stats(),
        "checkpoint_stats": get_checkpoint_stats(),
        "baseline_summary": _load_baseline_summary(),
    }

    if run_retrieval:
        from filter_metrics import run_retrieval_metrics  # noqa: E402

        report["retrieval_metrics"] = run_retrieval_metrics(PHASE2_PATH)
    elif PHASE2_PATH.exists():
        report["retrieval_metrics"] = json.loads(PHASE2_PATH.read_text(encoding="utf-8"))
    else:
        report["retrieval_metrics"] = {"note": "未运行检索评估，请执行 run_dashboard.py 或 filter_metrics.py"}

    JSON_OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_dashboard_html(report, HTML_OUT)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 5 RAG 评估 Dashboard")
    parser.add_argument("--skip-retrieval", action="store_true", help="跳过检索评估（使用已有 phase2 JSON）")
    parser.add_argument("--html-only", action="store_true", help="仅从 monthly_report.json 渲染 HTML")
    args = parser.parse_args()

    if args.html_only:
        from render_html import write_dashboard_html

        if not JSON_OUT.exists():
            raise SystemExit(f"未找到 {JSON_OUT}，请先运行 run_dashboard.py")
        report = json.loads(JSON_OUT.read_text(encoding="utf-8"))
        write_dashboard_html(report, HTML_OUT)
        print(f"HTML: {HTML_OUT}")
        return

    report = build_report(run_retrieval=not args.skip_retrieval)
    rm = report.get("retrieval_metrics", {})
    print(json.dumps({
        "json": str(JSON_OUT),
        "html": str(HTML_OUT),
        "material_p5": rm.get("material_precision_at_5_avg"),
        "filter_trigger_rate": (rm.get("filter_metrics") or {}).get("filter_trigger_rate"),
        "filter_hit_at_5": rm.get("filter_hit_at_5_avg"),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
