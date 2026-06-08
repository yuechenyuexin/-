"""将 monthly_report.json 渲染为 HTML Dashboard"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _esc(value: Any) -> str:
    return html.escape(str(value if value is not None else ""))


def _table_from_dict(title: str, data: dict) -> str:
    if not data:
        return f"<h3>{_esc(title)}</h3><p>无数据</p>"
    rows = "".join(
        f"<tr><td>{_esc(k)}</td><td>{_esc(v)}</td></tr>" for k, v in data.items()
    )
    return f"""
    <h3>{_esc(title)}</h3>
    <table><thead><tr><th>项</th><th>值</th></tr></thead><tbody>{rows}</tbody></table>
    """


def render_dashboard_html(report: dict[str, Any]) -> str:
    fm = report.get("retrieval_metrics", {}).get("filter_metrics", {})
    retrieval = report.get("retrieval_metrics", {})
    index_stats = report.get("index_stats", {})
    checkpoint = report.get("checkpoint_stats", {})

    details_rows = ""
    for item in retrieval.get("details", []):
        details_rows += (
            f"<tr>"
            f"<td>{_esc(item.get('subset'))}</td>"
            f"<td>{_esc(item.get('question', '')[:48])}...</td>"
            f"<td>{_esc(item.get('precision_at_5'))}</td>"
            f"<td>{_esc(item.get('filter_hit_at_5'))}</td>"
            f"<td>L{_esc(item.get('filter', {}).get('fallback_level', '-'))}</td>"
            f"</tr>"
        )

    baseline = report.get("baseline_summary")
    baseline_block = (
        f"<p>状态: {_esc(baseline.get('overall_status'))} | "
        f"完成: {_esc(baseline.get('completed_count'))}/{_esc(baseline.get('question_count'))}</p>"
        if baseline
        else "<p>未运行基线评估（可用 run_baseline.py 生成）</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8"/>
  <title>RAG 月度评估 Dashboard</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; margin: 24px; color: #1a1a1a; }}
    h1 {{ border-bottom: 2px solid #2563eb; padding-bottom: 8px; }}
    .cards {{ display: flex; flex-wrap: wrap; gap: 16px; margin: 16px 0; }}
    .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 16px; min-width: 180px; }}
    .card .value {{ font-size: 28px; font-weight: 700; color: #2563eb; }}
    table {{ border-collapse: collapse; width: 100%; margin: 12px 0 24px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    .meta {{ color: #64748b; font-size: 14px; }}
  </style>
</head>
<body>
  <h1>RAG 评估 Dashboard</h1>
  <p class="meta">生成时间: {_esc(report.get('generated_at'))} | Phase: {_esc(report.get('phase'))}</p>

  <div class="cards">
    <div class="card"><div>材料类 P@5</div><div class="value">{_esc(retrieval.get('material_precision_at_5_avg'))}</div></div>
    <div class="card"><div>Filter 触发率</div><div class="value">{_esc(fm.get('filter_trigger_rate'))}</div></div>
    <div class="card"><div>Filter Hit@5</div><div class="value">{_esc(retrieval.get('filter_hit_at_5_avg'))}</div></div>
    <div class="card"><div>Fallback 触发率</div><div class="value">{_esc(fm.get('fallback_trigger_rate'))}</div></div>
    <div class="card"><div>Chunk 数</div><div class="value">{_esc(index_stats.get('chunk_count'))}</div></div>
  </div>

  <h2>Filter 分布</h2>
  {_table_from_dict("Fallback Level", fm.get('fallback_level_distribution', {}))}
  {_table_from_dict("Fallback 原因", fm.get('fallback_reason_distribution', {}))}
  {_table_from_dict("Filter 来源", fm.get('filter_source_distribution', {}))}

  <h2>检索评估明细（6 题子集）</h2>
  <table>
    <thead><tr><th>子集</th><th>问题</th><th>P@5</th><th>Filter Hit@5</th><th>Fallback</th></tr></thead>
    <tbody>{details_rows or '<tr><td colspan="5">无数据</td></tr>'}</tbody>
  </table>

  <h2>基线评估</h2>
  {baseline_block}

  <h2>系统状态</h2>
  {_table_from_dict("索引", index_stats)}
  {_table_from_dict("Checkpointer", checkpoint)}
</body>
</html>"""


def write_dashboard_html(report: dict[str, Any], output_path: Path) -> None:
    output_path.write_text(render_dashboard_html(report), encoding="utf-8")


if __name__ == "__main__":
    import sys
    from app.core.config import PROJECT_ROOT

    json_path = PROJECT_ROOT / "evaluate" / "monthly_report.json"
    html_path = PROJECT_ROOT / "evaluate" / "monthly_report.html"
    report = json.loads(json_path.read_text(encoding="utf-8"))
    write_dashboard_html(report, html_path)
    print(f"Wrote {html_path}")
