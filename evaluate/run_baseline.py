"""Phase 0 基线评估：10 题 × basic / enhanced，输出 baseline_results.json

性能说明（单题耗时主要来自 LLM，非 10 题本身）：
  - basic:   ~1 次 Embedding + 1 次 Chat  ≈ 25-35s
  - enhanced: 1 次 Multi-Query Chat + 5 次 Embedding + Rerank + 1 次 Chat ≈ 50-120s
  - 10 题串行全量约 15-25 分钟；可用 --fast 或 --enhanced-only 加速

用法：
  python evaluate/run_baseline.py              # 全量 10 题 × 2 pipeline
  python evaluate/run_baseline.py --quick      # 仅第 1 题（冒烟）
  python evaluate/run_baseline.py --fast       # 推荐：仅 enhanced + 轻量检索
  python evaluate/run_baseline.py --enhanced-only
  python evaluate/run_baseline.py --skip-preflight
"""

import argparse
import json
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EVAL_DIR))

TEST_QUESTIONS = [
    "自攻螺丝锁滑牙的核心原因有哪些？",
    "PP材料为什么比ABS更容易出现滑牙问题？",
    "自攻螺丝预孔过小会导致什么问题？",
    "锁紧扭矩超标对塑胶螺纹有什么影响？",
    "如何通过螺丝设计来减少滑牙？",
    "塑胶件壁厚不均匀会导致哪些缺陷？",
    "ABS、PP、PC三种材料的最小拔模角度分别是多少？",
    "加强筋设计有哪些关键尺寸要求？",
    "注塑成型中熔接线是如何产生的？如何规避？",
    "玻纤增强型PA材料在设计时需要注意什么？",
]

# --fast 模式：与生产 pipeline 结构相同，降低检索宽度以缩短基线耗时
FAST_MULTI_QUERY_N = 2
FAST_HYBRID_K = 15


def _log(msg: str) -> None:
    ts = datetime.now().strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def preflight_check(*, skip_chat: bool = False) -> None:
    import os

    from dotenv import load_dotenv
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

    load_dotenv(PROJECT_ROOT / ".env")
    _log("Preflight: 校验 Embedding API...")
    emb = OpenAIEmbeddings(
        api_key=os.getenv("MY_API_KEY"),
        base_url=os.getenv("MY_BASE_URL"),
        model=os.getenv("MY_EMBEDDING_MODEL"),
        check_embedding_ctx_length=False,
    )
    vec = emb.embed_query("preflight")
    _log(f"Preflight: Embedding OK (dim={len(vec)})")

    if skip_chat:
        _log("Preflight: 跳过 Chat 校验（--skip-preflight-chat）")
        return

    _log("Preflight: 校验 Chat API（大模型可能较慢）...")
    llm = ChatOpenAI(
        api_key=os.getenv("MY_API_KEY"),
        base_url=os.getenv("MY_BASE_URL"),
        model=os.getenv("MY_MODEL_NAME"),
        temperature=0,
        max_tokens=8,
    )
    resp = llm.invoke("ok")
    _log(f"Preflight: Chat OK ({resp.content[:16]!r})")


def _estimate_seconds(
    n_questions: int,
    run_basic: bool,
    run_enhanced: bool,
    fast: bool,
) -> int:
    preflight = 5 if run_basic or run_enhanced else 0
    startup = 25
    basic_per_q = 30 if run_basic else 0
    enhanced_per_q = (45 if fast else 75) if run_enhanced else 0
    return preflight + startup + n_questions * (basic_per_q + enhanced_per_q)


def run_baseline(
    questions: list[str],
    *,
    start_id: int = 1,
    run_basic: bool = True,
    run_enhanced: bool = True,
    fast: bool = False,
    output_path: Path | None = None,
    existing_results: list | None = None,
) -> dict:
    from ask_basic import basic_answer  # noqa: E402
    from ask_enhanced import enhanced_answer  # noqa: E402

    multi_query_n = FAST_MULTI_QUERY_N if fast else 4
    hybrid_k = FAST_HYBRID_K if fast else None

    results = list(existing_results or [])
    errors = []
    pipelines = []
    if run_basic:
        pipelines.append("basic")
    if run_enhanced:
        pipelines.append("enhanced")

    est = _estimate_seconds(len(questions), run_basic, run_enhanced, fast)
    _log(f"预计耗时约 {est // 60} 分 {est % 60} 秒（{len(questions)} 题, pipelines={pipelines}, fast={fast}）")

    _log("加载检索模块（Reranker 首次约 20s）...")
    t0 = time.perf_counter()
    from app.core.retriever import vectorstore  # noqa: F401

    _log(f"检索模块就绪 ({time.perf_counter() - t0:.1f}s)")

    payload_base = {
        "phase": "Phase 0 baseline",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "question_count": len(TEST_QUESTIONS),
        "pipelines": pipelines,
        "fast_mode": fast,
        "notes": "basic=向量k5+Chat; enhanced=Multi-Query+Hybrid+Rerank+Chat",
        "errors": errors,
        "results": results,
    }

    for offset, question in enumerate(questions):
        i = start_id + offset
        entry = {
            "id": i,
            "question": question,
            "basic_answer": None,
            "enhanced_answer": None,
            "status": "pending",
            "error": None,
            "elapsed_seconds": {},
        }
        _log(f"[{i}/{len(TEST_QUESTIONS)}] {question}")

        if run_basic:
            t_basic = time.perf_counter()
            try:
                _log("  -> basic: Embedding + Chat...")
                basic = basic_answer(question)
                entry["basic_answer"] = basic
                entry["elapsed_seconds"]["basic"] = round(time.perf_counter() - t_basic, 1)
                _log(f"  -> basic 完成 ({entry['elapsed_seconds']['basic']}s)")
            except Exception as exc:
                entry["error"] = f"basic: {exc}"
                errors.append({"id": i, "pipeline": "basic", "error": str(exc)})
                _log(f"  -> basic 失败: {exc}")

        if run_enhanced:
            t_enh = time.perf_counter()
            try:
                _log(
                    f"  -> enhanced: Multi-Query(n={multi_query_n}) + Hybrid(k={hybrid_k or 30}) + Rerank + Chat..."
                )
                enhanced = enhanced_answer(
                    question,
                    multi_query_n=multi_query_n,
                    hybrid_k=hybrid_k,
                )
                entry["enhanced_answer"] = enhanced
                entry["elapsed_seconds"]["enhanced"] = round(time.perf_counter() - t_enh, 1)
                _log(f"  -> enhanced 完成 ({entry['elapsed_seconds']['enhanced']}s)")
            except Exception as exc:
                err = f"enhanced: {exc}"
                entry["error"] = (entry["error"] + "; " + err) if entry["error"] else err
                errors.append({"id": i, "pipeline": "enhanced", "error": str(exc)})
                _log(f"  -> enhanced 失败: {exc}")

        ok_basic = not run_basic or entry["basic_answer"]
        ok_enh = not run_enhanced or entry["enhanced_answer"]
        if ok_basic and ok_enh:
            entry["status"] = "ok"
        elif entry["basic_answer"] or entry["enhanced_answer"]:
            entry["status"] = "partial"
        else:
            entry["status"] = "failed"

        # 替换同 id 的旧结果，或追加
        replaced = False
        for idx, old in enumerate(results):
            if old.get("id") == i:
                results[idx] = entry
                replaced = True
                break
        if not replaced:
            results.append(entry)
        results.sort(key=lambda r: r["id"])

        if output_path:
            payload_base["results"] = results
            payload_base["errors"] = errors
            done = sum(1 for r in results if r.get("status") == "ok")
            payload_base["overall_status"] = (
                "ok" if done == len(TEST_QUESTIONS) else "partial"
            )
            output_path.write_text(
                json.dumps(payload_base, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            _log(f"  -> 已增量保存 ({done}/{len(TEST_QUESTIONS)} 题完成)")

    overall = "ok" if all(
        any(r.get("id") == qid and r.get("status") == "ok" for r in results)
        for qid in range(1, len(TEST_QUESTIONS) + 1)
    ) else (
        "partial" if any(r.get("status") in ("ok", "partial") for r in results) else "failed"
    )

    total_elapsed = sum(
        sum(r.get("elapsed_seconds", {}).values()) for r in results
    )
    return {
        **payload_base,
        "overall_status": overall,
        "total_elapsed_seconds": round(total_elapsed, 1),
        "results": results,
        "errors": errors,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 0 基线评估")
    p.add_argument("--quick", action="store_true", help="仅跑第 1 题")
    p.add_argument(
        "--fast",
        action="store_true",
        help="加速模式：仅 enhanced + Multi-Query n=2 + Hybrid k=15",
    )
    p.add_argument("--enhanced-only", action="store_true", help="跳过 basic pipeline")
    p.add_argument("--basic-only", action="store_true", help="跳过 enhanced pipeline")
    p.add_argument("--skip-preflight", action="store_true", help="跳过全部 preflight")
    p.add_argument(
        "--skip-preflight-chat",
        action="store_true",
        help="仅校验 Embedding，跳过 Chat preflight（省 ~30-40s）",
    )
    p.add_argument(
        "--from-id",
        type=int,
        default=1,
        metavar="N",
        help="从第 N 题开始跑（1-based，默认 1）",
    )
    p.add_argument(
        "--merge",
        action="store_true",
        help="与已有 baseline_results.json 合并（按 id 覆盖）",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    output_path = Path(__file__).parent / "baseline_results.json"

    run_basic = not args.enhanced_only and not args.fast
    run_enhanced = not args.basic_only
    if args.fast:
        run_basic = False
        run_enhanced = True

    questions = TEST_QUESTIONS[:1] if args.quick else TEST_QUESTIONS
    if args.from_id > 1:
        questions = TEST_QUESTIONS[args.from_id - 1 :]

    existing_results = None
    if args.merge and output_path.exists():
        try:
            existing = json.loads(output_path.read_text(encoding="utf-8"))
            existing_results = existing.get("results") or []
            _log(f"已加载 {len(existing_results)} 条历史结果用于合并")
        except (json.JSONDecodeError, OSError) as exc:
            _log(f"合并加载失败，将从头写入: {exc}")

    try:
        if not args.skip_preflight:
            preflight_check(skip_chat=args.skip_preflight_chat or args.fast)
        payload = run_baseline(
            questions,
            start_id=args.from_id if not args.quick else 1,
            run_basic=run_basic,
            run_enhanced=run_enhanced,
            fast=args.fast,
            output_path=output_path,
            existing_results=existing_results,
        )
    except Exception:
        payload = {
            "phase": "Phase 0 baseline",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "overall_status": "failed",
            "errors": [{"fatal": traceback.format_exc()}],
            "results": [],
            "notes": "评估脚本异常退出",
        }

    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    _log(
        f"Baseline saved -> {output_path} "
        f"(status={payload.get('overall_status')}, total={payload.get('total_elapsed_seconds', '?')}s)"
    )
