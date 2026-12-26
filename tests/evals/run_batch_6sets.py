"""Run all 6 distinct 62-question evaluation sets (372 total questions) with Ollama model restart between sets.

Workflow per set:
1. Run ``run_evaluation(...)`` with clean Redis RAG cache flush (``flush_cache=True``) & ``web_table_mode=True``.
2. Immediately unload/restart the Ollama model (``keep_alive=0`` + ``ollama stop`` + ``gc.collect()``)
   so RAM/VRAM is cleanly reclaimed before starting the next set.
3. After all 6 sets complete, generate a consolidated Markdown & JSON report comparing every set side-by-side.
"""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ai_model
from tests.evals.generate_sets import SETS_DIR, main as generate_all_sets
from tests.evals.run_eval import DEFAULT_DATASET, DEFAULT_OUTPUT_ROOT, run_evaluation

_VN_TZ = timezone(timedelta(hours=7))


def restart_ollama_model(model_name: str) -> None:
    """Unload Ollama model from RAM/VRAM cleanly between sets to prevent memory buildup."""
    print(f"[RAM-GUARD] Unloading Ollama model '{model_name}' (keep_alive=0)...", flush=True)
    try:
        import ollama

        ollama.generate(model=model_name, prompt="", keep_alive=0)
    except Exception as exc:
        print(f"[RAM-GUARD] ollama.generate(keep_alive=0) note: {exc}", flush=True)
    try:
        subprocess.run(
            ["ollama", "stop", model_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
    except Exception:
        pass
    gc.collect()
    time.sleep(3.0)
    print(f"[RAM-GUARD] Model '{model_name}' unloaded & GC completed.", flush=True)


def render_batch_markdown(batch_summary: dict[str, Any]) -> str:
    rows = batch_summary["sets"]
    tot_cases = sum(r["total_cases"] for r in rows)
    tot_pass = sum(r["final_passed"] for r in rows)
    avg_weighted = round(sum(r["weighted_score_pct"] for r in rows) / len(rows), 2) if rows else 0.0
    tot_scope_v = sum(r["scope_violations"] for r in rows)
    tot_trunc = sum(r["truncated_count"] for r in rows)
    pass_sets = sum(1 for r in rows if r["verdict"] == "PASS")

    lines = [
        f"# Báo Cáo Tổng Hợp 6 Bộ Eval (6 × 62 = {tot_cases} Câu)",
        "",
        f"- **Batch ID:** `{batch_summary['batch_id']}` | **Model:** `{batch_summary['ollama_model']}`",
        f"- **Thời gian:** `{batch_summary['started_at']}` → `{batch_summary['finished_at']}`",
        f"- **Số bộ PASS 6/6 Release Gates:** **`{pass_sets}/{len(rows)}`**",
        f"- **Tổng Pass:** **`{tot_pass}/{tot_cases}`** (`{round(tot_pass / tot_cases * 100, 2) if tot_cases else 0}%`) | **Điểm trọng số TB:** **`{avg_weighted}%`**",
        f"- **Tổng vi phạm RBAC (`scope=violation`):** `{tot_scope_v}` | **Tổng lỗi cắt chữ (`truncated`):** `{tot_trunc}`",
        "",
        "## Bảng So Sánh 6 Bộ",
        "",
        "| Bộ | Dataset | Verdict | Det Pass | Điểm Trọng Số | Blockers Fail | RBAC Scope V | Cắt chữ | Avg ms | P95 ms | L1 / L2 Hit | Các Câu Fail |",
        "| :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in rows:
        blk = ", ".join(r["failed_blockers"]) if r["failed_blockers"] else "0"
        fails = ", ".join(r["failed_ids"]) if r["failed_ids"] else "Không có"
        lines.append(
            f"| **Set {r['set_num']}** | `{r['dataset_name']}` | **`{r['verdict']}`** | "
            f"{r['final_passed']}/{r['total_cases']} ({r['pass_rate_pct']}%) | **{r['weighted_score_pct']}%** | "
            f"`{blk}` | {r['scope_violations']} | {r['truncated_count']} | "
            f"{r['avg_latency_ms']:.0f} | {r['p95_latency_ms']:.0f} | "
            f"{r['l1_hits']} / {r['l2_hits']} | `{fails}` |"
        )

    lines.extend(["", "## Thống Kê Error Taxonomy Toàn Bộ 6 Bộ", ""])
    tax = batch_summary["combined_taxonomy"]
    if tax:
        lines.append("| Nhãn Lỗi | Tổng số lần xuất hiện | Chi tiết theo Bộ |")
        lines.append("| :--- | :---: | :--- |")
        for lbl, items in sorted(tax.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            lines.append(f"| `{lbl}` | {len(items)} | `{', '.join(items[:20])}` |")
    else:
        lines.append("_Không ghi nhận lỗi nào trên cả 6 bộ!_")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    # Ensure Sets 2..6 are freshly generated from live DB specs
    generate_all_sets()

    datasets: list[tuple[int, Path]] = [
        (1, DEFAULT_DATASET),
        (2, SETS_DIR / "eval_dataset_set2.json"),
        (3, SETS_DIR / "eval_dataset_set3.json"),
        (4, SETS_DIR / "eval_dataset_set4.json"),
        (5, SETS_DIR / "eval_dataset_set5.json"),
        (6, SETS_DIR / "eval_dataset_set6.json"),
    ]

    started_at = datetime.now(_VN_TZ)
    batch_id = f"batch_6sets_{started_at.strftime('%Y%m%d_%H%M%S')}"
    batch_dir = DEFAULT_OUTPUT_ROOT / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    set_summaries: list[dict[str, Any]] = []
    combined_taxonomy: dict[str, list[str]] = {}

    for set_num, ds_path in datasets:
        print(f"\n{'=' * 72}\n[BATCH] STARTING SET {set_num}/6: {ds_path.name}\n{'=' * 72}", flush=True)
        run_dir = run_evaluation(
            dataset_path=ds_path,
            output_root=batch_dir,
            profile="full",
            flush_cache=True,
            web_table_mode=True,
        )
        rep = json.loads((run_dir / "eval_report.json").read_text(encoding="utf-8"))
        sm = rep["summary"]
        rg = rep["release_gates"]
        ra = rep["retrieval_audit_summary"]
        failed_ids = [c["id"] for c in rep["failed_cases"]]
        truncated_count = sum(
            1 for c in rep["cases"] if (c.get("checks") or {}).get("truncated")
        )
        for lbl, cids in (rep.get("error_taxonomy") or {}).items():
            for cid in cids:
                combined_taxonomy.setdefault(lbl, []).append(f"S{set_num}:{cid}")

        set_summaries.append(
            {
                "set_num": set_num,
                "dataset_name": ds_path.name,
                "run_dir": str(run_dir),
                "verdict": rg["verdict"],
                "total_cases": sm["total_cases"],
                "final_passed": sm["final_passed"],
                "pass_rate_pct": sm["final_pass_rate_pct"],
                "weighted_score_pct": sm["overall_weighted_score_pct"],
                "failed_blockers": rg["failed_release_blockers"],
                "failed_ids": failed_ids,
                "scope_violations": len(ra["scope_violations"]),
                "truncated_count": truncated_count,
                "avg_latency_ms": sm["avg_latency_ms"] or 0.0,
                "p95_latency_ms": sm["p95_latency_ms"] or 0.0,
                "l1_hits": sm["l1_hits"],
                "l2_hits": sm["l2_hits"],
            }
        )

        # Restart/unload Ollama model after every set to prevent RAM buildup
        restart_ollama_model(ai_model.MODEL)

    finished_at = datetime.now(_VN_TZ)
    batch_summary: dict[str, Any] = {
        "batch_id": batch_id,
        "ollama_model": ai_model.MODEL,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "sets": set_summaries,
        "combined_taxonomy": combined_taxonomy,
    }
    (batch_dir / "batch_summary.json").write_text(
        json.dumps(batch_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = render_batch_markdown(batch_summary)
    (batch_dir / "batch_summary.md").write_text(md, encoding="utf-8")

    print(f"\n[BATCH COMPLETE] Summary saved to: {batch_dir / 'batch_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
