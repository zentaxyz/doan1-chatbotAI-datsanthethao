"""Run 4 brand-new distinct 62-question sets (Sets 7–10 = 248 questions) WITHOUT flushing Redis.

- Keeps Redis cache warm across sets (``flush_cache=False``) as requested.
- Unloads/restarts the Ollama model after EVERY set to prevent RAM buildup.
- Outputs consolidated Markdown & JSON report under ``logs/evals/batch_4new_<ts>/``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ai_model
from tests.evals.generate_4new_sets import SETS_DIR, main as generate_4new
from tests.evals.run_batch_6sets import render_batch_markdown, restart_ollama_model
from tests.evals.run_eval import DEFAULT_OUTPUT_ROOT, run_evaluation

_VN_TZ = timezone(timedelta(hours=7))


def main() -> int:
    generate_4new()

    datasets: list[tuple[int, Path]] = [
        (7, SETS_DIR / "eval_dataset_set7.json"),
        (8, SETS_DIR / "eval_dataset_set8.json"),
        (9, SETS_DIR / "eval_dataset_set9.json"),
        (10, SETS_DIR / "eval_dataset_set10.json"),
    ]

    started_at = datetime.now(_VN_TZ)
    batch_id = f"batch_4new_{started_at.strftime('%Y%m%d_%H%M%S')}"
    batch_dir = DEFAULT_OUTPUT_ROOT / batch_id
    batch_dir.mkdir(parents=True, exist_ok=True)

    set_summaries: list[dict[str, Any]] = []
    combined_taxonomy: dict[str, list[str]] = {}

    for set_num, ds_path in datasets:
        print(
            f"\n{'=' * 72}\n[BATCH-4NEW] STARTING SET {set_num} ({ds_path.name}) | flush_cache=False\n{'=' * 72}",
            flush=True,
        )
        run_dir = run_evaluation(
            dataset_path=ds_path,
            output_root=batch_dir,
            profile="full",
            flush_cache=False,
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
    md = render_batch_markdown(batch_summary).replace(
        "6 Bộ Eval (6 × 62 =", "4 Bộ Eval Mới (4 × 62 ="
    ).replace("6 Bộ", "4 Bộ Mới")
    (batch_dir / "batch_summary.md").write_text(md, encoding="utf-8")

    print(f"\n[BATCH-4NEW COMPLETE] Summary saved to: {batch_dir / 'batch_summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
