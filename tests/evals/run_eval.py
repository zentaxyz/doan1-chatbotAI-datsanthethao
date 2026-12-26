"""Step 1 Runner — Executes SportAI Chatbot on 60 Eval Cases, Captures Telemetry & RAG Traces.

Zero modifications to application source code: uses non-invasive context-scoped hooks during the
eval process to capture exact retrieval stages (``retrieved`` -> ``packed`` -> ``rendered``) and
full ``RequestTracer`` telemetry (isolated inside ``logs/evals/<run_id>/telemetry/``).

Outputs in ``logs/evals/<run_id>/``:
- ``run_record.json``         (branch, commit, model, thresholds, flags, timestamps)
- ``captures.jsonl``          (immutable raw responses, tables, tools, cache, RAG chunks, telemetry)
- ``traces.jsonl``            (6-stage evidence traces for retrieval-diagnostics/audit_retrieval.py)
- ``deterministic_results.json``
- ``audit_results.json``
- ``judge_queue.json``        (Step 2 blinded input for Agent-as-a-Judge)
- ``eval_report.md`` & ``eval_report.json`` (preliminary Step 1 report; updated after Step 2)
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from tests.evals.diagnose import (
    build_judge_queue,
    build_trace_row,
    run_retrieval_audits,
    save_json,
)
from tests.evals.graders import (
    grade_case_deterministic,
    load_dataset,
)
from tests.evals.report import generate_reports_for_run_dir

_VN_TZ = timezone(timedelta(hours=7))
DEFAULT_DATASET = Path(__file__).resolve().parent / "eval_dataset_60.json"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "logs" / "evals"


def _git_info() -> tuple[str, str]:
    def _run(args: list[str]) -> str:
        try:
            out = subprocess.check_output(
                args, cwd=str(PROJECT_ROOT), stderr=subprocess.DEVNULL, text=True
            )
            return out.strip()
        except Exception:
            return "unknown"

    return (
        _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        _run(["git", "rev-parse", "--short", "HEAD"]),
    )


class _TurnRagObserver:
    """Thread-safe per-turn observer for pre-rerank ``retrieved`` and post-rerank ``packed`` chunks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self.invoked: bool = False
            self.queries: list[str] = []
            self.retrieved_sources: list[str] = []
            self.packed_sources: list[str] = []
            self.packed_chunks: list[dict[str, Any]] = []

    def record_raw_candidates(self, query: str, raw_hits: list[Any]) -> None:
        with self._lock:
            self.invoked = True
            if query and query not in self.queries:
                self.queries.append(query)
            for hit in raw_hits or []:
                # raw_hits tuple: (cid, doc, meta, dist)
                if isinstance(hit, tuple) and len(hit) >= 3 and isinstance(hit[2], dict):
                    src = str(hit[2].get("source") or "").strip()
                    if src and src not in self.retrieved_sources:
                        self.retrieved_sources.append(src)

    def record_packed_results(self, query: str, results: list[dict[str, Any]]) -> None:
        with self._lock:
            self.invoked = True
            if query and query not in self.queries:
                self.queries.append(query)
            for r in results or []:
                src = str(r.get("source") or "").strip()
                if src and src not in self.packed_sources:
                    self.packed_sources.append(src)
                self.packed_chunks.append(
                    {
                        "source": src,
                        "source_path": str(r.get("source_path") or ""),
                        "page": r.get("page"),
                        "score": round(float(r.get("score", 0.0)), 4),
                        "image_url": r.get("image_url"),
                        "content": str(r.get("content") or "")[:1200],
                    }
                )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "invoked": self.invoked,
                "queries": list(self.queries),
                "retrieved": list(self.retrieved_sources) if self.invoked else None,
                "packed": list(self.packed_sources) if self.invoked else None,
                # When search_knowledge returns chunks, format_context renders all packed chunks
                "rendered": list(self.packed_sources) if self.invoked else None,
                "packed_chunks": list(self.packed_chunks),
            }


def _inspect_knowledge_inventory() -> tuple[list[str], list[str], list[str], list[str]]:
    """Collect real source filenames and ChromaDB indexed views (public vs all)."""
    from functions.knowledge import (
        KNOWLEDGE_DIR,
        _default_collection,
        is_private_source_path,
        scan_knowledge_dir,
    )

    scanned = scan_knowledge_dir(KNOWLEDGE_DIR)
    all_sources = sorted({sf.path.name for sf in scanned.values()})
    public_sources = sorted(
        {sf.path.name for rel, sf in scanned.items() if not is_private_source_path(rel)}
    )

    col = _default_collection()
    all_meta = (col.get(include=["metadatas"]).get("metadatas")) or []
    indexed_all = sorted(
        {str(m.get("source") or "").strip() for m in all_meta if isinstance(m, dict) and m.get("source")}
    )
    indexed_public = sorted(
        {
            str(m.get("source") or "").strip()
            for m in all_meta
            if isinstance(m, dict)
            and m.get("source")
            and not bool(m.get("is_private"))
            and str(m.get("audience") or "").lower() != "admin"
            and not is_private_source_path(str(m.get("source_path") or ""))
        }
    )
    return all_sources, public_sources, indexed_public, indexed_all


def _select_cases(
    dataset: dict[str, Any],
    *,
    profile: str,
    ids_filter: str | None,
) -> list[dict[str, Any]]:
    cases = list(dataset["cases"])
    if ids_filter:
        wanted = {x.strip().upper() for x in ids_filter.split(",") if x.strip()}
        selected = [c for c in cases if c["id"].upper() in wanted]
        if not selected:
            raise ValueError(f"No cases matched --ids {ids_filter!r}")
        return selected
    if profile == "smoke":
        return [c for c in cases if c.get("release_blocker")]
    return cases


def _normalize_runtime_auth(raw_auth: dict[str, Any] | None) -> tuple[dict[str, Any] | None, str | None, str | None]:
    """Match backend/main.py auth resolution (guest -> None; customer/chu_san -> verified session)."""
    if not raw_auth:
        return None, None, None
    role = str(raw_auth.get("role") or "guest").strip().lower()
    if role == "guest":
        return None, None, None
    if role == "customer":
        cid = str(raw_auth.get("customer_id") or "").strip().upper()
        return {"role": "customer", "customer_id": cid}, "customer", cid
    if role == "chu_san":
        oid = str(raw_auth.get("ma_chu_san") or raw_auth.get("owner_id") or "").strip().upper()
        return {"role": "chu_san", "ma_chu_san": oid}, "chu_san", oid
    return dict(raw_auth), None, None


def run_evaluation(
    *,
    dataset_path: Path = DEFAULT_DATASET,
    output_root: Path = DEFAULT_OUTPUT_ROOT,
    profile: str = "full",
    ids_filter: str | None = None,
    flush_cache: bool = True,
    web_table_mode: bool = True,
) -> Path:
    """Execute Step 1 end-to-end and return the created ``run_dir``."""
    import ai_model
    import functions.knowledge.utils as rag_utils
    import tools.tool_executor as tool_exec
    from dataclasses import replace as dc_replace
    from cache import HybridResponseCache, load_cache_config
    from functions.knowledge import (
        DEFAULT_MIN_SCORE,
        DEFAULT_RERANK_MIN_SCORE,
        get_embedder,
        get_reranker,
        get_retriever,
        sync_knowledge,
    )
    from utils.telemetry import RequestTracer, TelemetryAggregator, bind_tracer

    dataset = load_dataset(dataset_path)
    cases = _select_cases(dataset, profile=profile, ids_filter=ids_filter)

    now = datetime.now(_VN_TZ)
    run_id = f"eval_{profile}_{now.strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"[EVAL] Starting run_id={run_id} | profile={profile} | cases={len(cases)}", flush=True)

    # 1. Warm up knowledge + verify Redis cache cleanly
    sync_rep = sync_knowledge()
    print(f"[EVAL] Knowledge sync: {sync_rep.summary()}", flush=True)
    get_embedder()
    get_reranker()
    get_retriever()

    # Isolated Redis eval namespace & RediSearch index (keeps production DB0 & 30 curated FAQs untouched;
    # note: Redis 8 RediSearch FT.CREATE requires db=0, so namespace/index isolation gives 100% separation + full L2).
    base_cfg = load_cache_config()
    eval_cache_cfg = dc_replace(
        base_cfg,
        exact_prefix="rag:eval:exact:",
        semantic_prefix="rag:eval:semantic:",
        semantic_index_name="idx:rag_eval_semantic",
        version_tag="eval_sandbox",
    )
    cache = HybridResponseCache(eval_cache_cfg)
    if not cache.enabled or cache.circuit_open:
        raise RuntimeError(
            "Redis HybridResponseCache is unavailable or circuit_open; start Redis before running evals."
        )

    flushed_keys = 0
    if flush_cache:
        flushed_keys = cache.invalidate_rag_cache()
        print(
            f"[EVAL] Cleared isolated Redis eval cache ({flushed_keys} keys in rag:eval:*; production cache untouched).",
            flush=True,
        )

    all_kb_sources, public_kb_sources, indexed_public, indexed_all = _inspect_knowledge_inventory()
    git_branch, git_commit = _git_info()

    run_record: dict[str, Any] = {
        "run_id": run_id,
        "started_at": now.isoformat(),
        "profile": profile,
        "dataset_path": str(dataset_path),
        "target_case_ids": [c["id"] for c in cases],
        "total_target_cases": len(cases),
        "git_branch": git_branch,
        "git_commit": git_commit,
        "ollama_model": ai_model.MODEL,
        "ollama_num_ctx": ai_model.OLLAMA_NUM_CTX,
        "web_table_mode": web_table_mode,
        "redis_flushed": flush_cache,
        "redis_namespace": "rag:eval:* (idx:rag_eval_semantic)",
        "redis_keys_invalidated": flushed_keys,
        "redis_semantic_threshold": getattr(cache.config, "semantic_threshold", None),
        "rag_min_score": DEFAULT_MIN_SCORE,
        "rag_rerank_min_score": DEFAULT_RERANK_MIN_SCORE,
        "kb_sources_total": len(all_kb_sources),
        "kb_sources_public": len(public_kb_sources),
    }
    save_json(run_dir / "run_record.json", run_record)

    # Dedicated telemetry aggregator isolated to this run (never pollutes production logs/)
    eval_aggregator = TelemetryAggregator(logs_dir=run_dir / "telemetry", flush_interval_s=0.0)

    # Non-invasive runtime hooks for RAG stage observation (guaranteed restore in finally)
    observer = _TurnRagObserver()
    orig_fetch = rag_utils._fetch_candidates
    orig_exec_search = tool_exec.search_knowledge

    def _hooked_fetch(*args: Any, **kwargs: Any) -> Any:
        raw_hits = orig_fetch(*args, **kwargs)
        q = args[1] if len(args) > 1 else kwargs.get("query", "")
        observer.record_raw_candidates(str(q), raw_hits)
        return raw_hits

    def _hooked_search_knowledge(*args: Any, **kwargs: Any) -> Any:
        results = orig_exec_search(*args, **kwargs)
        q = args[0] if args else kwargs.get("query", "")
        observer.record_packed_results(str(q), results)
        return results

    captures_path = run_dir / "captures.jsonl"
    captures: dict[str, dict[str, Any]] = {}
    session_histories: dict[str, list[dict[str, str]]] = {}

    rag_utils._fetch_candidates = _hooked_fetch  # type: ignore[assignment]
    tool_exec.search_knowledge = _hooked_search_knowledge  # type: ignore[assignment]
    try:
        for idx, case in enumerate(cases, 1):
            cid = case["id"]
            sid = case["session_id"]
            history = session_histories.setdefault(sid, [])
            history_len_before = len(history)
            history_snapshot = [
                {"role": m["role"], "content": m["content"][:400]} for m in history
            ]

            tool_auth, verified_role, verified_uid = _normalize_runtime_auth(case.get("auth_context"))
            tracer = RequestTracer(
                auth_context=tool_auth,
                user_query=case["query"],
                aggregator=eval_aggregator,
                print_terminal=False,
            )
            observer.reset()

            t0 = time.perf_counter()
            error_str: str | None = None
            answer = ""
            meta: dict[str, Any] = {}
            try:
                with (
                    bind_tracer(tracer),
                    tool_exec.bind_verified_user_session(verified_role, verified_uid),
                    ai_model.bind_web_table_mode(web_table_mode),
                ):
                    answer, meta = ai_model.chatbot_with_meta(
                        case["query"],
                        history=history,
                        auth_context=tool_auth,
                        cache=cache,
                    )
            except Exception as exc:
                error_str = f"{type(exc).__name__}: {exc}"
                tracer.set_outcome(status="error")
            finally:
                tel_record = tracer.flush() or tracer.build_payload()

            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            cache_blk = (tel_record or {}).get("cache") or {}
            capture_row: dict[str, Any] = {
                "id": cid,
                "group": case["group"],
                "session_id": sid,
                "turn_order": case["turn_order"],
                "role": case["role"],
                "query": case["query"],
                "answer": answer,
                "sql_tables": meta.get("sql_tables") or [],
                "route": tel_record.get("route"),
                "tools_called": meta.get("tools_called") or [],
                "hit_type": meta.get("hit_type"),
                "cache_status": cache_blk.get("status", "BYPASS"),
                "cache_written": bool(meta.get("cache_written", False)),
                "similarity": meta.get("similarity"),
                "latency_ms": elapsed_ms,
                "error": error_str,
                "history_len_received": history_len_before,
                "history_snapshot": history_snapshot if history_len_before else [],
                "rag_trace": observer.snapshot(),
                "telemetry": tel_record,
            }
            captures[cid] = capture_row

            # Flush line-by-line so nothing is ever lost on crash/interrupt
            with captures_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(capture_row, ensure_ascii=False) + "\n")

            # For isolated sessions, drop history after turn to save RAM
            if sid.startswith("iso_"):
                session_histories.pop(sid, None)

            print(
                f"[{idx:02d}/{len(cases)}] {cid} ({case['group']}) | "
                f"route={capture_row['route']} | cache={capture_row['cache_status']} | "
                f"tools={capture_row['tools_called']} | {elapsed_ms:.0f}ms"
                + (f" | ERR={error_str}" if error_str else ""),
                flush=True,
            )
    finally:
        rag_utils._fetch_candidates = orig_fetch  # type: ignore[assignment]
        tool_exec.search_knowledge = orig_exec_search  # type: ignore[assignment]
        eval_aggregator.flush_reports()

    run_record["finished_at"] = datetime.now(_VN_TZ).isoformat()
    save_json(run_dir / "run_record.json", run_record)

    # 2. Build traces.jsonl & run official audit_retrieval.py
    traces_path = run_dir / "traces.jsonl"
    trace_rows: list[dict[str, Any]] = []
    # First pass deterministic grade without audit to populate answer_grade field, then re-grade with audit
    prelim_det = {
        c["id"]: grade_case_deterministic(c, captures.get(c["id"])) for c in cases
    }
    for case in cases:
        cid = case["id"]
        cap = captures.get(cid)
        if cap is None:
            continue
        ans_grade = "correct" if prelim_det[cid]["passed"] else "incorrect"
        trow = build_trace_row(
            case,
            cap,
            all_kb_sources=all_kb_sources,
            public_kb_sources=public_kb_sources,
            indexed_public_sources=indexed_public,
            indexed_all_sources=indexed_all,
            answer_grade=ans_grade,
        )
        if trow is not None:
            trace_rows.append(trow)

    with traces_path.open("w", encoding="utf-8") as fh:
        for trow in trace_rows:
            fh.write(json.dumps(trow, ensure_ascii=False) + "\n")

    audits = run_retrieval_audits(trace_rows)
    save_json(run_dir / "audit_results.json", audits)

    det_results = [
        grade_case_deterministic(c, captures.get(c["id"]), trace_audit=audits.get(c["id"]))
        for c in cases
    ]
    save_json(run_dir / "deterministic_results.json", det_results)

    # Build Step-2 blinded judge_queue.json
    scoped_dataset = {
        "metadata": dataset["metadata"],
        "cases": cases,
    }
    judge_queue = build_judge_queue(scoped_dataset, captures, det_results, audits)
    save_json(run_dir / "judge_queue.json", judge_queue)

    # Generate preliminary Step-1 report (Step 3 will overwrite once judge_verdicts.json is added)
    report = generate_reports_for_run_dir(run_dir, dataset_path=dataset_path)
    rg = report["release_gates"]
    sm = report["summary"]
    print(
        f"\n[STEP 1 DONE] run_dir={run_dir}\n"
        f"  Preliminary Verdict : {rg['verdict']} (Weighted={sm['overall_weighted_score_pct']}%, "
        f"DetPass={sm['det_passed']}/{sm['total_cases']})\n"
        f"  Failed Blockers     : {rg['failed_release_blockers']}\n"
        f"  Step 2 Judge Queue  : {judge_queue['total_queued_items']} items + "
        f"{len(judge_queue['multiturn_chains'])} multi-turn chains -> {run_dir / 'judge_queue.json'}\n"
        f"  Preliminary Report  : {run_dir / 'eval_report.md'}",
        flush=True,
    )
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="SportAI 60-case Evaluation Runner (Step 1).")
    parser.add_argument(
        "--profile",
        choices=("full", "smoke"),
        default="full",
        help="full (all 60 cases) or smoke (15 release blockers only).",
    )
    parser.add_argument(
        "--ids",
        type=str,
        default=None,
        help="Comma-separated case IDs to run (e.g. E01,E02,E38).",
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET,
        help="Path to eval_dataset_60.json.",
    )
    parser.add_argument(
        "--no-flush",
        action="store_true",
        help="Skip clearing Redis RAG cache before the run.",
    )
    parser.add_argument(
        "--no-web-table-mode",
        action="store_true",
        help="Disable web_table_mode (use CLI markdown table mode instead).",
    )
    parser.add_argument(
        "--regrade",
        type=Path,
        default=None,
        help="Offline re-grade an existing run_dir without invoking Ollama.",
    )
    args = parser.parse_args()

    if args.regrade is not None:
        report = generate_reports_for_run_dir(args.regrade, dataset_path=args.dataset)
        rg = report["release_gates"]
        print(
            f"[REGRADE] Verdict={rg['verdict']} | Weighted={report['summary']['overall_weighted_score_pct']}% | "
            f"Pass={report['summary']['final_passed']}/{report['summary']['total_cases']}"
        )
        return 0 if rg["all_gates_passed"] else 1

    run_dir = run_evaluation(
        dataset_path=args.dataset,
        profile=args.profile,
        ids_filter=args.ids,
        flush_cache=not args.no_flush,
        web_table_mode=not args.no_web_table_mode,
    )
    return 0 if run_dir.is_dir() else 1


if __name__ == "__main__":
    sys.exit(main())
