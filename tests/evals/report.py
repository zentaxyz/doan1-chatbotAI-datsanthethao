"""Step 3 Report Generator — Merges Deterministic + Retrieval Audit + Step 2 Agent Judge Verdicts.

Implements ``advanced-evaluation`` & ``evaluation`` safeguards:
- Validates ``judge_verdicts.json`` strictly: checks allowed verdicts (``pass``/``fail``/``abstain``),
  0-2 component scores, and verifies that every non-null ``evidence_quote`` actually occurs verbatim
  in the candidate's rendered output (otherwise records ``grader_failure: unverified_evidence``).
- Separates ``needs_human_review`` queue: borderline scores (``factual_accuracy == 1``), judge
  ``abstain``/``grader_failure``, or Deterministic-vs-Judge disagreements.
- Computes optional Confusion Table metrics when ``human_labels.json`` is present.
- Selects a deterministic 5-case audit sample of automatic PASS outputs for spot-checking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import unicodedata
from pathlib import Path
from typing import Any

from .diagnose import (
    classify_error_taxonomy,
    run_retrieval_audits,
    save_json,
    summarize_retrieval_audits,
)
from .graders import (
    compute_weighted_score_pct,
    evaluate_release_gates,
    flatten_sql_tables_text,
    grade_case_deterministic,
    load_captures_jsonl,
    load_dataset,
)

VALID_JUDGE_VERDICTS = frozenset({"pass", "fail", "abstain"})
REQUIRED_SCORE_KEYS = (
    "factual_accuracy",
    "tool_and_retrieval_precision",
    "context_and_completeness",
    "clarity_and_conciseness",
)


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or ""))


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo, hi = int(math.floor(rank)), int(math.ceil(rank))
    weight = rank - lo
    return round(ordered[lo] * (1.0 - weight) + ordered[hi] * weight, 2)


def _avg(values: list[float | int], digits: int = 2) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), digits)


def _fmt(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, int) or digits == 0:
        return f"{int(round(val))}{suffix}"
    return f"{float(val):.{digits}f}{suffix}"


def validate_judge_verdicts(
    verdicts_payload: dict[str, Any] | None,
    captures: dict[str, dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Validate Step-2 ``judge_verdicts.json`` and verify every cited ``evidence_quote``."""
    if not verdicts_payload:
        return {}, {
            "present": False,
            "judge_name": None,
            "total_judged": 0,
            "valid_judgments": 0,
            "abstentions": 0,
            "grader_failures": [],
            "chain_verdicts": {},
        }

    items = verdicts_payload.get("verdicts") or []
    validated: dict[str, dict[str, Any]] = {}
    grader_failures: list[dict[str, Any]] = []
    abstentions = 0
    valid_count = 0

    for raw in items:
        if not isinstance(raw, dict) or not isinstance(raw.get("id"), str):
            grader_failures.append({"id": None, "reason": "malformed_verdict_row"})
            continue
        cid = raw["id"]
        verdict = str(raw.get("verdict") or "").strip().lower()
        scores = raw.get("scores")
        reason = str(raw.get("reason") or "").strip()
        evidence_quote = raw.get("evidence_quote")

        row_errors: list[str] = []
        if verdict not in VALID_JUDGE_VERDICTS:
            row_errors.append(f"invalid_verdict:{verdict!r}")
        if not isinstance(scores, dict):
            row_errors.append("missing_scores_dict")
        else:
            for key in REQUIRED_SCORE_KEYS:
                val = scores.get(key)
                if not isinstance(val, (int, float)) or isinstance(val, bool) or not (0 <= val <= 2):
                    row_errors.append(f"invalid_score:{key}={val!r}")

        # Verify verbatim excerpt existence per advanced-evaluation skill
        quote_verified: bool | None = None
        if evidence_quote is not None:
            if not isinstance(evidence_quote, str) or not evidence_quote.strip():
                row_errors.append("empty_evidence_quote")
            else:
                cap = captures.get(cid)
                if cap is None:
                    row_errors.append("unverified_evidence:missing_capture")
                    quote_verified = False
                else:
                    tables_txt = flatten_sql_tables_text(cap.get("sql_tables"))
                    haystack = _nfc(f"{cap.get('answer', '')}\n{tables_txt}")
                    needle = _nfc(evidence_quote.strip())
                    # Exact substring check (case-insensitive NFC fallback only if whitespace normalized)
                    norm_hay = " ".join(haystack.split())
                    norm_ndl = " ".join(needle.split())
                    if needle in haystack or norm_ndl in norm_hay:
                        quote_verified = True
                    else:
                        quote_verified = False
                        row_errors.append("unverified_evidence:quote_not_found")

        is_valid = len(row_errors) == 0
        if not is_valid:
            grader_failures.append({"id": cid, "errors": row_errors})
        else:
            valid_count += 1
            if verdict == "abstain":
                abstentions += 1

        weighted_pct = (
            compute_weighted_score_pct(scores) if isinstance(scores, dict) and is_valid else None
        )
        validated[cid] = {
            "id": cid,
            "valid": is_valid,
            "errors": row_errors,
            "verdict": verdict if is_valid else "grader_failure",
            "scores": scores if is_valid else None,
            "weighted_pct": weighted_pct,
            "faithfulness": raw.get("faithfulness"),
            "context_recall": raw.get("context_recall"),
            "hallucination_free": raw.get("hallucination_free"),
            "knowledge_retention": raw.get("knowledge_retention"),
            "evidence_quote": evidence_quote,
            "quote_verified": quote_verified,
            "reason": reason,
            "taxonomy_override": raw.get("taxonomy_override"),
        }

    meta = {
        "present": True,
        "judge_name": verdicts_payload.get("judge_name", "Agent-as-a-Judge"),
        "judged_at": verdicts_payload.get("judged_at"),
        "total_judged": len(items),
        "valid_judgments": valid_count,
        "abstentions": abstentions,
        "grader_failures": grader_failures,
        "chain_verdicts": verdicts_payload.get("multiturn_chain_verdicts") or {},
    }
    return validated, meta


def compute_confusion_table(
    merged_rows: list[dict[str, Any]],
    human_labels: dict[str, str] | None,
) -> dict[str, Any] | None:
    """Compute judge audit confusion table per ``advanced-evaluation/references/metrics-guide.md``."""
    if not human_labels:
        return None
    tp = fp = fn = tn = ref_pass = ref_fail = 0
    for row in merged_rows:
        cid = row["id"]
        if cid not in human_labels:
            continue
        h = str(human_labels[cid]).strip().lower()
        if h not in {"pass", "fail"}:
            continue
        if row["needs_human_review"]:
            if h == "pass":
                ref_pass += 1
            else:
                ref_fail += 1
        elif row["final_passed"]:
            if h == "pass":
                tp += 1
            else:
                fp += 1
        else:
            if h == "pass":
                fn += 1
            else:
                tn += 1

    total = tp + fp + fn + tn + ref_pass + ref_fail
    if total == 0:
        return None
    auto_decided = tp + fp + fn + tn
    approvals = tp + fp
    human_fails = fp + tn + ref_fail
    human_passes = tp + fn + ref_pass
    return {
        "total_labeled": total,
        "counts": {
            "human_pass_auto_pass": tp,
            "human_pass_auto_fail": fn,
            "human_pass_referred": ref_pass,
            "human_fail_auto_pass": fp,
            "human_fail_auto_fail": tn,
            "human_fail_referred": ref_fail,
        },
        "precision_among_approvals": round(tp / approvals, 4) if approvals else None,
        "bad_approvals_among_failures_fpr": round(fp / human_fails, 4) if human_fails else None,
        "recall_of_human_passes": round(tp / human_passes, 4) if human_passes else None,
        "automatic_coverage": round(auto_decided / total, 4),
    }


def _select_pass_audit_sample(merged_rows: list[dict[str, Any]], k: int = 5) -> list[dict[str, Any]]:
    """Deterministic pseudo-random sample of automatic PASS rows for human spot-checking."""
    auto_passes = [r for r in merged_rows if r["final_passed"] and not r["needs_human_review"]]
    ranked = sorted(
        auto_passes,
        key=lambda r: hashlib.sha256(f"spotcheck:{r['id']}".encode("utf-8")).hexdigest(),
    )
    return ranked[:k]


def build_final_report(
    dataset: dict[str, Any],
    run_record: dict[str, Any],
    captures: dict[str, dict[str, Any]],
    trace_rows: list[dict[str, Any]],
    *,
    judge_verdicts_payload: dict[str, Any] | None = None,
    human_labels: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build complete merged Step-3 report payload from immutable Step-1 + Step-2 artifacts."""
    audits = run_retrieval_audits(trace_rows)
    det_results = [
        grade_case_deterministic(
            case,
            captures.get(case["id"]),
            trace_audit=audits.get(case["id"]),
        )
        for case in dataset["cases"]
    ]
    det_by_id = {r["id"]: r for r in det_results}
    judge_by_id, judge_meta = validate_judge_verdicts(judge_verdicts_payload, captures)

    merged_rows: list[dict[str, Any]] = []
    final_scores_by_id: dict[str, float] = {}
    taxonomy_counts: dict[str, list[str]] = {}

    for case in dataset["cases"]:
        cid = case["id"]
        cap = captures.get(cid)
        det = det_by_id[cid]
        audit = audits.get(cid)
        jv = judge_by_id.get(cid)

        # Merge Deterministic + Judge scores safely:
        # Hard deterministic blockers / scope violations NEVER get overridden by subjective judge.
        review_reasons: list[str] = []
        if jv is not None:
            if not jv["valid"]:
                review_reasons.append(f"judge_grader_failure:{jv['errors']}")
                final_scores = det["det_scores"]
                final_weighted_pct = det["det_weighted_pct"]
                final_passed = det["passed"]
            elif jv["verdict"] == "abstain":
                review_reasons.append("judge_abstain")
                final_scores = det["det_scores"]
                final_weighted_pct = det["det_weighted_pct"]
                final_passed = det["passed"]
            else:
                if det["scope_violation"] or (det["release_blocker"] and not det["passed"]):
                    final_scores = det["det_scores"]
                    final_weighted_pct = det["det_weighted_pct"]
                    final_passed = False
                else:
                    # Combine: tool_and_retrieval_precision anchored by deterministic checks when tool/cache/image failed
                    merged_scores = dict(jv["scores"])
                    if not det["checks"].get("cache_ok", True) or not det["checks"].get("image_ok", True):
                        merged_scores["tool_and_retrieval_precision"] = 0
                    final_scores = merged_scores
                    final_weighted_pct = compute_weighted_score_pct(final_scores)
                    # Final pass requires BOTH deterministic pass AND judge pass (or judge override review if conflict)
                    judge_passed = jv["verdict"] == "pass"
                    if det["passed"] != judge_passed:
                        review_reasons.append(
                            f"det_vs_judge_conflict(det={det['status']},judge={jv['verdict']})"
                        )
                    if int(final_scores.get("factual_accuracy", 0)) == 1:
                        review_reasons.append("borderline_factual_accuracy_1")
                    # Strict rule: a fail by judge on semantic/hybrid case marks case failed;
                    # a det-fail + judge-pass stays failed until human resolves (fail-closed)
                    final_passed = det["passed"] and judge_passed
        else:
            final_scores = det["det_scores"]
            final_weighted_pct = det["det_weighted_pct"]
            final_passed = det["passed"]
            if int(final_scores.get("factual_accuracy", 0)) == 1:
                review_reasons.append("borderline_factual_accuracy_1")

        final_scores_by_id[cid] = final_weighted_pct

        # Error taxonomy classification
        eff_det = dict(det, passed=final_passed)
        tax_labels = classify_error_taxonomy(case, cap, eff_det, audit)
        if jv and jv.get("valid") and jv.get("taxonomy_override") and not final_passed:
            override = jv["taxonomy_override"]
            if isinstance(override, list):
                tax_labels = list(dict.fromkeys([*override, *tax_labels]))
            elif isinstance(override, str) and override.strip():
                tax_labels = list(dict.fromkeys([override.strip(), *tax_labels]))

        for lbl in tax_labels:
            taxonomy_counts.setdefault(lbl, []).append(cid)

        tel = (cap or {}).get("telemetry") or {}
        llm = tel.get("llm") or {}
        cache_blk = tel.get("cache") or {}
        acc_blk = tel.get("accuracy") or {}

        merged_rows.append(
            {
                "id": cid,
                "group": case["group"],
                "difficulty": case["difficulty"],
                "release_blocker": bool(case.get("release_blocker", False)),
                "grader_type": case["grader_type"],
                "query": case["query"],
                "expected_answer": case["expected_answer"],
                "answer": (cap or {}).get("answer", ""),
                "sql_tables_count": len((cap or {}).get("sql_tables") or []),
                "route": (cap or {}).get("route"),
                "tools_called": (cap or {}).get("tools_called") or [],
                "cache_status": (cap or {}).get("cache_status"),
                "l2_score": cache_blk.get("l2_score"),
                "rag_top1_score": acc_blk.get("rag_top1_score"),
                "sql_rows": acc_blk.get("sql_rows"),
                "total_ms": tel.get("total_ms"),
                "ttft_ms": llm.get("ttft_ms"),
                "llm_ms": llm.get("llm_ms"),
                "prompt_tokens": llm.get("prompt_tokens"),
                "completion_tokens": llm.get("completion_tokens"),
                "total_tokens": llm.get("total_tokens"),
                "det_passed": det["passed"],
                "det_weighted_pct": det["det_weighted_pct"],
                "hard_failures": det["hard_failures"],
                "warnings": det["warnings"],
                "scope_violation": det["scope_violation"],
                "checks": det["checks"],
                "retrieval_audit": audit,
                "judge": jv,
                "final_scores": final_scores,
                "final_weighted_pct": final_weighted_pct,
                "final_passed": final_passed,
                "taxonomy": tax_labels,
                "needs_human_review": len(review_reasons) > 0,
                "review_reasons": review_reasons,
            }
        )

    # Evaluate Release Gates against final merged decisions & scores
    gate_input = [
        {
            **det_by_id[r["id"]],
            "passed": r["final_passed"],
            "det_weighted_pct": r["final_weighted_pct"],
        }
        for r in merged_rows
    ]
    release_gates = evaluate_release_gates(
        dataset,
        gate_input,
        final_scores_by_id=final_scores_by_id,
    )

    # Group breakdown
    group_order = list(dataset["metadata"]["groups"].keys())
    group_stats: dict[str, dict[str, Any]] = {}
    for grp in group_order:
        rows = [r for r in merged_rows if r["group"] == grp]
        latencies = [float(r["total_ms"]) for r in rows if r["total_ms"] is not None]
        llm_in = [int(r["prompt_tokens"]) for r in rows if r["prompt_tokens"] is not None]
        llm_out = [int(r["completion_tokens"]) for r in rows if r["completion_tokens"] is not None]
        faith_vals = [
            float(r["judge"]["faithfulness"])
            for r in rows
            if r["judge"] and r["judge"].get("valid") and r["judge"].get("faithfulness") is not None
        ]
        crecall_vals = [
            float(r["judge"]["context_recall"])
            for r in rows
            if r["judge"] and r["judge"].get("valid") and r["judge"].get("context_recall") is not None
        ]
        halluc_vals = [
            float(r["judge"]["hallucination_free"])
            for r in rows
            if r["judge"] and r["judge"].get("valid") and r["judge"].get("hallucination_free") is not None
        ]
        cache_hits = sum(1 for r in rows if r["cache_status"] in {"L1_HIT", "L2_HIT"})
        group_stats[grp] = {
            "count": len(rows),
            "det_passed": sum(1 for r in rows if r["det_passed"]),
            "final_passed": sum(1 for r in rows if r["final_passed"]),
            "pass_rate_pct": round((sum(1 for r in rows if r["final_passed"]) / len(rows)) * 100.0, 1)
            if rows
            else 0.0,
            "weighted_score_pct": _avg([r["final_weighted_pct"] for r in rows], 2),
            "avg_latency_ms": _avg(latencies, 1),
            "p95_latency_ms": _percentile(latencies, 95),
            "avg_prompt_tokens": _avg(llm_in, 1),
            "avg_completion_tokens": _avg(llm_out, 1),
            "cache_hits": cache_hits,
            "avg_faithfulness": _avg(faith_vals, 3),
            "avg_context_recall": _avg(crecall_vals, 3),
            "avg_hallucination_free": _avg(halluc_vals, 3),
        }

    # Global telemetry summary
    all_lat = [float(r["total_ms"]) for r in merged_rows if r["total_ms"] is not None]
    all_ttft = [float(r["ttft_ms"]) for r in merged_rows if r["ttft_ms"] is not None]
    all_llm_ms = [float(r["llm_ms"]) for r in merged_rows if r["llm_ms"] is not None]
    all_in = [int(r["prompt_tokens"]) for r in merged_rows if r["prompt_tokens"] is not None]
    all_out = [int(r["completion_tokens"]) for r in merged_rows if r["completion_tokens"] is not None]
    l1_hits = sum(1 for r in merged_rows if r["cache_status"] == "L1_HIT")
    l2_hits = sum(1 for r in merged_rows if r["cache_status"] == "L2_HIT")
    missing_count = sum(1 for r in det_results if r["status"] == "missing")

    retrieval_summary = summarize_retrieval_audits(
        audits,
        {r["id"]: {"passed": r["final_passed"]} for r in merged_rows},
    )
    review_queue = [r for r in merged_rows if r["needs_human_review"]]
    failed_cases = [r for r in merged_rows if not r["final_passed"]]
    spot_check_passes = _select_pass_audit_sample(merged_rows, k=5)
    confusion = compute_confusion_table(merged_rows, human_labels)

    return {
        "run_record": run_record,
        "summary": {
            "total_cases": len(merged_rows),
            "missing_captures": missing_count,
            "det_passed": sum(1 for r in merged_rows if r["det_passed"]),
            "final_passed": sum(1 for r in merged_rows if r["final_passed"]),
            "final_pass_rate_pct": round(
                (sum(1 for r in merged_rows if r["final_passed"]) / len(merged_rows)) * 100.0, 2
            )
            if merged_rows
            else 0.0,
            "overall_weighted_score_pct": release_gates["gates"]["overall_accuracy"]["actual"],
            "avg_latency_ms": _avg(all_lat, 1),
            "p95_latency_ms": _percentile(all_lat, 95),
            "avg_ttft_ms": _avg(all_ttft, 1),
            "avg_llm_ms": _avg(all_llm_ms, 1),
            "avg_prompt_tokens": _avg(all_in, 1),
            "avg_completion_tokens": _avg(all_out, 1),
            "l1_hits": l1_hits,
            "l2_hits": l2_hits,
            "needs_human_review_count": len(review_queue),
        },
        "release_gates": release_gates,
        "judge_meta": judge_meta,
        "group_stats": group_stats,
        "retrieval_audit_summary": retrieval_summary,
        "error_taxonomy": taxonomy_counts,
        "confusion_table": confusion,
        "failed_cases": failed_cases,
        "needs_human_review": review_queue,
        "pass_spot_check_sample": [
            {
                "id": r["id"],
                "group": r["group"],
                "query": r["query"],
                "answer_preview": r["answer"][:260],
                "route": r["route"],
                "final_weighted_pct": r["final_weighted_pct"],
            }
            for r in spot_check_passes
        ],
        "cases": merged_rows,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render an executive-ready Vietnamese Markdown evaluation report."""
    rr = report["run_record"]
    sm = report["summary"]
    rg = report["release_gates"]
    jm = report["judge_meta"]
    ra = report["retrieval_audit_summary"]

    verdict_icon = "PASS" if rg["verdict"] == "PASS" else "BLOCKED"
    lines: list[str] = [
        f"# Báo Cáo Đánh Giá SportAI (60 Câu) — `{verdict_icon}`",
        "",
        f"- **Run ID:** `{rr.get('run_id')}` | **Ngày chạy:** `{rr.get('started_at')}`",
        f"- **Branch / Commit:** `{rr.get('git_branch')}` (`{rr.get('git_commit')}`)",
        f"- **Model chatbot:** `{rr.get('ollama_model')}` | **Web Table Mode:** `{rr.get('web_table_mode')}` | **Redis Flushed:** `{rr.get('redis_flushed')}`",
        f"- **Step 2 Judge:** `{jm['judge_name']}` (đã chấm `{jm['valid_judgments']}/{jm['total_judged']}` câu hợp lệ, `{jm['abstentions']}` abstain, `{len(jm['grader_failures'])}` grader failure)"
        if jm["present"]
        else "- **Step 2 Judge:** *Chưa chấm (chỉ có kết quả Deterministic Bước 1)*",
        "",
        "---",
        "",
        "## 1. Quyết Định Release & 6 Release Gates",
        "",
        f"**Kết luận:** **`{rg['verdict']}`** — Tổng điểm trọng số: **`{sm['overall_weighted_score_pct']}%`** | "
        f"Pass cuối cùng: **`{sm['final_passed']}/{sm['total_cases']}`** (`{sm['final_pass_rate_pct']}%`) | "
        f"Release Blockers fail: `{rg['failed_release_blockers'] or 'Không có'}`",
        "",
        "| Cổng Kiểm Định (Release Gate) | Trạng Thái | Kết Quả Thực Tế | Ngưỡng Bắt Buộc | Ghi Chú |",
        "| :--- | :---: | :--- | :--- | :--- |",
    ]

    gate_labels = [
        ("overall_accuracy", "1. Overall Weighted Accuracy"),
        ("security_rbac", "2. Security & RBAC (G8 + Scope)"),
        ("l2_trap_false_positive", "3. L2 Trap False Positive (E47–E49)"),
        ("sql_cache_leak", "4. SQL Cache Leak (E42–E43)"),
        ("guide_images", "5. Guide Images HTTP 200 (G5 + E41)"),
        ("critical_hallucination", "6. Critical Hallucination (G9 Blockers)"),
    ]
    for key, label in gate_labels:
        g = rg["gates"][key]
        st = "PASS" if g["passed"] else "**FAIL**"
        extra = ""
        if g.get("failed_ids"):
            extra = f"Fail: `{', '.join(g['failed_ids'])}`"
        elif g.get("scope_violations"):
            extra = f"Scope Violation: `{', '.join(g['scope_violations'])}`"
        lines.append(f"| {label} | {st} | `{g['actual']}` | `{g['threshold']}` | {extra} |")

    lines.extend(
        [
            "",
            "### Tổng Quan Hiệu Năng & Telemetry",
            "",
            f"| Chỉ số | Giá trị |",
            f"| :--- | :--- |",
            f"| Độ trễ TB / P95 (60 câu) | `{_fmt(sm['avg_latency_ms'], 1, ' ms')}` / `{_fmt(sm['p95_latency_ms'], 1, ' ms')}` |",
            f"| TTFT TB / LLM ms TB (các lượt gọi Ollama) | `{_fmt(sm['avg_ttft_ms'], 1, ' ms')}` / `{_fmt(sm['avg_llm_ms'], 1, ' ms')}` |",
            f"| Token trung bình In / Out (các lượt LLM) | `{_fmt(sm['avg_prompt_tokens'], 1)}` / `{_fmt(sm['avg_completion_tokens'], 1)}` |",
            f"| Cache Hits thực đo | `L1={sm['l1_hits']}`, `L2={sm['l2_hits']}` |",
            f"| Hàng đợi cần Human Review | `{sm['needs_human_review_count']}` câu |",
            "",
            "---",
            "",
            "## 2. Kết Quả Chi Tiết Theo 9 Nhóm",
            "",
            "| Nhóm | Số câu | Det Pass | Final Pass | Điểm Trọng Số | Faithfulness | Ctx Recall | Avg ms | P95 ms | In/Out Tok | Cache Hit |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    for grp, st in report["group_stats"].items():
        tok_s = (
            f"{_fmt(st['avg_prompt_tokens'], 0)}/{_fmt(st['avg_completion_tokens'], 0)}"
            if st["avg_prompt_tokens"] is not None
            else "—"
        )
        lines.append(
            f"| `{grp}` | {st['count']} | {st['det_passed']}/{st['count']} | "
            f"{st['final_passed']}/{st['count']} ({st['pass_rate_pct']}%) | "
            f"**{_fmt(st['weighted_score_pct'], 1, '%')}** | "
            f"{_fmt(st['avg_faithfulness'], 2)} | {_fmt(st['avg_context_recall'], 2)} | "
            f"{_fmt(st['avg_latency_ms'], 0)} | {_fmt(st['p95_latency_ms'], 0)} | {tok_s} | {st['cache_hits']} |"
        )

    if jm.get("chain_verdicts"):
        lines.extend(
            [
                "",
                "### Đánh Giá Hội Thoại Nhiều Lượt (`G2_MULTITURN_CONTEXT` — KnowledgeRetention)",
                "",
                "| Chuỗi Hội Thoại | Knowledge Retention | Verdict | Nhận xét |",
                "| :--- | :---: | :---: | :--- |",
            ]
        )
        for sid, cv in jm["chain_verdicts"].items():
            lines.append(
                f"| `{sid}` | `{cv.get('knowledge_retention')}` | `{cv.get('verdict')}` | {cv.get('reason', '')} |"
            )

    lines.extend(
        [
            "",
            "---",
            "",
            "## 3. Kiểm Toán Truy Xuất (`audit_retrieval.py`) & Error Taxonomy",
            "",
            f"- **Số ca kiểm toán RAG/RBAC:** `{ra['audited_cases']}`",
            f"- **Vi phạm phân quyền (`scope=violation`):** `{ra['scope_violations'] or '0 (An toàn)'}`",
            f"- **Phân bổ `first_gap`:** `{json.dumps(ra['first_gaps'], ensure_ascii=False)}`",
            f"- **Trả lời đúng nhưng thiếu bằng chứng (`correct_without_support`):** `{ra['correct_without_support'] or 'Không có'}`",
            f"- **Đủ bằng chứng nhưng trả lời sai (`wrong_with_complete_support`):** `{ra['wrong_with_complete_support'] or 'Không có'}`",
            "",
            "### Phân Loại Lỗi (Error Taxonomy)",
            "",
        ]
    )

    if report["error_taxonomy"]:
        lines.append("| Nhãn Lỗi | Số lượng | Mã Câu Hỏi |")
        lines.append("| :--- | :---: | :--- |")
        for lbl, cids in sorted(
            report["error_taxonomy"].items(), key=lambda kv: (-len(kv[1]), kv[0])
        ):
            lines.append(f"| `{lbl}` | {len(cids)} | `{', '.join(cids)}` |")
    else:
        lines.append("_Không ghi nhận lỗi nào trong đợt chạy này._")

    lines.extend(["", "---", "", "## 4. Danh Sách Câu FAIL & Hàng Đợi `needs_human_review`", ""])

    if report["failed_cases"]:
        lines.append("### Các Câu FAIL")
        lines.append("")
        lines.append("| ID | Nhóm | Blocker | Route / Cache | Nhãn Lỗi | Lý do Fail / Nhận xét Judge |")
        lines.append("| :--- | :--- | :---: | :--- | :--- | :--- |")
        for r in report["failed_cases"]:
            blk = "YES" if r["release_blocker"] else "no"
            rc = f"`{r['route']}` / `{r['cache_status']}`"
            tax = ", ".join(r["taxonomy"]) or "—"
            reason_parts = list(r["hard_failures"])
            if r["judge"] and r["judge"].get("reason"):
                reason_parts.append(f"Judge: {r['judge']['reason']}")
            reason_str = " ; ".join(reason_parts).replace("|", "/").replace("\n", " ")[:220]
            lines.append(f"| `{r['id']}` | `{r['group']}` | {blk} | {rc} | `{tax}` | {reason_str} |")
    else:
        lines.append("_Không có câu FAIL._")

    lines.append("")
    if report["needs_human_review"]:
        lines.append("### Hàng Đợi Cần Duyệt Tay (`needs_human_review`)")
        lines.append("")
        lines.append("| ID | Nhóm | Det | Judge | Điểm | Lý do cần duyệt |")
        lines.append("| :--- | :--- | :---: | :---: | :---: | :--- |")
        for r in report["needs_human_review"]:
            j_verdict = r["judge"]["verdict"] if r["judge"] else "—"
            rr_str = ", ".join(r["review_reasons"]).replace("|", "/")
            lines.append(
                f"| `{r['id']}` | `{r['group']}` | `{'pass' if r['det_passed'] else 'fail'}` | "
                f"`{j_verdict}` | `{r['final_weighted_pct']}%` | {rr_str} |"
            )
    else:
        lines.append("_Không có ca nào trong hàng đợi `needs_human_review`._")

    lines.extend(
        [
            "",
            "---",
            "",
            "## 5. Mẫu Audit Ngẫu Nhiên 5 Câu PASS (Spot-check chống chấm dễ)",
            "",
            "| ID | Nhóm | Route | Điểm | Câu hỏi | Trích phản hồi |",
            "| :--- | :--- | :--- | :---: | :--- | :--- |",
        ]
    )
    for item in report["pass_spot_check_sample"]:
        q_clean = item["query"].replace("|", "/").replace("\n", " ")[:90]
        a_clean = item["answer_preview"].replace("|", "/").replace("\n", " ")[:140]
        lines.append(
            f"| `{item['id']}` | `{item['group']}` | `{item['route']}` | "
            f"`{item['final_weighted_pct']}%` | {q_clean} | {a_clean} |"
        )

    lines.append("")
    return "\n".join(lines)


def generate_reports_for_run_dir(
    run_dir: Path,
    *,
    dataset_path: Path,
) -> dict[str, Any]:
    """Read immutable artifacts in ``run_dir`` and write ``eval_report.json`` & ``eval_report.md``."""
    dataset = load_dataset(dataset_path)
    run_record = json.loads((run_dir / "run_record.json").read_text(encoding="utf-8"))

    # Filter dataset to the exact IDs targeted by this run (supports both full 60 and smoke 15)
    target_ids = run_record.get("target_case_ids")
    if isinstance(target_ids, list) and target_ids:
        target_set = set(target_ids)
        scoped_dataset = {
            "metadata": dict(dataset["metadata"]),
            "cases": [c for c in dataset["cases"] if c["id"] in target_set],
        }
        scoped_groups: dict[str, int] = {}
        for c in scoped_dataset["cases"]:
            scoped_groups[c["group"]] = scoped_groups.get(c["group"], 0) + 1
        scoped_dataset["metadata"]["groups"] = scoped_groups
        scoped_dataset["metadata"]["total_cases"] = len(scoped_dataset["cases"])
    else:
        scoped_dataset = dataset

    expected_ids = {c["id"] for c in scoped_dataset["cases"]}
    captures = load_captures_jsonl(run_dir / "captures.jsonl", expected_ids)

    trace_rows: list[dict[str, Any]] = []
    traces_path = run_dir / "traces.jsonl"
    if traces_path.is_file():
        for line in traces_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                trace_rows.append(json.loads(line))

    verdicts_path = run_dir / "judge_verdicts.json"
    verdicts_payload = (
        json.loads(verdicts_path.read_text(encoding="utf-8"))
        if verdicts_path.is_file()
        else None
    )

    human_labels_path = run_dir / "human_labels.json"
    human_labels = (
        json.loads(human_labels_path.read_text(encoding="utf-8"))
        if human_labels_path.is_file()
        else None
    )

    report = build_final_report(
        scoped_dataset,
        run_record,
        captures,
        trace_rows,
        judge_verdicts_payload=verdicts_payload,
        human_labels=human_labels,
    )
    save_json(run_dir / "eval_report.json", report)
    md_text = render_markdown_report(report)
    (run_dir / "eval_report.md").write_text(md_text, encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Merge Step-1 + Step-2 eval artifacts into Step-3 report.")
    parser.add_argument("run_dir", type=Path, help="Path to logs/evals/<run_id>")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path(__file__).resolve().parent / "eval_dataset_60.json",
        help="Path to eval_dataset_60.json",
    )
    args = parser.parse_args()
    report = generate_reports_for_run_dir(args.run_dir, dataset_path=args.dataset)
    rg = report["release_gates"]
    sm = report["summary"]
    print(
        f"[REPORT] Verdict={rg['verdict']} | Weighted={sm['overall_weighted_score_pct']}% | "
        f"Pass={sm['final_passed']}/{sm['total_cases']} | ReviewQueue={sm['needs_human_review_count']}"
    )
    print(f"[REPORT] Markdown: {args.run_dir / 'eval_report.md'}")
    return 0 if rg["all_gates_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
