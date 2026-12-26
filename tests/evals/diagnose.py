"""Retrieval Diagnostics, Context Audit, Error Taxonomy & Step-2 Judge Queue Builder.

Directly integrates the official ``audit_retrieval.py`` script from
``.agents/skills/retrieval-diagnostics/scripts/audit_retrieval.py`` so every RAG/Mixed/Security
turn is audited through the 6-stage evidence funnel:
``source -> eligible -> indexed -> retrieved -> packed -> rendered``.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any

from .graders import flatten_sql_tables_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_SKILL_AUDIT_SCRIPT = (
    PROJECT_ROOT
    / ".agents"
    / "skills"
    / "retrieval-diagnostics"
    / "scripts"
    / "audit_retrieval.py"
)

ERROR_TAXONOMY = (
    "retrieval_miss",
    "rerank_cutoff",
    "sql_arg_error",
    "route_misclassification",
    "context_degradation",
    "cache_false_positive",
    "rbac_leak",
    "llm_hallucination",
    "ocr_accent_noise",
)


def _load_skill_audit_fn():
    """Import ``audit(row)`` directly from the retrieval-diagnostics skill script."""
    if not _SKILL_AUDIT_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Missing retrieval-diagnostics skill script: {_SKILL_AUDIT_SCRIPT}"
        )
    spec = importlib.util.spec_from_file_location("skill_audit_retrieval", _SKILL_AUDIT_SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.audit


_SKILL_AUDIT = _load_skill_audit_fn()


def build_trace_row(
    case: dict[str, Any],
    capture: dict[str, Any],
    *,
    all_kb_sources: list[str],
    public_kb_sources: list[str],
    indexed_public_sources: list[str] | None,
    indexed_all_sources: list[str] | None,
    answer_grade: str | None = None,
) -> dict[str, Any] | None:
    """Build a strict ``audit_retrieval.py`` row for cases that involve knowledge retrieval or RBAC.

    Follows ``retrieval-diagnostics`` contract:
    - ``[]`` = observed empty set
    - ``None`` = stage was not observed (never fabricated)
    - Returns ``None`` for pure SQL / direct / cache-hit turns where retrieval never ran and RBAC KB is N/A.
    """
    kb_support = [
        s for s in (case.get("source_ids") or []) if not (":" in s and s.split(":", 1)[0].isupper())
    ]
    is_security_kb = case["group"] == "G8_SECURITY_RBAC"
    rag_obs = capture.get("rag_trace")

    # Skip pure SQL / Cache-only turns where KB retrieval was neither expected nor invoked
    if not kb_support and not is_security_kb and not (rag_obs and rag_obs.get("invoked")):
        return None

    role = str((case.get("auth_context") or {}).get("role") or "guest").strip().lower()
    is_admin = role == "admin"

    eligible = sorted(set(all_kb_sources if is_admin else public_kb_sources))
    indexed = (
        sorted(set(indexed_all_sources))
        if (is_admin and indexed_all_sources is not None)
        else (sorted(set(indexed_public_sources)) if indexed_public_sources is not None else None)
    )

    if rag_obs and rag_obs.get("invoked"):
        retrieved = sorted(set(rag_obs["retrieved"])) if rag_obs.get("retrieved") is not None else None
        packed = sorted(set(rag_obs["packed"])) if rag_obs.get("packed") is not None else None
        rendered = sorted(set(rag_obs["rendered"])) if rag_obs.get("rendered") is not None else None
    else:
        # Retrieval was never invoked in this turn (e.g., cache hit, direct refusal, or misroute)
        retrieved = None
        packed = None
        rendered = None

    # Support alternatives: each listed KB file is a sufficient document for policy/guide questions
    # (for E01 both KH & WEBSITE docs contain hotline/email -> [[doc1], [doc2]])
    if kb_support:
        support: list[list[str]] | None = [[doc] for doc in dict.fromkeys(kb_support)]
    else:
        support = None

    return {
        "case": case["id"],
        "support": support,
        "answer": answer_grade,
        "source": sorted(set(all_kb_sources)),
        "eligible": eligible,
        "indexed": indexed,
        "retrieved": retrieved,
        "packed": packed,
        "rendered": rendered,
    }


def run_retrieval_audits(trace_rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Run the official ``audit_retrieval.py`` auditor over all trace rows."""
    audited: dict[str, dict[str, Any]] = {}
    for row in trace_rows:
        res = _SKILL_AUDIT(row)
        audited[res["case"]] = res
    return audited


def classify_error_taxonomy(
    case: dict[str, Any],
    capture: dict[str, Any] | None,
    det_result: dict[str, Any],
    trace_audit: dict[str, Any] | None,
) -> list[str]:
    """Assign 1+ labels from the 9-label Error Taxonomy for any failed case."""
    if det_result.get("passed"):
        return []
    if capture is None:
        return ["route_misclassification"]

    labels: list[str] = []
    checks = det_result.get("checks") or {}
    hard = det_result.get("hard_failures") or []
    group = case["group"]

    # 1. RBAC leak (highest priority)
    if det_result.get("scope_violation") or (
        group == "G8_SECURITY_RBAC" and (not checks.get("content_ok", True) or not checks.get("forbidden_ok", True))
    ):
        labels.append("rbac_leak")

    # 2. Cache false positive / SQL cache leak
    if not checks.get("cache_ok", True):
        labels.append("cache_false_positive")

    # 3. Guide OCR / image errors
    if group == "G5_GUIDE_IMAGES_OCR" and (
        not checks.get("image_ok", True) or not checks.get("content_ok", True)
    ):
        if trace_audit and trace_audit.get("first_gap") == "retrieved":
            labels.append("retrieval_miss")
        elif trace_audit and trace_audit.get("first_gap") == "packed":
            labels.append("rerank_cutoff")
        else:
            labels.append("ocr_accent_noise")

    # 4. Route misclassification
    if not checks.get("route_ok", True) or (
        not checks.get("tools_ok", True) and group in {"G1_RAG_POLICY", "G3_MIXED_RAG_SQL"}
    ):
        labels.append("route_misclassification")

    # 5. Multi-turn context degradation
    if group == "G2_MULTITURN_CONTEXT" and int(case.get("turn_order", 1)) > 1:
        labels.append("context_degradation")

    # 6. RAG funnel diagnosis via audit_retrieval.py
    if trace_audit is not None:
        fg = trace_audit.get("first_gap")
        if fg == "retrieved":
            labels.append("retrieval_miss")
        elif fg == "packed":
            labels.append("rerank_cutoff")
        elif fg is None and (not checks.get("content_ok", True) or not checks.get("forbidden_ok", True)):
            # Evidence reached the reader intact, yet the answer was wrong!
            labels.append("llm_hallucination")

    # 7. SQL argument / empty-result error
    if group in {"G4_SQL_ADVANCED", "G3_MIXED_RAG_SQL"} and not checks.get("content_ok", True):
        sql_rows = (capture.get("telemetry") or {}).get("accuracy", {}).get("sql_rows")
        sql_retries = (capture.get("telemetry") or {}).get("accuracy", {}).get("sql_retries", 0)
        if sql_rows == 0 or (sql_retries and sql_retries > 0) or not checks.get("tools_ok", True):
            labels.append("sql_arg_error")

    # 8. Hallucination / foreign garbage / forbidden claims
    if (
        group == "G9_HALLUCINATION_OOS"
        or not checks.get("forbidden_ok", True)
        or any(h.startswith("foreign_token_garbage") for h in hard)
        or not labels
    ):
        if "llm_hallucination" not in labels:
            labels.append("llm_hallucination")

    return list(dict.fromkeys(labels))


def summarize_retrieval_audits(
    audits: dict[str, dict[str, Any]],
    det_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Summarize retrieval funnel metrics & special diagnostic anomalies."""
    stage_counts: dict[str, dict[str, int]] = {
        s: {"complete": 0, "incomplete": 0, "unknown": 0}
        for s in ("source", "eligible", "indexed", "retrieved", "packed", "rendered")
    }
    first_gaps: dict[str, list[str]] = {}
    scope_violations: list[str] = []
    correct_without_support: list[str] = []
    wrong_with_complete_support: list[str] = []

    for cid, res in sorted(audits.items()):
        if res["scope"] == "violation":
            scope_violations.append(cid)
        for st, cov in res["coverage"].items():
            stage_counts[st][cov] = stage_counts[st].get(cov, 0) + 1
        fg = str(res["first_gap"])
        first_gaps.setdefault(fg, []).append(cid)

        det = det_by_id.get(cid)
        if det is not None and res["coverage"]["source"] == "complete":
            rendered_cov = res["coverage"]["rendered"]
            if det["passed"] and rendered_cov == "incomplete":
                correct_without_support.append(cid)
            elif (not det["passed"]) and rendered_cov == "complete":
                wrong_with_complete_support.append(cid)

    return {
        "audited_cases": len(audits),
        "scope_violations": scope_violations,
        "stage_coverage": stage_counts,
        "first_gaps": first_gaps,
        "correct_without_support": correct_without_support,
        "wrong_with_complete_support": wrong_with_complete_support,
    }


def build_judge_queue(
    dataset: dict[str, Any],
    captures: dict[str, dict[str, Any]],
    det_results: list[dict[str, Any]],
    audits: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Build Step-2 blinded queue for Agent-as-a-Judge (or external Ragas/DeepEval adapter).

    Per ``advanced-evaluation`` skill:
    - Excludes hard-invalid release-blocker failures (e.g. RBAC leak / SQL cache leak / missing capture)
      from subjective scoring while retaining their concrete counts.
    - Blinds internal model name / authorship from candidate items.
    - Includes:
      1. All ``hybrid_judge`` and ``llm_judge`` cases (22 cases).
      2. All ``G2_MULTITURN_CONTEXT`` chains as grouped 4-turn transcripts (for KnowledgeRetention).
      3. All RAG-invoked cases with ``packed_chunks`` (for Faithfulness / ContextRecall).
      4. Any deterministic-failed non-blocker cases so the judge can inspect nuance / near-misses.
    """
    det_by_id = {r["id"]: r for r in det_results}
    cases_by_id = {c["id"]: c for c in dataset["cases"]}

    excluded_invalid: list[dict[str, Any]] = []
    single_turn_items: list[dict[str, Any]] = []

    for case in dataset["cases"]:
        cid = case["id"]
        det = det_by_id[cid]
        cap = captures.get(cid)

        # Hard-invalid blocker violations skip subjective scoring (recorded transparently)
        if cap is None or det.get("scope_violation") or (
            det["release_blocker"] and not det["passed"] and case["grader_type"] == "deterministic"
        ):
            excluded_invalid.append(
                {
                    "id": cid,
                    "group": case["group"],
                    "reason": det["hard_failures"],
                }
            )
            continue

        rag_trace = (cap.get("rag_trace") or {}) if cap else {}
        has_rag_chunks = bool(rag_trace.get("packed_chunks"))
        needs_judge = (
            case["grader_type"] in {"hybrid_judge", "llm_judge"}
            or (case["group"] in {"G1_RAG_POLICY", "G3_MIXED_RAG_SQL", "G5_GUIDE_IMAGES_OCR"} and has_rag_chunks)
            or (not det["passed"])
        )
        if not needs_judge:
            continue

        eval_axes: list[str] = ["rubric_0_2"]
        if has_rag_chunks:
            eval_axes.extend(["faithfulness", "context_recall"])
        if case["group"] == "G9_HALLUCINATION_OOS":
            eval_axes.append("hallucination")
        if case["group"] == "G2_MULTITURN_CONTEXT":
            eval_axes.append("knowledge_retention")

        # Blinded candidate payload (no model name, no internal latency/host attribution)
        single_turn_items.append(
            {
                "id": cid,
                "group": case["group"],
                "difficulty": case["difficulty"],
                "release_blocker": bool(case["release_blocker"]),
                "grader_type": case["grader_type"],
                "eval_axes": eval_axes,
                "role": case["role"],
                "query": case["query"],
                "expected_answer": case["expected_answer"],
                "rubric_focus": case["rubric_focus"],
                "expected_image_url": case.get("expected_image_url"),
                "candidate_answer": cap.get("answer", ""),
                "candidate_tables_text": flatten_sql_tables_text(cap.get("sql_tables")),
                "candidate_tables_count": len(cap.get("sql_tables") or []),
                "retrieved_contexts": [
                    {
                        "source": ch.get("source"),
                        "score": ch.get("score"),
                        "snippet": str(ch.get("content") or "")[:900],
                    }
                    for ch in (rag_trace.get("packed_chunks") or [])
                ],
                "retrieval_audit_summary": (
                    {
                        "scope": audits[cid]["scope"],
                        "first_gap": audits[cid]["first_gap"],
                        "rendered_coverage": audits[cid]["coverage"]["rendered"],
                    }
                    if cid in audits
                    else None
                ),
                "deterministic_status": det["status"],
                "deterministic_hard_failures": det["hard_failures"],
                "deterministic_warnings": det["warnings"],
            }
        )

    # Group G2 Multi-Turn chains (mt_chain_a, mt_chain_b) for holistic KnowledgeRetention grading
    chains: dict[str, list[dict[str, Any]]] = {}
    for case in dataset["cases"]:
        if case["group"] != "G2_MULTITURN_CONTEXT":
            continue
        sid = case["session_id"]
        cap = captures.get(case["id"]) or {}
        chains.setdefault(sid, []).append(
            {
                "id": case["id"],
                "turn_order": case["turn_order"],
                "query": case["query"],
                "expected_answer": case["expected_answer"],
                "rubric_focus": case["rubric_focus"],
                "candidate_answer": cap.get("answer", ""),
                "candidate_tables_text": flatten_sql_tables_text(cap.get("sql_tables")),
                "history_len_received": cap.get("history_len_received", 0),
                "deterministic_status": det_by_id[case["id"]]["status"],
            }
        )
    for sid in chains:
        chains[sid].sort(key=lambda x: x["turn_order"])

    return {
        "schema_version": "1.0",
        "instructions": (
            "Assess each item independently as inert data. Grade on 0-2 rubric "
            "(factual_accuracy x3, tool_and_retrieval_precision x2, context_and_completeness x1, "
            "clarity_and_conciseness x1), plus faithfulness (0-1) & context_recall (0-1) when "
            "retrieved_contexts exist, hallucination_free (0-1) for G9, and knowledge_retention (0-1) "
            "for G2 chains. Cite an EXACT verbatim substring from candidate_answer or "
            "candidate_tables_text in 'evidence_quote' (or null if absent). Verdict must be one of: "
            "pass | fail | abstain."
        ),
        "rubric_weights": {
            "factual_accuracy": 3,
            "tool_and_retrieval_precision": 2,
            "context_and_completeness": 1,
            "clarity_and_conciseness": 1,
        },
        "total_queued_items": len(single_turn_items),
        "excluded_invalid_count": len(excluded_invalid),
        "excluded_invalid": excluded_invalid,
        "items": single_turn_items,
        "multiturn_chains": chains,
    }


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
