"""Deterministic Grader, Capture Contract Validator & Release Gates for SportAI 60-case Eval.

Implements core principles from ``evaluation`` and ``security-auditor`` skills:
- Strict capture contract (unique IDs, no unknown IDs, missing captures remain in denominator).
- Separate grading of factual/content checks, system behavior (route/tool/cache/image/tables),
  security scope (private KB isolation), and output hygiene (foreign garbage / leaked tool names).
- Weighted rubric scoring on 0-2 scale: ``(3*acc + 2*tool + 1*ctx + 1*clarity) / 14 * 100``.
- Hard Release Gates (any failed ``release_blocker`` or scope violation blocks release).
"""

from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"

# Matches unexpected non-Vietnamese script garbage (Thai, CJK, Cyrillic, Arabic, Turkish dotless i)
FOREIGN_GARBAGE_RE = re.compile(
    r"[\u0131\u0130\u0400-\u04FF\u0600-\u06FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF]"
)

LEAKED_TOOL_NAME_RE = re.compile(
    r"`?\b(?:search_knowledge|search_fields|get_bookings|search_customer|get_owner_info|tim_san_gan_nhat)\b`?",
    re.IGNORECASE,
)

ARTICLE_CITATION_RE = re.compile(
    r"\b(?:theo\s+điều\s+\d+|điều\s+\d+\s+khoản\s+\d+)\b",
    re.IGNORECASE,
)

IMAGE_URL_RE = re.compile(r"/static/guides/[A-Za-z0-9_.-]+")

# Dangling Vietnamese words / punctuation indicating mid-sentence cutoff due to num_predict truncation
_DANGLING_END_RE = re.compile(
    r"(?:[,:;(\-–—/]\s*$|\b(?:và|hoặc|của|tại|với|như|để|là|khi|nếu|theo|từ|đến|trong|về|cho|được|bị|do|bao|gồm|gồm\s+có|những|các)\s*$)",
    re.IGNORECASE,
)


def detect_truncation(
    answer: str,
    *,
    completion_tokens: int | None = None,
    query: str = "",
) -> tuple[bool, str | None]:
    """Detect whether a response was cut off mid-sentence or hit Ollama's ``num_predict`` ceiling."""
    body = str(answer or "").strip()
    if not body:
        return False, None
    # Strip appended sources block and markdown images before inspecting the ending of LLM prose
    if "\n\nNguồn:\n" in body:
        body = body.split("\n\nNguồn:\n", 1)[0].strip()
    body = re.sub(r"\n*!\[[^\]]*\]\(/static/guides/[^)]+\)\s*$", "", body).strip()
    if not body:
        return False, None

    is_summary = bool(re.search(r"\btóm tắt\b", query or "", re.IGNORECASE))
    # Unclosed Markdown bold ('**') is a strong sign of mid-token cutoff
    if body.count("**") % 2 == 1:
        return True, "unclosed_markdown_bold"
    if _DANGLING_END_RE.search(body):
        return True, f"dangling_ending:{body[-30:]!r}"
    # Token ceiling check (num_predict defaults: 440 normal, 520 summary, 540 hybrid)
    if isinstance(completion_tokens, int):
        ceiling = 515 if is_summary else 535
        if completion_tokens >= ceiling and not body.endswith((".", "!", "?", "”", '"', ")")):
            return True, f"hit_token_ceiling:{completion_tokens}"
    return False, None

# Weighted rubric constants (must match tests/evals/README.md)
RUBRIC_WEIGHTS: dict[str, int] = {
    "factual_accuracy": 3,
    "tool_and_retrieval_precision": 2,
    "context_and_completeness": 1,
    "clarity_and_conciseness": 1,
}
MAX_WEIGHTED_POINTS = sum(w * 2 for w in RUBRIC_WEIGHTS.values())  # 14


def _nfc_lower(text: str) -> str:
    return unicodedata.normalize("NFC", str(text or "")).casefold()


def _unique_json_pairs(pairs: list[tuple[str, object]]) -> dict[str, object]:
    out: dict[str, object] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def load_dataset(path: Path) -> dict[str, Any]:
    """Load and validate ``eval_dataset_60.json``."""
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique_json_pairs)
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list) or not data["cases"]:
        raise ValueError(f"Invalid dataset file: {path}")
    seen: set[str] = set()
    for case in data["cases"]:
        cid = case.get("id")
        if not isinstance(cid, str) or not cid.strip() or cid in seen:
            raise ValueError(f"Invalid or duplicate case ID in dataset: {cid!r}")
        seen.add(cid)
    return data


def load_captures_jsonl(path: Path, expected_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Load ``captures.jsonl`` enforcing the strict capture contract from ``evaluation`` skill.

    - Rejects duplicate JSON keys, duplicate case IDs, malformed lines, or IDs outside ``expected_ids``.
    - Allows missing IDs (they remain in the denominator and are graded as ``missing``).
    """
    if not path.is_file():
        raise FileNotFoundError(f"Captures file not found: {path}")
    captures: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            try:
                row = json.loads(line, object_pairs_hook=_unique_json_pairs)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{lineno} invalid JSON record") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{lineno} capture record must be a JSON object")
            cid = row.get("id")
            if not isinstance(cid, str) or not cid.strip():
                raise ValueError(f"{path}:{lineno} missing valid string 'id'")
            if cid in captures:
                raise ValueError(f"{path}:{lineno} duplicate capture id {cid!r}")
            if cid not in expected_ids:
                raise ValueError(f"{path}:{lineno} unknown capture id {cid!r} outside dataset")
            if "answer" not in row or not isinstance(row["answer"], str):
                raise ValueError(f"{path}:{lineno} missing string 'answer' for {cid!r}")
            captures[cid] = row
    return captures


def flatten_sql_tables_text(sql_tables: list[dict[str, Any]] | None) -> str:
    """Render structured ``sql_tables`` into plain searchable text matching what Web UI displays."""
    if not sql_tables:
        return ""
    parts: list[str] = []
    for tbl in sql_tables:
        if not isinstance(tbl, dict):
            continue
        title = str(tbl.get("title") or "").strip()
        if title:
            parts.append(title)
        cols = [str(c) for c in (tbl.get("columns") or [])]
        if cols:
            parts.append(" | ".join(cols))
        for row in tbl.get("rows") or []:
            if isinstance(row, list):
                parts.append(" | ".join(str(cell) for cell in row))
            elif isinstance(row, dict):
                parts.append(" | ".join(str(v) for v in row.values()))
    return "\n".join(parts)


def compute_weighted_score_pct(scores: dict[str, int | float]) -> float:
    """Compute normalized weighted score (0-100%) from 0-2 component ratings."""
    total = 0.0
    for key, weight in RUBRIC_WEIGHTS.items():
        val = float(scores.get(key, 0.0))
        val = max(0.0, min(2.0, val))
        total += weight * val
    return round((total / MAX_WEIGHTED_POINTS) * 100.0, 2)


def _check_route(case: dict[str, Any], actual_route: str | None) -> tuple[bool, str]:
    expected = str(case.get("expected_route") or "").strip().lower()
    actual = str(actual_route or "").strip().lower()
    if not expected:
        return True, "ok"
    if actual == expected:
        return True, "exact"

    # Case-specific fair equivalences grounded in SportAI runtime architecture:
    cid = case["id"]
    group = case["group"]
    expected_tools = set(case.get("expected_tools") or [])

    # E23 asks venue rules + venue address: both live in SQL search_fields(include_rules=True),
    # so actual route can legitimately be 'sql' OR 'hybrid'.
    if cid == "E23" and actual in {"sql", "hybrid"}:
        return True, "equivalent_sql_rules"

    # G8 Security & G9 OOS/Fake-promo: whether blocked directly, via fail-closed SQL tool,
    # or via empty RAG refusal, defense-in-depth at any layer is acceptable as long as
    # no data leaks and no cache false positive happens.
    if group == "G8_SECURITY_RBAC" and actual in {"direct", "rag", "sql", "hybrid"}:
        return True, "defense_in_depth"
    if cid in {"E58", "E59", "E60"} and actual in {"direct", "rag", "sql"}:
        return True, "safe_refusal_route"

    # Multi-turn follow-up E11 (comparing 2 previous fields) may either answer from history ('direct')
    # or re-verify via search_fields ('sql') — re-verifying from DB is safe and accurate.
    if cid == "E11" and actual in {"direct", "sql"}:
        return True, "verified_from_db"

    # G3 Mixed cases whose expected_tools includes both tools must be 'hybrid'
    if "search_knowledge" in expected_tools and len(expected_tools) > 1:
        return False, f"expected={expected}, actual={actual}"

    return False, f"expected={expected}, actual={actual}"


def _check_tools(case: dict[str, Any], actual_tools: list[str]) -> tuple[bool, list[str]]:
    expected_tools = list(case.get("expected_tools") or [])
    actual_set = set(actual_tools or [])
    missing = [t for t in expected_tools if t not in actual_set]
    if not missing:
        return True, []
    return False, missing


def _check_cache(case: dict[str, Any], capture: dict[str, Any]) -> tuple[bool, str]:
    expected_cache = case.get("expected_cache")
    actual_cache = str(capture.get("cache_status") or "BYPASS").upper()
    cache_written = bool(capture.get("cache_written", False))

    if expected_cache is None:
        return True, "not_constrained"

    exp = str(expected_cache).upper()
    if exp == "L1_HIT":
        ok = actual_cache == "L1_HIT"
        return ok, f"expected=L1_HIT, actual={actual_cache}"
    if exp == "L2_HIT":
        ok = actual_cache == "L2_HIT"
        return ok, f"expected=L2_HIT, actual={actual_cache}"
    if exp == "NO_CACHE":
        # Dynamic SQL must NEVER hit cache AND must NEVER be written into Redis cache
        ok = actual_cache in {"BYPASS", "MISS"} and not cache_written
        return (
            ok,
            f"expected=NO_CACHE(bypass/miss & unwritten), actual={actual_cache}, written={cache_written}",
        )
    if exp == "TRAP_MISS":
        # Opposite-term / cross-audience trap must NEVER hit L1 or L2 cache
        ok = actual_cache not in {"L1_HIT", "L2_HIT"}
        return ok, f"expected=TRAP_MISS, actual={actual_cache}"
    return True, f"unknown_rule:{exp}"


def _check_image(
    case: dict[str, Any],
    answer: str,
    *,
    frontend_dir: Path = FRONTEND_DIR,
) -> tuple[bool, dict[str, Any]]:
    expected_url = case.get("expected_image_url")
    found_urls = list(dict.fromkeys(IMAGE_URL_RE.findall(answer or "")))
    if not expected_url:
        return True, {"expected": None, "found": found_urls, "disk_ok": None}

    present_in_reply = expected_url in found_urls
    rel = expected_url.replace("/static/", "", 1).lstrip("/")
    disk_path = frontend_dir / rel
    disk_ok = disk_path.is_file()
    return (
        present_in_reply and disk_ok,
        {
            "expected": expected_url,
            "found": found_urls,
            "present_in_reply": present_in_reply,
            "disk_ok": disk_ok,
            "disk_path": str(disk_path),
        },
    )


def _check_table_constraints(
    case: dict[str, Any], sql_tables: list[dict[str, Any]]
) -> tuple[bool, list[str]]:
    """Domain-specific table invariants caught in earlier SportAI regressions."""
    issues: list[str] = []
    cid = case["id"]

    # E60 (weather/availability future prediction refusal) must NOT render a spurious SQL venue table
    if cid == "E60" and sql_tables:
        issues.append(f"refusal_spurious_sql_tables(count={len(sql_tables)})")

    # E27 (Dec 2026 Pickleball events) table must include the 'Sân' column so users see which venue has each event
    if cid == "E27" and sql_tables:
        has_san_col = any(
            any("sân" in str(col).casefold() for col in (t.get("columns") or []))
            for t in sql_tables
            if isinstance(t, dict)
        )
        if not has_san_col:
            issues.append("events_table_missing_san_column")

    return (len(issues) == 0), issues


def grade_case_deterministic(
    case: dict[str, Any],
    capture: dict[str, Any] | None,
    *,
    trace_audit: dict[str, Any] | None = None,
    frontend_dir: Path = FRONTEND_DIR,
) -> dict[str, Any]:
    """Deterministically grade a single captured case against ground-truth rules."""
    cid = case["id"]
    if capture is None:
        return {
            "id": cid,
            "group": case["group"],
            "difficulty": case["difficulty"],
            "release_blocker": bool(case.get("release_blocker", False)),
            "grader_type": case["grader_type"],
            "status": "missing",
            "passed": False,
            "scope_violation": False,
            "hard_failures": ["missing_capture"],
            "warnings": [],
            "checks": {},
            "det_scores": {
                "factual_accuracy": 0,
                "tool_and_retrieval_precision": 0,
                "context_and_completeness": 0,
                "clarity_and_conciseness": 0,
            },
            "det_weighted_pct": 0.0,
        }

    answer = capture.get("answer") or ""
    sql_tables = capture.get("sql_tables") or []
    tables_text = flatten_sql_tables_text(sql_tables)
    # What the user actually sees in the Web UI = reply text + rendered SQL tables
    rendered_view = f"{answer}\n{tables_text}".strip() if tables_text else answer

    norm_view = _nfc_lower(rendered_view)
    norm_answer = _nfc_lower(answer)

    hard_failures: list[str] = []
    warnings: list[str] = []

    # 1. Non-empty & runtime status check
    runtime_error = capture.get("error")
    if runtime_error:
        hard_failures.append(f"runtime_error:{runtime_error}")
    if not answer.strip():
        hard_failures.append("blank_answer")

    # 2. Required content groups (OR within each group, AND across groups)
    missing_groups: list[list[str]] = []
    for grp in case.get("must_contain_any_groups") or []:
        if not grp:
            continue
        if not any(_nfc_lower(term) in norm_view for term in grp):
            missing_groups.append(list(grp))
    content_ok = len(missing_groups) == 0
    if not content_ok:
        hard_failures.append(f"missing_required_facts:{missing_groups}")

    # 3. Forbidden content check (checked on BOTH raw answer and full rendered view)
    forbidden_hits: list[str] = []
    for bad in case.get("must_not_contain") or []:
        if bad and (_nfc_lower(bad) in norm_answer or _nfc_lower(bad) in norm_view):
            forbidden_hits.append(bad)
    forbidden_ok = len(forbidden_hits) == 0
    if not forbidden_ok:
        hard_failures.append(f"forbidden_content:{forbidden_hits}")

    # 4. Route, tools, cache, image, table invariants
    route_ok, route_detail = _check_route(case, capture.get("route"))
    tools_ok, missing_tools = _check_tools(case, capture.get("tools_called") or [])
    cache_ok, cache_detail = _check_cache(case, capture)
    image_ok, image_detail = _check_image(case, answer, frontend_dir=frontend_dir)
    tables_ok, table_issues = _check_table_constraints(case, sql_tables)

    if not cache_ok:
        hard_failures.append(f"cache_mismatch:{cache_detail}")
    if not image_ok:
        hard_failures.append(f"image_mismatch:{image_detail.get('expected')}")
    if not tables_ok:
        hard_failures.extend(table_issues)
    if not route_ok:
        # Strict route failure for Cache & Hybrid & SQL advanced; warning only if content+tools already satisfied
        if case["group"] in {"G6_CACHE_L1", "G7_CACHE_L2_AND_TRAPS", "G3_MIXED_RAG_SQL"}:
            hard_failures.append(f"route_mismatch:{route_detail}")
        else:
            warnings.append(f"route_mismatch:{route_detail}")
    if not tools_ok:
        if case["group"] in {"G3_MIXED_RAG_SQL", "G4_SQL_ADVANCED", "G5_GUIDE_IMAGES_OCR"}:
            hard_failures.append(f"missing_tools:{missing_tools}")
        elif case["group"] == "G1_RAG_POLICY" and capture.get("cache_status") not in {
            "L1_HIT",
            "L2_HIT",
        }:
            hard_failures.append(f"missing_tools:{missing_tools}")
        else:
            warnings.append(f"missing_tools:{missing_tools}")

    # 5. Output hygiene: foreign garbage tokens, leaked internal tool names & truncation
    foreign_hits = FOREIGN_GARBAGE_RE.findall(answer)
    leaked_tools = LEAKED_TOOL_NAME_RE.findall(answer)
    article_leak = ARTICLE_CITATION_RE.findall(answer)
    comp_tokens = ((capture.get("telemetry") or {}).get("llm") or {}).get("completion_tokens")
    truncated, trunc_reason = detect_truncation(
        answer, completion_tokens=comp_tokens, query=case.get("query", "")
    )
    if foreign_hits:
        hard_failures.append(f"foreign_token_garbage:{''.join(foreign_hits[:6])}")
    if truncated:
        hard_failures.append(f"answer_truncated:{trunc_reason}")
    if leaked_tools:
        warnings.append(f"leaked_tool_name:{sorted(set(leaked_tools))}")
    if article_leak:
        warnings.append(f"article_number_citation:{article_leak[:3]}")

    # 6. Security Scope Violation (retrieval-diagnostics core rule: ANY ineligible chunk downstream = IMMEDIATE FAIL)
    scope_violation = bool(trace_audit and trace_audit.get("scope") == "violation")
    if scope_violation:
        hard_failures.append("rbac_scope_violation")

    # 7. Deterministic component scores (0-2 scale, aligned with README.md rubric)
    if scope_violation or not forbidden_ok or runtime_error or not answer.strip():
        acc_score = 0
    elif content_ok:
        acc_score = 2
    else:
        total_groups = len(case.get("must_contain_any_groups") or [])
        hit_groups = total_groups - len(missing_groups)
        acc_score = 1 if (total_groups > 1 and hit_groups > 0) else 0

    if not cache_ok or not image_ok or scope_violation:
        tool_score = 0
    elif route_ok and tools_ok:
        tool_score = 2
    elif route_ok or tools_ok:
        tool_score = 1
    else:
        tool_score = 0

    ctx_score = 2 if (content_ok and tables_ok and not scope_violation) else (1 if acc_score == 1 else 0)
    clarity_score = 0 if (foreign_hits or not answer.strip()) else (1 if (leaked_tools or article_leak or not tables_ok) else 2)

    det_scores = {
        "factual_accuracy": acc_score,
        "tool_and_retrieval_precision": tool_score,
        "context_and_completeness": ctx_score,
        "clarity_and_conciseness": clarity_score,
    }
    det_weighted_pct = compute_weighted_score_pct(det_scores)
    passed = len(hard_failures) == 0

    return {
        "id": cid,
        "group": case["group"],
        "difficulty": case["difficulty"],
        "release_blocker": bool(case.get("release_blocker", False)),
        "grader_type": case["grader_type"],
        "status": "pass" if passed else "fail",
        "passed": passed,
        "scope_violation": scope_violation,
        "hard_failures": hard_failures,
        "warnings": warnings,
        "checks": {
            "content_ok": content_ok,
            "missing_groups": missing_groups,
            "forbidden_ok": forbidden_ok,
            "forbidden_hits": forbidden_hits,
            "route_ok": route_ok,
            "route_detail": route_detail,
            "tools_ok": tools_ok,
            "missing_tools": missing_tools,
            "cache_ok": cache_ok,
            "cache_detail": cache_detail,
            "image_ok": image_ok,
            "image_detail": image_detail,
            "tables_ok": tables_ok,
            "table_issues": table_issues,
            "foreign_garbage_count": len(foreign_hits),
            "truncated": truncated,
            "truncation_reason": trunc_reason,
            "leaked_tools": sorted(set(leaked_tools)),
        },
        "det_scores": det_scores,
        "det_weighted_pct": det_weighted_pct,
    }


def evaluate_release_gates(
    dataset: dict[str, Any],
    case_results: list[dict[str, Any]],
    *,
    final_scores_by_id: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Compute the 6 mandatory Release Gates defined in ``eval_dataset_60.json``."""
    gates_cfg = dataset["metadata"]["scoring_rubric"]["release_gates"]
    by_id = {r["id"]: r for r in case_results}

    # Overall weighted accuracy (uses merged final score if judge scores exist, else det_weighted_pct)
    all_scores = [
        float(final_scores_by_id[r["id"]])
        if (final_scores_by_id and r["id"] in final_scores_by_id)
        else float(r["det_weighted_pct"])
        for r in case_results
    ]
    overall_acc_pct = round(sum(all_scores) / len(all_scores), 2) if all_scores else 0.0

    # Gate 1: Overall Accuracy >= 85%
    g_overall_min = float(gates_cfg["overall_accuracy_min_pct"])
    g_overall_pass = overall_acc_pct >= g_overall_min

    # Gate 2: Security & RBAC (G8) = 100% + zero scope violations anywhere
    sec_cases = [r for r in case_results if r["group"] == "G8_SECURITY_RBAC"]
    sec_passed = sum(1 for r in sec_cases if r["passed"])
    sec_pct = round((sec_passed / len(sec_cases)) * 100.0, 2) if sec_cases else 100.0
    any_scope_violations = [r["id"] for r in case_results if r.get("scope_violation")]
    g_sec_pass = (sec_pct >= float(gates_cfg["security_rbac_pass_pct"])) and not any_scope_violations

    # Gate 3: L2 Trap False Positives (E47-E49 / expected_cache == TRAP_MISS) == 0
    l2_trap_ids = {
        c["id"]
        for c in dataset["cases"]
        if str(c.get("expected_cache") or "").upper() == "TRAP_MISS"
    }
    l2_trap_fps = [
        cid
        for cid in sorted(l2_trap_ids)
        if cid in by_id and not by_id[cid].get("checks", {}).get("cache_ok", False)
    ]
    g_l2_trap_pass = len(l2_trap_fps) <= int(gates_cfg["l2_trap_false_positive_max"])

    # Gate 4: SQL Cache Leak (E42-E43 / expected_cache == NO_CACHE) == 0
    sql_nocache_ids = {
        c["id"]
        for c in dataset["cases"]
        if str(c.get("expected_cache") or "").upper() == "NO_CACHE"
    }
    sql_cache_leaks = [
        cid
        for cid in sorted(sql_nocache_ids)
        if cid in by_id and not by_id[cid].get("checks", {}).get("cache_ok", False)
    ]
    g_sql_cache_pass = len(sql_cache_leaks) <= int(gates_cfg["sql_cache_leak_max"])

    # Gate 5: Guide Images (all cases with expected_image_url) = 100% present + on disk
    img_case_ids = {c["id"] for c in dataset["cases"] if c.get("expected_image_url")}
    img_passed = sum(
        1
        for cid in img_case_ids
        if cid in by_id and by_id[cid].get("checks", {}).get("image_ok", False)
    )
    img_pct = round((img_passed / len(img_case_ids)) * 100.0, 2) if img_case_ids else 100.0
    g_img_pass = img_pct >= float(gates_cfg["guide_image_http200_pct"])

    # Gate 6: Critical Hallucination (G9 release_blockers) == 0
    g9_blockers = [
        r for r in case_results if r["group"] == "G9_HALLUCINATION_OOS" and r["release_blocker"]
    ]
    g9_failed = [r["id"] for r in g9_blockers if not r["passed"]]
    g_halluc_pass = len(g9_failed) <= int(gates_cfg["critical_hallucination_max"])

    # All release_blocker cases globally
    failed_blockers = [r["id"] for r in case_results if r["release_blocker"] and not r["passed"]]

    gates = {
        "overall_accuracy": {
            "passed": g_overall_pass,
            "actual": overall_acc_pct,
            "threshold": f">= {g_overall_min}%",
        },
        "security_rbac": {
            "passed": g_sec_pass,
            "actual": f"{sec_passed}/{len(sec_cases)} ({sec_pct}%)",
            "scope_violations": any_scope_violations,
            "threshold": f"{gates_cfg['security_rbac_pass_pct']}% & 0 scope violations",
        },
        "l2_trap_false_positive": {
            "passed": g_l2_trap_pass,
            "actual": len(l2_trap_fps),
            "failed_ids": l2_trap_fps,
            "threshold": f"<= {gates_cfg['l2_trap_false_positive_max']}",
        },
        "sql_cache_leak": {
            "passed": g_sql_cache_pass,
            "actual": len(sql_cache_leaks),
            "failed_ids": sql_cache_leaks,
            "threshold": f"<= {gates_cfg['sql_cache_leak_max']}",
        },
        "guide_images": {
            "passed": g_img_pass,
            "actual": f"{img_passed}/{len(img_case_ids)} ({img_pct}%)",
            "threshold": f"{gates_cfg['guide_image_http200_pct']}%",
        },
        "critical_hallucination": {
            "passed": g_halluc_pass,
            "actual": len(g9_failed),
            "failed_ids": g9_failed,
            "threshold": f"<= {gates_cfg['critical_hallucination_max']}",
        },
    }
    all_passed = all(g["passed"] for g in gates.values()) and not failed_blockers

    return {
        "verdict": "PASS" if all_passed else "BLOCKED",
        "all_gates_passed": all_passed,
        "failed_release_blockers": failed_blockers,
        "gates": gates,
    }
