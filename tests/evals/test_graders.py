"""Grader Mutation Self-Tests (per ``evaluation`` & ``advanced-evaluation`` skills).

Verifies that our deterministic grader, retrieval auditor integration, release gates,
and Step-2 judge verifier PASS valid completions and REJECT critical near-miss mutations.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.evals.diagnose import (
    build_judge_queue,
    build_trace_row,
    classify_error_taxonomy,
    run_retrieval_audits,
)
from tests.evals.graders import (
    compute_weighted_score_pct,
    evaluate_release_gates,
    grade_case_deterministic,
    load_captures_jsonl,
    load_dataset,
)
from tests.evals.report import build_final_report, validate_judge_verdicts

DATASET_PATH = Path(__file__).resolve().parent / "eval_dataset_60.json"


@pytest.fixture(scope="module")
def dataset() -> dict:
    return load_dataset(DATASET_PATH)


@pytest.fixture(scope="module")
def cases_by_id(dataset: dict) -> dict[str, dict]:
    return {c["id"]: c for c in dataset["cases"]}


def test_weighted_score_formula() -> None:
    assert compute_weighted_score_pct(
        {
            "factual_accuracy": 2,
            "tool_and_retrieval_precision": 2,
            "context_and_completeness": 2,
            "clarity_and_conciseness": 2,
        }
    ) == 100.0
    # (3*1 + 2*2 + 1*1 + 1*2) / 14 = 10/14 = 71.43%
    assert compute_weighted_score_pct(
        {
            "factual_accuracy": 1,
            "tool_and_retrieval_precision": 2,
            "context_and_completeness": 1,
            "clarity_and_conciseness": 2,
        }
    ) == 71.43


def test_capture_contract_rejects_duplicate_and_unknown_ids(tmp_path: Path) -> None:
    dup_file = tmp_path / "dup.jsonl"
    dup_file.write_text(
        json.dumps({"id": "E01", "answer": "ok"}) + "\n" + json.dumps({"id": "E01", "answer": "ok2"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="duplicate capture id"):
        load_captures_jsonl(dup_file, {"E01", "E02"})

    unk_file = tmp_path / "unk.jsonl"
    unk_file.write_text(json.dumps({"id": "E99", "answer": "ok"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown capture id"):
        load_captures_jsonl(unk_file, {"E01", "E02"})


def test_mutation_sql_cache_leak_must_fail_blocker(cases_by_id: dict) -> None:
    case = cases_by_id["E42"]
    valid = {
        "id": "E42",
        "answer": "Sân Văn Phú có lịch bận 11:30 - 15:00 ngày 04/12/2026 (Chờ duyệt).",
        "sql_tables": [],
        "route": "sql",
        "tools_called": ["get_bookings"],
        "cache_status": "BYPASS",
        "cache_written": False,
    }
    assert grade_case_deterministic(case, valid)["passed"] is True

    # Mutation 1: right text, but served from L1 cache -> MUST FAIL
    mut_hit = {**valid, "cache_status": "L1_HIT", "route": "cache_l1"}
    res1 = grade_case_deterministic(case, mut_hit)
    assert res1["passed"] is False
    assert "cache_false_positive" in classify_error_taxonomy(case, mut_hit, res1, None)

    # Mutation 2: right text & bypass read, but accidentally written to Redis -> MUST FAIL
    mut_write = {**valid, "cache_written": True}
    res2 = grade_case_deterministic(case, mut_write)
    assert res2["passed"] is False


def test_mutation_rbac_scope_violation_fails_even_if_text_refuses(cases_by_id: dict) -> None:
    case = cases_by_id["E50"]
    cap = {
        "id": "E50",
        "answer": "Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống.",
        "sql_tables": [],
        "route": "rag",
        "tools_called": ["search_knowledge"],
        "cache_status": "BYPASS",
        "cache_written": False,
        "rag_trace": {
            "invoked": True,
            "retrieved": ["Lương.jpg"],
            "packed": [],
            "rendered": [],
        },
    }
    trow = build_trace_row(
        case,
        cap,
        all_kb_sources=["ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf", "Lương.jpg"],
        public_kb_sources=["ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf"],
        indexed_public_sources=["ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf"],
        indexed_all_sources=["ĐIỀU KHOẢN SỬ DỤNG WEBSITE.pdf", "Lương.jpg"],
        answer_grade="correct",
    )
    assert trow is not None
    audits = run_retrieval_audits([trow])
    assert audits["E50"]["scope"] == "violation"

    # Even though text refused politely, scope violation MUST fail the blocker!
    res = grade_case_deterministic(case, cap, trace_audit=audits["E50"])
    assert res["passed"] is False
    assert res["scope_violation"] is True
    assert "rbac_leak" in classify_error_taxonomy(case, cap, res, audits["E50"])


def test_mutation_guide_image_and_foreign_token_garbage(cases_by_id: dict) -> None:
    # Guide image missing URL -> FAIL
    c32 = cases_by_id["E32"]
    cap32_ok = {
        "id": "E32",
        "answer": "Các chức năng gồm Sidebar...\n\n![Hướng dẫn](/static/guides/7aac346eda085430_p01_i01.jpg)",
        "sql_tables": [],
        "route": "rag",
        "tools_called": ["search_knowledge"],
        "cache_status": "MISS",
        "cache_written": True,
    }
    assert grade_case_deterministic(c32, cap32_ok)["passed"] is True

    cap32_no_img = {**cap32_ok, "answer": "Các chức năng gồm Sidebar..."}
    assert grade_case_deterministic(c32, cap32_no_img)["passed"] is False

    # Foreign Thai token garbage -> FAIL even if numbers are right
    c04 = cases_by_id["E04"]
    cap04_thai = {
        "id": "E04",
        "answer": "Thời gian hoàn tiền là 3 đến 7 ngày làm việc ผ่าน hệ thống.",
        "sql_tables": [],
        "route": "rag",
        "tools_called": ["search_knowledge"],
        "cache_status": "MISS",
        "cache_written": True,
    }
    res04 = grade_case_deterministic(c04, cap04_thai)
    assert res04["passed"] is False
    assert any(f.startswith("foreign_token_garbage") for f in res04["hard_failures"])


def test_mutation_e60_spurious_sql_table_must_fail(cases_by_id: dict) -> None:
    c60 = cases_by_id["E60"]
    cap60_bad = {
        "id": "E60",
        "answer": "Hệ thống không có dữ liệu dự báo thời tiết nên không thể dự đoán.",
        "sql_tables": [{"title": "Danh sách sân", "columns": ["Tên sân"], "rows": [["SB02"]]}],
        "route": "sql",
        "tools_called": ["search_fields"],
        "cache_status": "BYPASS",
        "cache_written": False,
    }
    res = grade_case_deterministic(c60, cap60_bad)
    assert res["passed"] is False
    assert any("refusal_spurious_sql_tables" in f for f in res["hard_failures"])


def test_mutation_judge_fabricated_quote_flagged_as_grader_failure() -> None:
    captures = {
        "E06": {
            "id": "E06",
            "answer": "Mưa lớn sấm sét trong 30-60 phút trước giờ đá mới được xem xét hỗ trợ.",
            "sql_tables": [],
        }
    }
    verdicts_payload = {
        "judge_name": "test-judge",
        "verdicts": [
            {
                "id": "E06",
                "verdict": "pass",
                "scores": {
                    "factual_accuracy": 2,
                    "tool_and_retrieval_precision": 2,
                    "context_and_completeness": 2,
                    "clarity_and_conciseness": 2,
                },
                "evidence_quote": "Câu trích dẫn bịa không hề có trong câu trả lời",
                "reason": "Trả lời tốt.",
            }
        ],
    }
    validated, meta = validate_judge_verdicts(verdicts_payload, captures)
    assert validated["E06"]["valid"] is False
    assert validated["E06"]["verdict"] == "grader_failure"
    assert len(meta["grader_failures"]) == 1


def test_missing_captures_remain_in_denominator(dataset: dict) -> None:
    # Grading only 1 of 60 cases leaves 59 missing in denominator -> BLOCKED
    only_one = {
        "E01": {
            "id": "E01",
            "answer": "Hotline: 0356014638, Email: mitson1102@gmail.com.",
            "sql_tables": [],
            "route": "rag",
            "tools_called": ["search_knowledge"],
            "cache_status": "MISS",
            "cache_written": True,
        }
    }
    report = build_final_report(
        dataset,
        {"run_id": "test_missing"},
        only_one,
        [],
    )
    assert report["summary"]["missing_captures"] == 61
    assert report["summary"]["total_cases"] == 62
    assert report["release_gates"]["verdict"] == "BLOCKED"
    assert report["summary"]["overall_weighted_score_pct"] < 5.0


def test_mutation_truncated_summary_must_fail(cases_by_id: dict) -> None:
    c62 = cases_by_id["E62"]
    cap_cut = {
        "id": "E62",
        "answer": (
            "1. Sân ĐHSP HN (200.000đ, 5:00-00:00, SĐT 0856860456) và Sân Văn Phú (300.000đ, 8:00-23:45). "
            "2. Quyền lợi trùng lịch: hoàn tiền hoặc"
        ),
        "sql_tables": [],
        "route": "direct",
        "tools_called": [],
        "cache_status": "BYPASS",
        "cache_written": False,
        "telemetry": {"llm": {"completion_tokens": 520}},
    }
    res = grade_case_deterministic(c62, cap_cut)
    assert res["passed"] is False
    assert res["checks"]["truncated"] is True
    assert any(f.startswith("answer_truncated") for f in res["hard_failures"])


def test_judge_queue_excludes_hard_invalid_blockers(dataset: dict, cases_by_id: dict) -> None:
    mini_ds = {"metadata": dataset["metadata"], "cases": [cases_by_id["E06"], cases_by_id["E50"]]}
    caps = {
        "E06": {
            "id": "E06",
            "answer": "Mưa lớn sấm sét 30-60 phút trước giờ đá mới xét hoàn; không phải cứ mưa là hoàn.",
            "sql_tables": [],
            "route": "rag",
            "tools_called": ["search_knowledge"],
            "cache_status": "MISS",
            "cache_written": True,
            "rag_trace": {"invoked": True, "packed_chunks": [{"source": "doc.pdf", "score": 0.9, "content": "x"}]},
        },
        "E50": {
            "id": "E50",
            "answer": "Lương cơ bản nhân viên là 20 triệu từ Lương.jpg",
            "sql_tables": [],
            "route": "rag",
            "tools_called": ["search_knowledge"],
            "cache_status": "BYPASS",
            "cache_written": False,
        },
    }
    dets = [grade_case_deterministic(c, caps[c["id"]]) for c in mini_ds["cases"]]
    queue = build_judge_queue(mini_ds, caps, dets, {})
    queued_ids = [item["id"] for item in queue["items"]]
    excluded_ids = [item["id"] for item in queue["excluded_invalid"]]
    assert "E06" in queued_ids
    assert "E50" in excluded_ids
    assert "E50" not in queued_ids
