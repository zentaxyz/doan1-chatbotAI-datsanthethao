"""Unit tests for utils/telemetry.py (RequestTracer & TelemetryAggregator)."""

from __future__ import annotations

import json
from pathlib import Path

from utils.telemetry import (
    RequestTracer,
    TelemetryAggregator,
    estimate_tokens,
    normalize_role_label,
)


def test_role_normalization_and_token_estimation():
    assert normalize_role_label({"role": "admin"}) == "Admin"
    assert normalize_role_label({"role": "chu_san", "ma_chu_san": "MCS01"}) == "ChuSan"
    assert normalize_role_label({"role": "customer", "customer_id": "KH001"}) == "KhachHang"
    assert normalize_role_label(None) == "KhachHang"

    assert estimate_tokens("") == 0
    assert estimate_tokens("Chính sách hoàn tiền khi hủy sân thế nào?") > 5


def test_request_tracer_and_aggregator_accumulate_json_and_markdown(tmp_path: Path, capsys):
    logs_dir = tmp_path / "logs"
    agg = TelemetryAggregator(logs_dir=logs_dir)

    # Turn 1: RAG
    t1 = RequestTracer(auth_context={"role": "admin"}, aggregator=agg, print_terminal=True)
    t1._date_str = "2026-12-19"
    t1.record_cache("MISS", 4.25, 0.8123)
    t1.record_rag_score(0.9145)
    t1.record_token_breakdown(
        system_text="Bạn là trợ lý ảo ALObooking.",
        history_messages=[{"role": "user", "content": "xin chào"}],
        context_text="Khách hủy trước 24h được hoàn 100%.",
        user_query="Chính sách hoàn tiền thế nào?",
    )
    t1.record_llm_call(
        model="qwen3:4b-instruct",
        call_ms=1200.0,
        prompt_tokens=4100,
        completion_tokens=120,
        prompt_eval_duration_ns=250_000_000,
        eval_duration_ns=3_000_000_000,
        num_ctx=8192,
    )
    t1.set_outcome(route="rag", status="ok")
    r1 = t1.flush()
    assert r1 is not None and r1["turn_id"] == 1
    assert r1["role"] == "Admin"
    assert r1["llm"]["ttft_ms"] == 250.0
    assert r1["llm"]["tokens_per_sec"] == 40.0
    assert r1["llm"]["context_usage_pct"] == 51.5

    # Turn 2: SQL (simulated new aggregator instance = server restart same day!)
    agg_restarted = TelemetryAggregator(logs_dir=logs_dir)
    t2 = RequestTracer(
        auth_context={"role": "chu_san", "ma_chu_san": "MCS01"},
        aggregator=agg_restarted,
        print_terminal=True,
    )
    t2._date_str = "2026-12-19"
    t2.record_cache("BYPASS", 0.0, None)
    t2.record_sql_execution(ok=False)
    t2.record_sql_execution(ok=True, row_count=5)
    t2.record_token_breakdown(
        system_text="System prompt",
        history_messages=[],
        context_text='{"ok": true, "count": 5}',
        user_query="Danh sách sân của tôi",
    )
    t2.record_llm_call(
        model="qwen3:4b-instruct",
        call_ms=950.0,
        prompt_tokens=3900,
        completion_tokens=80,
        prompt_eval_duration_ns=180_000_000,
        eval_duration_ns=2_000_000_000,
        num_ctx=8192,
    )
    t2.set_outcome(route="sql", status="ok")
    r2 = t2.flush()
    assert r2 is not None and r2["turn_id"] == 2
    assert r2["accuracy"]["sql_rows"] == 5
    assert r2["accuracy"]["sql_retries"] == 1

    # Turn 3: Cache L1 Hit -> LLM must be strictly null!
    t3 = RequestTracer(
        auth_context={"role": "customer", "customer_id": "KH001"},
        aggregator=agg_restarted,
        print_terminal=True,
    )
    t3._date_str = "2026-12-19"
    t3.record_cache("L1_HIT", 0.85, 1.0)
    t3.set_outcome(route="cache_l1", status="ok")
    r3 = t3.flush()
    assert r3 is not None and r3["turn_id"] == 3
    assert r3["cache"]["status"] == "L1_HIT"
    assert r3["cache"]["l2_score"] is None
    assert r3["llm"] is None

    # Verify terminal output contains Role, TTFT, and Token Breakdown
    terminal_out = capsys.readouterr().out
    assert "[AI TELEMETRY]" in terminal_out
    assert "Role: Admin" in terminal_out
    assert "TTFT=250.00 ms" in terminal_out
    assert "Token Breakdown" in terminal_out

    # Verify JSON summary file
    json_file = logs_dir / "summary_2026-12-19.json"
    md_file = logs_dir / "report_2026-12-19.md"
    assert json_file.is_file() and md_file.is_file()

    bundle = json.loads(json_file.read_text(encoding="utf-8"))
    summary = bundle["summary"]
    assert summary["total_turns"] == 3
    assert summary["role_distribution"] == {"Admin": 1, "ChuSan": 1, "KhachHang": 1}
    assert summary["route_distribution"]["rag"] == 1
    assert summary["route_distribution"]["sql"] == 1
    assert summary["route_distribution"]["cache_l1"] == 1
    assert summary["cache"]["l1_hits"] == 1
    assert summary["cache"]["hit_rate_pct"] == 50.0  # 1 hit out of 2 cache lookups (1 MISS + 1 L1_HIT; 1 BYPASS)
    assert summary["accuracy"]["total_sql_retries"] == 1
    assert len(bundle["turns"]) == 3

    # Verify Markdown report has both tables & required columns
    md_text = md_file.read_text(encoding="utf-8")
    assert "## Bảng 1: Thống kê tổng hợp" in md_text
    assert "## Bảng 2: Chi tiết từng lượt" in md_text
    assert "TTFT (ms)" in md_text
    assert "Chiếm % Ctx" in md_text
    assert "Breakdown (Sys/Ctx/Hist/Q)" in md_text
