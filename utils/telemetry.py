"""End-to-end backend telemetry, latency/token breakdown & daily JSON/Markdown reporting.

Design Guarantees
-----------------
1. Backend & Terminal ONLY: prints to Uvicorn terminal and writes under ``logs/``;
   never exposes telemetry payloads to the web frontend.
2. Fail-safe: every calculation, terminal print, and file write is wrapped in
   ``try/except`` so telemetry errors never crash or block ``/api/chat``.
3. Zero SQLite contention: writes strictly to ``logs/summary_YYYY-MM-DD.json``
   and ``logs/report_YYYY-MM-DD.md`` (never touches ``quanlydatsan.db``).
"""

from __future__ import annotations

import atexit
import contextvars
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LOGS_DIR = PROJECT_ROOT / "logs"

try:
    _VN_TZ: tzinfo = ZoneInfo("Asia/Ho_Chi_Minh")
except ZoneInfoNotFoundError:
    _VN_TZ = timezone(timedelta(hours=7))

try:
    import tiktoken as _tiktoken  # type: ignore[import-not-found]

    _TIKTOKEN_ENC = _tiktoken.get_encoding("cl100k_base")
except Exception:
    _TIKTOKEN_ENC = None

_WORD_RE = re.compile(r"\w+", re.UNICODE)
_NON_SPACE_SYMBOL_RE = re.compile(r"[^\w\s]", re.UNICODE)

_CURRENT_TRACER: contextvars.ContextVar[RequestTracer | None] = contextvars.ContextVar(
    "current_request_tracer", default=None
)

VALID_ROUTES = ("cache_l1", "cache_l2", "rag", "sql", "hybrid", "direct")
VALID_ROLE_LABELS = ("Admin", "ChuSan", "KhachHang")


def estimate_tokens(text: str | None) -> int:
    """Estimate token count for Vietnamese + JSON/HTML text before calling Ollama.

    Uses ``tiktoken`` (``cl100k_base``) when installed, falling back to a calibrated
    lightweight Vietnamese syllable + punctuation/symbol estimator.
    """
    if not text:
        return 0
    if _TIKTOKEN_ENC is not None:
        try:
            return len(_TIKTOKEN_ENC.encode(text))
        except Exception:
            pass
    words = len(_WORD_RE.findall(text))
    symbols = len(_NON_SPACE_SYMBOL_RE.findall(text))
    estimated = round(words * 1.08 + symbols * 0.33)
    return max(1, estimated) if text.strip() else 0


def normalize_role_label(auth_context: dict[str, Any] | None) -> str:
    """Map internal ``auth_context`` to canonical ``Admin`` / ``ChuSan`` / ``KhachHang``."""
    if not isinstance(auth_context, dict):
        return "KhachHang"
    raw_role = str(auth_context.get("role") or "").strip().lower()
    if raw_role == "admin":
        return "Admin"
    if raw_role in {"chu_san", "owner"}:
        return "ChuSan"
    return "KhachHang"


def get_current_tracer() -> RequestTracer | None:
    return _CURRENT_TRACER.get()


@contextmanager
def bind_tracer(tracer: RequestTracer) -> Iterator[RequestTracer]:
    """Bind ``tracer`` to the current async/thread context."""
    token = _CURRENT_TRACER.set(tracer)
    try:
        yield tracer
    finally:
        _CURRENT_TRACER.reset(token)


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    weight = rank - low
    val = ordered[low] * (1.0 - weight) + ordered[high] * weight
    return round(val, 2)


def _avg(values: list[float | int], digits: int = 2) -> float | None:
    if not values:
        return None
    return round(sum(values) / len(values), digits)


def _fmt_num(val: float | int | None, digits: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    if isinstance(val, int) or digits == 0:
        return f"{int(round(val))}{suffix}"
    return f"{float(val):.{digits}f}{suffix}"


def _fmt_query(text: str | None, max_len: int = 35) -> str:
    if not text:
        return "—"
    cleaned = " ".join(str(text).replace("|", " ").split())
    if not cleaned:
        return "—"
    return cleaned if len(cleaned) <= max_len else f"{cleaned[: max_len - 1]}…"


class TelemetryAggregator:
    """Thread-safe daily telemetry persistence with O(1) buffered JSONL + periodic JSON/MD flush."""

    def __init__(
        self,
        logs_dir: str | Path | None = None,
        *,
        flush_interval_s: float | None = None,
    ) -> None:
        self._explicit_logs_dir = Path(logs_dir) if logs_dir is not None else None
        if flush_interval_s is not None:
            self._flush_interval_s = max(0.0, float(flush_interval_s))
        elif logs_dir is not None:
            # Explicit logs_dir (e.g., unit tests) flushes immediately by default
            self._flush_interval_s = 0.0
        else:
            raw_iv = os.getenv("TELEMETRY_FLUSH_INTERVAL_S", "3.0").strip()
            try:
                self._flush_interval_s = max(0.0, float(raw_iv))
            except ValueError:
                self._flush_interval_s = 3.0

        self._lock = threading.Lock()
        self._daily_turns: dict[tuple[Path | None, str], list[dict[str, Any]]] = {}
        self._dirty_keys: set[tuple[Path, str]] = set()
        self._flush_timer: threading.Timer | None = None

    def _resolve_logs_dir(self) -> Path | None:
        if self._explicit_logs_dir is not None:
            return self._explicit_logs_dir
        env_dir = os.getenv("TELEMETRY_LOGS_DIR", "").strip()
        if env_dir:
            return Path(env_dir)
        # Avoid polluting production logs/ with synthetic unit-test mocks unless forced
        if (
            "PYTEST_CURRENT_TEST" in os.environ
            and os.getenv("TELEMETRY_FORCE_WRITE") != "1"
        ):
            return None
        return DEFAULT_LOGS_DIR

    def _load_day_turns_unlocked(
        self, logs_dir: Path | None, day: str
    ) -> list[dict[str, Any]]:
        key = (logs_dir, day)
        cached = self._daily_turns.get(key)
        if cached is not None:
            return cached

        turns: list[dict[str, Any]] = []
        if logs_dir is not None:
            json_path = logs_dir / f"summary_{day}.json"
            if json_path.is_file():
                try:
                    existing = json.loads(json_path.read_text(encoding="utf-8"))
                    if isinstance(existing, dict) and isinstance(
                        existing.get("turns"), list
                    ):
                        turns = [t for t in existing["turns"] if isinstance(t, dict)]
                except Exception as exc:
                    logger.warning(
                        "Could not read existing telemetry summary %s: %s",
                        json_path,
                        exc,
                    )

            # Merge any buffered JSONL entries newer than summary_*.json
            jsonl_path = logs_dir / f"turns_{day}.jsonl"
            if jsonl_path.is_file():
                seen_ids = {int(t.get("turn_id", 0)) for t in turns}
                try:
                    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
                        line = raw_line.strip()
                        if not line:
                            continue
                        obj = json.loads(line)
                        if isinstance(obj, dict) and int(obj.get("turn_id", 0)) not in seen_ids:
                            turns.append(obj)
                            seen_ids.add(int(obj.get("turn_id", 0)))
                except Exception as exc:
                    logger.warning("Could not read JSONL buffer %s: %s", jsonl_path, exc)

        self._daily_turns[key] = turns
        return turns

    def _schedule_flush_unlocked(self) -> None:
        if self._flush_timer is not None and self._flush_timer.is_alive():
            return
        timer = threading.Timer(self._flush_interval_s, self.flush_reports)
        timer.daemon = True
        timer.start()
        self._flush_timer = timer

    def _write_summary_files(
        self, logs_dir: Path, day: str, turns: list[dict[str, Any]]
    ) -> None:
        try:
            logs_dir.mkdir(parents=True, exist_ok=True)
            summary = self.compute_summary(turns, date_str=day)
            bundle = {"summary": summary, "turns": turns}

            json_path = logs_dir / f"summary_{day}.json"
            tmp_json = logs_dir / f".summary_{day}.json.tmp"
            tmp_json.write_text(
                json.dumps(bundle, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp_json.replace(json_path)

            md_path = logs_dir / f"report_{day}.md"
            md_content = self.render_markdown_report(summary, turns)
            tmp_md = logs_dir / f".report_{day}.md.tmp"
            tmp_md.write_text(md_content, encoding="utf-8")
            tmp_md.replace(md_path)
        except Exception as exc:
            logger.warning(
                "Failed to write telemetry log files in %s: %s", logs_dir, exc
            )

    def flush_reports(self) -> None:
        """Flush all dirty daily ``summary_*.json`` & ``report_*.md`` snapshots to disk."""
        snapshots: list[tuple[Path, str, list[dict[str, Any]]]] = []
        with self._lock:
            self._flush_timer = None
            dirty = list(self._dirty_keys)
            self._dirty_keys.clear()
            for logs_dir, day in dirty:
                turns = list(self._daily_turns.get((logs_dir, day), ()))
                snapshots.append((logs_dir, day, turns))

        for logs_dir, day, turns in snapshots:
            self._write_summary_files(logs_dir, day, turns)

    def record_turn(
        self,
        turn_payload: dict[str, Any],
        *,
        print_terminal: bool = True,
        date_str: str | None = None,
    ) -> dict[str, Any]:
        """Append turn to O(1) JSONL buffer and schedule/write daily JSON & Markdown reports."""
        day = date_str or datetime.now(_VN_TZ).strftime("%Y-%m-%d")
        logs_dir = self._resolve_logs_dir()

        immediate_snapshot: list[dict[str, Any]] | None = None
        with self._lock:
            turns = self._load_day_turns_unlocked(logs_dir, day)
            next_turn_id = max((int(t.get("turn_id", 0)) for t in turns), default=0) + 1
            record = dict(turn_payload)
            record["turn_id"] = next_turn_id
            turns.append(record)

            if logs_dir is not None:
                try:
                    logs_dir.mkdir(parents=True, exist_ok=True)
                    jsonl_path = logs_dir / f"turns_{day}.jsonl"
                    with jsonl_path.open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                except Exception as exc:
                    logger.warning("Failed to append telemetry JSONL in %s: %s", logs_dir, exc)

                if self._flush_interval_s <= 0.0:
                    immediate_snapshot = list(turns)
                else:
                    self._dirty_keys.add((logs_dir, day))
                    self._schedule_flush_unlocked()

        if immediate_snapshot is not None and logs_dir is not None:
            self._write_summary_files(logs_dir, day, immediate_snapshot)

        # Print terminal box OUTSIDE the mutex so concurrent Warm requests never block each other
        if print_terminal and (
            logs_dir is not None or os.getenv("TELEMETRY_PRINT_IN_TESTS") == "1"
        ):
            try:
                print(self.format_terminal_box(record), flush=True)
            except Exception as exc:
                logger.warning("Failed to print telemetry box: %s", exc)

        return record

    @staticmethod
    def compute_summary(
        turns: list[dict[str, Any]], *, date_str: str
    ) -> dict[str, Any]:
        total = len(turns)
        ok_count = sum(1 for t in turns if t.get("status") == "ok")
        err_count = total - ok_count

        role_dist = {r: 0 for r in VALID_ROLE_LABELS}
        route_dist = {rt: 0 for rt in VALID_ROUTES}

        l1_hits = l2_hits = misses = bypasses = 0
        cache_ms_vals: list[float] = []
        total_ms_vals: list[float] = []
        non_cache_total_ms_vals: list[float] = []
        pipeline_ms_vals: list[float] = []
        ttft_vals: list[float] = []
        llm_ms_vals: list[float] = []
        tps_vals: list[float] = []
        rag_scores: list[float] = []
        total_sql_rows = 0
        total_sql_retries = 0

        prompt_toks: list[int] = []
        comp_toks: list[int] = []
        tot_toks: list[int] = []
        ctx_pcts: list[float] = []
        sys_toks: list[int] = []
        hist_toks: list[int] = []
        ctx_toks: list[int] = []
        query_toks: list[int] = []

        for t in turns:
            role = str(t.get("role") or "KhachHang")
            role_dist[role] = role_dist.get(role, 0) + 1

            route = str(t.get("route") or "direct")
            route_dist[route] = route_dist.get(route, 0) + 1

            if isinstance(t.get("total_ms"), (int, float)):
                t_ms = float(t["total_ms"])
                total_ms_vals.append(t_ms)
                if route not in {"cache_l1", "cache_l2"}:
                    non_cache_total_ms_vals.append(t_ms)

            if isinstance(t.get("pipeline_ms"), (int, float)):
                pipeline_ms_vals.append(float(t["pipeline_ms"]))

            c_obj = t.get("cache") or {}
            c_status = str(c_obj.get("status") or "BYPASS")
            if c_status == "L1_HIT":
                l1_hits += 1
            elif c_status == "L2_HIT":
                l2_hits += 1
            elif c_status == "MISS":
                misses += 1
            else:
                bypasses += 1
            if c_status != "BYPASS" and isinstance(c_obj.get("cache_ms"), (int, float)):
                cache_ms_vals.append(float(c_obj["cache_ms"]))

            acc = t.get("accuracy") or {}
            if isinstance(acc.get("rag_top1_score"), (int, float)):
                rag_scores.append(float(acc["rag_top1_score"]))
            if isinstance(acc.get("sql_rows"), int):
                total_sql_rows += int(acc["sql_rows"])
            if isinstance(acc.get("sql_retries"), int):
                total_sql_retries += int(acc["sql_retries"])

            llm = t.get("llm")
            if isinstance(llm, dict):
                if isinstance(llm.get("ttft_ms"), (int, float)):
                    ttft_vals.append(float(llm["ttft_ms"]))
                if isinstance(llm.get("llm_ms"), (int, float)):
                    llm_ms_vals.append(float(llm["llm_ms"]))
                if isinstance(llm.get("tokens_per_sec"), (int, float)):
                    tps_vals.append(float(llm["tokens_per_sec"]))
                if isinstance(llm.get("prompt_tokens"), int):
                    prompt_toks.append(int(llm["prompt_tokens"]))
                if isinstance(llm.get("completion_tokens"), int):
                    comp_toks.append(int(llm["completion_tokens"]))
                if isinstance(llm.get("total_tokens"), int):
                    tot_toks.append(int(llm["total_tokens"]))
                if isinstance(llm.get("context_usage_pct"), (int, float)):
                    ctx_pcts.append(float(llm["context_usage_pct"]))

                bd = llm.get("token_breakdown")
                if isinstance(bd, dict):
                    if isinstance(bd.get("system_tokens"), int):
                        sys_toks.append(int(bd["system_tokens"]))
                    if isinstance(bd.get("history_tokens"), int):
                        hist_toks.append(int(bd["history_tokens"]))
                    if isinstance(bd.get("context_tokens"), int):
                        ctx_toks.append(int(bd["context_tokens"]))
                    if isinstance(bd.get("user_query_tokens"), int):
                        query_toks.append(int(bd["user_query_tokens"]))

        cache_lookups = l1_hits + l2_hits + misses
        cache_hits = l1_hits + l2_hits
        hit_rate_pct = (
            round((cache_hits / cache_lookups) * 100.0, 1) if cache_lookups else 0.0
        )
        miss_rate_pct = (
            round((misses / cache_lookups) * 100.0, 1) if cache_lookups else 0.0
        )

        return {
            "date": date_str,
            "total_turns": total,
            "ok_turns": ok_count,
            "error_turns": err_count,
            "ok_rate_pct": round((ok_count / total) * 100.0, 1) if total else 0.0,
            "error_rate_pct": round((err_count / total) * 100.0, 1) if total else 0.0,
            "role_distribution": role_dist,
            "route_distribution": route_dist,
            "cache": {
                "l1_hits": l1_hits,
                "l2_hits": l2_hits,
                "misses": misses,
                "bypasses": bypasses,
                "hit_rate_pct": hit_rate_pct,
                "miss_rate_pct": miss_rate_pct,
                "avg_cache_ms": _avg(cache_ms_vals, 2) or 0.0,
            },
            "latency_ms": {
                "avg_total_ms": _avg(total_ms_vals, 2) or 0.0,
                "avg_total_non_cache_ms": _avg(non_cache_total_ms_vals, 2),
                "p95_total_ms": _percentile(total_ms_vals, 95.0),
                "max_total_ms": round(max(total_ms_vals), 2) if total_ms_vals else 0.0,
                "avg_pipeline_ms": _avg(pipeline_ms_vals, 2),
                "avg_ttft_ms": _avg(ttft_vals, 2),
                "avg_llm_ms": _avg(llm_ms_vals, 2),
                "llm_turns": len(llm_ms_vals),
            },
            "accuracy": {
                "avg_rag_top1_score": _avg(rag_scores, 4),
                "total_sql_rows": total_sql_rows,
                "total_sql_retries": total_sql_retries,
            },
            "tokens": {
                "avg_prompt_tokens": _avg(prompt_toks, 1),
                "avg_completion_tokens": _avg(comp_toks, 1),
                "avg_total_tokens": _avg(tot_toks, 1),
                "avg_context_usage_pct": _avg(ctx_pcts, 1),
                "avg_tokens_per_sec": _avg(tps_vals, 2),
                "avg_token_breakdown": {
                    "system_tokens": _avg(sys_toks, 1),
                    "history_tokens": _avg(hist_toks, 1),
                    "context_tokens": _avg(ctx_toks, 1),
                    "user_query_tokens": _avg(query_toks, 1),
                },
            },
        }

    @staticmethod
    def format_terminal_box(turn: dict[str, Any]) -> str:
        c = turn.get("cache") or {}
        acc = turn.get("accuracy") or {}
        llm = turn.get("llm")

        l2_str = (
            f"{c['l2_score']:.4f}"
            if isinstance(c.get("l2_score"), (int, float))
            else "null"
        )
        rag_str = (
            f"{acc['rag_top1_score']:.4f}"
            if isinstance(acc.get("rag_top1_score"), (int, float))
            else "null"
        )
        sql_rows_str = (
            str(acc["sql_rows"]) if acc.get("sql_rows") is not None else "null"
        )
        sql_ret_str = str(acc.get("sql_retries", 0))

        if isinstance(llm, dict):
            llm_line = (
                f"model={llm.get('model')} | TTFT={_fmt_num(llm.get('ttft_ms'), 2, ' ms')} | "
                f"LLM={_fmt_num(llm.get('llm_ms'), 2, ' ms')} | "
                f"Speed={_fmt_num(llm.get('tokens_per_sec'), 2, ' tok/s')}"
            )
            bd = llm.get("token_breakdown") or {}
            tok_line = (
                f"In={_fmt_num(llm.get('prompt_tokens'), 0)} / "
                f"Out={_fmt_num(llm.get('completion_tokens'), 0)} / "
                f"Tot={_fmt_num(llm.get('total_tokens'), 0)} "
                f"({_fmt_num(llm.get('context_usage_pct'), 1, '% ctx')}) | "
                f"sys={_fmt_num(bd.get('system_tokens'), 0)} | "
                f"ctx={_fmt_num(bd.get('context_tokens'), 0)} | "
                f"hist={_fmt_num(bd.get('history_tokens'), 0)} | "
                f"query={_fmt_num(bd.get('user_query_tokens'), 0)}"
            )
        else:
            llm_line = "null (Served from Cache)"
            tok_line = "null (Served from Cache)"

        border = "─" * 86
        lines = [
            f"┌{border}┐",
            (
                f"│ [AI TELEMETRY] Turn #{turn.get('turn_id')} @ {turn.get('timestamp')}  |  "
                f"Role: {turn.get('role')}  |  Route: {turn.get('route')}  |  "
                f"Status: {turn.get('status')}  |  Total: {_fmt_num(turn.get('total_ms'), 2, ' ms')}"
            ),
            (
                f"│ • Cache           : {c.get('status')} | "
                f"cache_ms={_fmt_num(c.get('cache_ms'), 2, ' ms')} | l2_score={l2_str}"
            ),
            (
                f"│ • Accuracy        : rag_top1_score={rag_str} | "
                f"sql_rows={sql_rows_str} | sql_retries={sql_ret_str}"
            ),
            f"│ • LLM             : {llm_line}",
            f"│ • Token Breakdown : {tok_line}",
            f"└{border}┘",
        ]
        return "\n".join(lines)

    @staticmethod
    def render_markdown_report(
        summary: dict[str, Any], turns: list[dict[str, Any]]
    ) -> str:
        c = summary.get("cache") or {}
        lat = summary.get("latency_ms") or {}
        acc = summary.get("accuracy") or {}
        tok = summary.get("tokens") or {}
        bd_avg = tok.get("avg_token_breakdown") or {}
        roles = summary.get("role_distribution") or {}
        routes = summary.get("route_distribution") or {}

        role_str = ", ".join(f"`{k}`: {v}" for k, v in roles.items())
        route_str = ", ".join(f"`{k}`: {v}" for k, v in routes.items())
        bd_avg_str = (
            f"Sys={_fmt_num(bd_avg.get('system_tokens'), 1)} / "
            f"Ctx={_fmt_num(bd_avg.get('context_tokens'), 1)} / "
            f"Hist={_fmt_num(bd_avg.get('history_tokens'), 1)} / "
            f"Q={_fmt_num(bd_avg.get('user_query_tokens'), 1)}"
        )
        llm_turns = lat.get("llm_turns", 0)

        lines: list[str] = [
            f"# Báo cáo Telemetry AI Chatbot — `{summary.get('date')}`",
            "",
            "## Bảng 1: Thống kê tổng hợp",
            "",
            "| Nhóm chỉ số | Chỉ tiêu | Giá trị |",
            "|---|---|---|",
            f"| **Lượt gọi** | Tổng số lượt (`ok` / `error`) | **{summary.get('total_turns', 0)}** (`{summary.get('ok_turns', 0)}` OK — {summary.get('ok_rate_pct', 0)}% / `{summary.get('error_turns', 0)}` Error — {summary.get('error_rate_pct', 0)}%) |",
            f"| **Phân bố** | Theo `Role` | {role_str} |",
            f"| **Phân bố** | Theo `Route` | {route_str} |",
            f"| **Cache** | Hit / Miss / Bypass | L1={c.get('l1_hits', 0)}, L2={c.get('l2_hits', 0)}, Miss={c.get('misses', 0)}, Bypass={c.get('bypasses', 0)} (**Hit Rate: {c.get('hit_rate_pct', 0)}%**) |",
            f"| **Cache** | Độ trễ Cache trung bình (`avg_cache_ms`) | {_fmt_num(c.get('avg_cache_ms'), 2, ' ms')} |",
            f"| **Độ trễ** | Avg Total (`All` / `Non-Cache`) | **{_fmt_num(lat.get('avg_total_ms'), 2, ' ms')}** / {_fmt_num(lat.get('avg_total_non_cache_ms'), 2, ' ms')} |",
            f"| **Độ trễ** | Tổng thời gian (`P95` / `Max`) | {_fmt_num(lat.get('p95_total_ms'), 2, ' ms')} / {_fmt_num(lat.get('max_total_ms'), 2, ' ms')} |",
            f"| **Độ trễ** | Pipeline ngoài Cache & LLM (`Avg`) | {_fmt_num(lat.get('avg_pipeline_ms'), 2, ' ms')} |",
            f"| **Độ trễ LLM** | Trung bình `TTFT` / `LLM ms` (n={llm_turns}) | {_fmt_num(lat.get('avg_ttft_ms'), 2, ' ms')} / {_fmt_num(lat.get('avg_llm_ms'), 2, ' ms')} |",
            f"| **Độ chính xác** | Trung bình `rag_top1_score` | {_fmt_num(acc.get('avg_rag_top1_score'), 4)} |",
            f"| **Độ chính xác** | Tổng `sql_rows` / Tổng `sql_retries` | {acc.get('total_sql_rows', 0)} dòng / {acc.get('total_sql_retries', 0)} lỗi |",
            f"| **Tokens** | Trung bình `In` / `Out` / `Total` (n={llm_turns}) | {_fmt_num(tok.get('avg_prompt_tokens'), 1)} / {_fmt_num(tok.get('avg_completion_tokens'), 1)} / {_fmt_num(tok.get('avg_total_tokens'), 1)} |",
            f"| **Tokens** | Trung bình `% num_ctx` & Tốc độ sinh | {_fmt_num(tok.get('avg_context_usage_pct'), 1, '%')} / {_fmt_num(tok.get('avg_tokens_per_sec'), 2, ' tok/s')} |",
            f"| **Token Breakdown** | Trung bình `Sys / Ctx / Hist / Q` | {bd_avg_str} |",
            "",
            "## Bảng 2: Chi tiết từng lượt",
            "",
            "| Turn | Time | Role | Route | Query | Status | Total (ms) | Cache | Pipeline (ms) | L2 Score | RAG Top1 | SQL (Rows/Retry) | TTFT (ms) | LLM (ms) | Tok/s | Tokens (In/Out/Tot) | Chiếm % Ctx | Breakdown (Sys/Ctx/Hist/Q) |",
            "|---:|---|---|---|---|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|",
        ]

        for t in turns:
            tc = t.get("cache") or {}
            ta = t.get("accuracy") or {}
            tl = t.get("llm")

            query_cell = _fmt_query(t.get("query"))
            cache_cell = (
                f"`{tc.get('status')}` ({_fmt_num(tc.get('cache_ms'), 2, 'ms')})"
            )
            pipe_cell = _fmt_num(t.get("pipeline_ms"), 2)
            l2_cell = _fmt_num(tc.get("l2_score"), 4)
            rag_cell = _fmt_num(ta.get("rag_top1_score"), 4)
            sql_cell = (
                f"{ta['sql_rows']} / {ta.get('sql_retries', 0)}"
                if ta.get("sql_rows") is not None or ta.get("sql_retries", 0) > 0
                else "—"
            )

            if isinstance(tl, dict):
                ttft_cell = _fmt_num(tl.get("ttft_ms"), 2)
                calls = tl.get("llm_calls")
                llm_ms_base = _fmt_num(tl.get("llm_ms"), 2)
                llm_ms_cell = (
                    f"{llm_ms_base} ({calls}x)"
                    if isinstance(calls, int) and calls > 0
                    else llm_ms_base
                )
                tps_cell = _fmt_num(tl.get("tokens_per_sec"), 2)
                tok_cell = (
                    f"{_fmt_num(tl.get('prompt_tokens'), 0)}/"
                    f"{_fmt_num(tl.get('completion_tokens'), 0)}/"
                    f"{_fmt_num(tl.get('total_tokens'), 0)}"
                )
                pct_cell = _fmt_num(tl.get("context_usage_pct"), 1, "%")
                tbd = tl.get("token_breakdown") or {}
                bd_cell = (
                    f"{_fmt_num(tbd.get('system_tokens'), 0)}/"
                    f"{_fmt_num(tbd.get('context_tokens'), 0)}/"
                    f"{_fmt_num(tbd.get('history_tokens'), 0)}/"
                    f"{_fmt_num(tbd.get('user_query_tokens'), 0)}"
                )
            else:
                ttft_cell = llm_ms_cell = tps_cell = tok_cell = pct_cell = bd_cell = "—"

            lines.append(
                f"| {t.get('turn_id')} | {t.get('timestamp')} | `{t.get('role')}` | "
                f"`{t.get('route')}` | {query_cell} | `{t.get('status')}` | {_fmt_num(t.get('total_ms'), 2)} | "
                f"{cache_cell} | {pipe_cell} | {l2_cell} | {rag_cell} | {sql_cell} | "
                f"{ttft_cell} | {llm_ms_cell} | {tps_cell} | {tok_cell} | {pct_cell} | {bd_cell} |"
            )

        lines.append("")
        return "\n".join(lines)


_DEFAULT_AGGREGATOR = TelemetryAggregator()
atexit.register(_DEFAULT_AGGREGATOR.flush_reports)


def get_aggregator() -> TelemetryAggregator:
    return _DEFAULT_AGGREGATOR


class RequestTracer:
    """Per-request telemetry collector for a single ``/api/chat`` turn."""

    def __init__(
        self,
        auth_context: dict[str, Any] | None = None,
        *,
        user_query: str = "",
        aggregator: TelemetryAggregator | None = None,
        print_terminal: bool = True,
    ) -> None:
        self._started = time.perf_counter()
        self._now = datetime.now(_VN_TZ)
        self.timestamp = self._now.strftime("%H:%M:%S")
        self._date_str = self._now.strftime("%Y-%m-%d")
        self.role = normalize_role_label(auth_context)
        self.route: str = "direct"
        self.query: str = str(user_query or "").strip()
        self.status: str = "ok"
        self.total_ms: float = 0.0

        # Cache metrics
        self.cache_status: str = "BYPASS"
        self.cache_ms: float = 0.0
        self.l2_score: float | None = None

        # Accuracy metrics
        self.rag_top1_score: float | None = None
        self.sql_rows: int | None = None
        self.sql_retries: int = 0

        # LLM metrics (remained untouched/None when served from Cache)
        self._llm_called = False
        self._llm_calls: int = 0
        self._llm_model: str | None = None
        self._ttft_ms: float | None = None
        self._llm_ms_total: float = 0.0
        self._eval_tokens_for_speed: int = 0
        self._eval_duration_ns_total: int = 0
        self._peak_prompt_tokens: int = 0
        self._total_completion_tokens: int = 0
        self._num_ctx: int = 8192
        self._token_breakdown: dict[str, int] | None = None

        self._aggregator = aggregator or _DEFAULT_AGGREGATOR
        self._print_terminal = print_terminal
        self._flushed = False
        self.flushed_record: dict[str, Any] | None = None

    def record_cache(
        self,
        status: str,
        cache_ms: float,
        l2_score: float | None = None,
    ) -> None:
        try:
            self.cache_status = status
            self.cache_ms = round(max(0.0, float(cache_ms)), 2)
            # Ensure l2_score is null on L1_HIT or BYPASS where L2 never ran
            if status in {"L1_HIT", "BYPASS"} or l2_score is None:
                self.l2_score = None
            else:
                self.l2_score = round(float(l2_score), 4)
        except Exception as exc:
            logger.debug("Telemetry record_cache warning: %s", exc)

    def record_rag_score(self, top1_score: float | None) -> None:
        try:
            if top1_score is None:
                return
            score = round(float(top1_score), 4)
            if self.rag_top1_score is None or score > self.rag_top1_score:
                self.rag_top1_score = score
        except Exception as exc:
            logger.debug("Telemetry record_rag_score warning: %s", exc)

    def record_sql_execution(self, *, ok: bool, row_count: int = 0) -> None:
        try:
            if ok:
                self.sql_rows = (self.sql_rows or 0) + max(0, int(row_count))
            else:
                self.sql_retries += 1
        except Exception as exc:
            logger.debug("Telemetry record_sql_execution warning: %s", exc)

    def record_token_breakdown(
        self,
        *,
        system_text: str,
        history_messages: list[dict[str, Any]] | None,
        context_text: str,
        user_query: str,
    ) -> None:
        try:
            if not self.query and user_query:
                self.query = str(user_query).strip()
            hist_joined = "\n".join(
                str(m.get("content") or "")
                for m in (history_messages or [])
                if isinstance(m, dict)
            )
            self._token_breakdown = {
                "system_tokens": estimate_tokens(system_text),
                "history_tokens": estimate_tokens(hist_joined),
                "context_tokens": estimate_tokens(context_text),
                "user_query_tokens": estimate_tokens(user_query),
            }
        except Exception as exc:
            logger.debug("Telemetry record_token_breakdown warning: %s", exc)

    def record_llm_call(
        self,
        *,
        model: str,
        call_ms: float,
        prompt_tokens: int | None = None,
        completion_tokens: int | None = None,
        prompt_eval_duration_ns: int | None = None,
        eval_duration_ns: int | None = None,
        num_ctx: int = 8192,
    ) -> None:
        try:
            self._llm_called = True
            self._llm_calls += 1
            self._llm_model = model
            self._num_ctx = max(1, int(num_ctx))
            self._llm_ms_total += max(0.0, float(call_ms))

            if isinstance(prompt_eval_duration_ns, int) and prompt_eval_duration_ns > 0:
                # Non-streaming TTFT = Ollama prompt_eval_duration on the latest generation call
                self._ttft_ms = round(prompt_eval_duration_ns / 1_000_000.0, 2)
            elif self._ttft_ms is None:
                self._ttft_ms = round(max(0.0, float(call_ms)), 2)

            if isinstance(prompt_tokens, int) and prompt_tokens >= 0:
                self._peak_prompt_tokens = max(self._peak_prompt_tokens, prompt_tokens)

            if isinstance(completion_tokens, int) and completion_tokens >= 0:
                self._total_completion_tokens += completion_tokens
                if isinstance(eval_duration_ns, int) and eval_duration_ns > 0:
                    self._eval_tokens_for_speed += completion_tokens
                    self._eval_duration_ns_total += eval_duration_ns
        except Exception as exc:
            logger.debug("Telemetry record_llm_call warning: %s", exc)

    def set_outcome(
        self, *, route: str | None = None, status: str | None = None
    ) -> None:
        if route in VALID_ROUTES:
            self.route = route
        if status in {"ok", "error"}:
            self.status = status

    def build_payload(self) -> dict[str, Any]:
        elapsed_ms = round((time.perf_counter() - self._started) * 1000.0, 2)
        pipeline_ms = round(
            max(0.0, elapsed_ms - self.cache_ms - self._llm_ms_total), 2
        )
        is_cache_hit = self.route in {"cache_l1", "cache_l2"}

        llm_block: dict[str, Any] | None = None
        if not is_cache_hit and self._llm_called:
            p_tok = self._peak_prompt_tokens
            breakdown = (
                dict(self._token_breakdown)
                if self._token_breakdown is not None
                else None
            )
            if p_tok == 0 and breakdown is not None:
                p_tok = sum(breakdown.values())
            elif p_tok > 0 and breakdown is not None:
                raw_sum = sum(breakdown.values())
                if raw_sum > 0 and raw_sum != p_tok:
                    keys = (
                        "system_tokens",
                        "history_tokens",
                        "context_tokens",
                        "user_query_tokens",
                    )
                    scaled = {
                        k: (
                            int(round(breakdown[k] * p_tok / raw_sum))
                            if breakdown.get(k, 0) > 0
                            else 0
                        )
                        for k in keys
                    }
                    # Adjust largest non-zero component so sum matches prompt_tokens 100%
                    diff = p_tok - sum(scaled.values())
                    if diff != 0:
                        anchor = max(keys, key=lambda k: scaled[k])
                        scaled[anchor] = max(0, scaled[anchor] + diff)
                    breakdown = scaled
            c_tok = self._total_completion_tokens
            tot_tok = p_tok + c_tok
            ctx_pct = (
                round((tot_tok / self._num_ctx) * 100.0, 1) if self._num_ctx else 0.0
            )

            tps: float | None = None
            if self._eval_duration_ns_total > 0 and self._eval_tokens_for_speed > 0:
                tps = round(
                    self._eval_tokens_for_speed
                    / (self._eval_duration_ns_total / 1_000_000_000.0),
                    2,
                )
            elif self._llm_ms_total > 0 and c_tok > 0:
                tps = round(c_tok / (self._llm_ms_total / 1000.0), 2)

            llm_block = {
                "model": self._llm_model,
                "ttft_ms": self._ttft_ms,
                "llm_calls": self._llm_calls,
                "llm_ms": round(self._llm_ms_total, 2),
                "tokens_per_sec": tps,
                "prompt_tokens": p_tok,
                "completion_tokens": c_tok,
                "total_tokens": tot_tok,
                "context_usage_pct": ctx_pct,
                "token_breakdown": breakdown,
            }

        return {
            "turn_id": 0,
            "timestamp": self.timestamp,
            "role": self.role,
            "route": self.route,
            "query": self.query,
            "status": self.status,
            "total_ms": elapsed_ms,
            "pipeline_ms": pipeline_ms,
            "cache": {
                "status": self.cache_status,
                "cache_ms": self.cache_ms,
                "l2_score": self.l2_score,
            },
            "accuracy": {
                "rag_top1_score": self.rag_top1_score,
                "sql_rows": self.sql_rows,
                "sql_retries": self.sql_retries,
            },
            "llm": llm_block,
        }

    def flush(self) -> dict[str, Any] | None:
        """Finalize turn, print terminal summary box, and update JSON + Markdown reports."""
        if self._flushed:
            return self.flushed_record
        self._flushed = True
        try:
            payload = self.build_payload()
            self.total_ms = payload["total_ms"]
            self.flushed_record = self._aggregator.record_turn(
                payload,
                print_terminal=self._print_terminal,
                date_str=self._date_str,
            )
            return self.flushed_record
        except Exception as exc:
            logger.warning("Telemetry flush failed (ignored to protect chat): %s", exc)
            return None
