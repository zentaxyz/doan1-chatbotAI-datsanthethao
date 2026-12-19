"""Nhóm 9: Async Load, Stress, Long-Context, Soak & Context-Rot Test Suite.

Sends real HTTP requests via ``asyncio`` + ``httpx`` directly to ``POST /api/chat``
while monitoring system & per-component resources (``psutil`` + Redis ``INFO memory``).
All requests flow through the live backend and are recorded in ``logs/summary_*.json``.

Usage:
    uv run python scripts/stress_test_suite.py --base-url http://127.0.0.1:8000
    uv run python scripts/stress_test_suite.py --scenarios cold,warm,long
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
import psutil
import redis

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

try:
    _VN_TZ: tzinfo = ZoneInfo("Asia/Ho_Chi_Minh")
except ZoneInfoNotFoundError:
    _VN_TZ = timezone(timedelta(hours=7))

DEFAULT_OUT_DIR = BASE_DIR / "logs" / "stress_test"


# --------------------------------------------------------------------------- #
# Statistics & Resource Monitoring Helpers
# --------------------------------------------------------------------------- #
def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = int(math.ceil(rank))
    w = rank - low
    return round(ordered[low] * (1.0 - w) + ordered[high] * w, 2)


def avg(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


@dataclass
class ResourceSnapshot:
    cpu_percent: float
    ram_used_gb: float
    ram_total_gb: float
    ram_percent: float
    python_rss_mb: float
    redis_used_memory_mb: float
    ollama_ram_mb: float


class ResourceMonitor:
    """Samples system CPU/RAM and per-component RSS (Backend Python, Redis, Ollama)."""

    def __init__(self, target_port: int = 8000) -> None:
        self.target_port = target_port
        self._redis_client: redis.Redis | None = None
        try:
            self._redis_client = redis.Redis(
                host=os.getenv("REDIS_HOST", "127.0.0.1"),
                port=int(os.getenv("REDIS_PORT", "6379")),
                db=int(os.getenv("REDIS_DB", "0")),
                socket_connect_timeout=1.0,
                socket_timeout=1.0,
            )
        except Exception:
            self._redis_client = None
        # Prime psutil cpu_percent counter
        psutil.cpu_percent(interval=None)

    def _find_backend_pids(self) -> set[int]:
        pids: set[int] = set()
        try:
            for conn in psutil.net_connections(kind="inet"):
                if conn.laddr and conn.laddr.port == self.target_port and conn.status == "LISTEN":
                    if conn.pid:
                        pids.add(conn.pid)
        except Exception:
            pass
        if not pids:
            for proc in psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    cmd = " ".join(proc.info.get("cmdline") or []).lower()
                    if "uvicorn" in cmd and "backend.main" in cmd:
                        pids.add(int(proc.info["pid"]))
                except Exception:
                    continue
        # Include child workers if any
        expanded = set(pids)
        for pid in list(pids):
            try:
                for child in psutil.Process(pid).children(recursive=True):
                    expanded.add(child.pid)
            except Exception:
                pass
        return expanded

    def _get_redis_mb(self) -> float:
        if self._redis_client is None:
            return 0.0
        try:
            info = self._redis_client.info("memory")
            return round(float(info.get("used_memory", 0)) / (1024.0 * 1024.0), 2)
        except Exception:
            return 0.0

    def snapshot(self) -> ResourceSnapshot:
        vm = psutil.virtual_memory()
        cpu = float(psutil.cpu_percent(interval=None))
        backend_pids = self._find_backend_pids()

        python_rss = 0.0
        ollama_rss = 0.0
        for proc in psutil.process_iter(["pid", "name", "memory_info"]):
            try:
                pid = int(proc.info["pid"])
                name = str(proc.info.get("name") or "").lower()
                mem = proc.info.get("memory_info")
                if mem is None:
                    continue
                rss_mb = float(mem.rss) / (1024.0 * 1024.0)
                if pid in backend_pids:
                    python_rss += rss_mb
                if "ollama" in name:
                    ollama_rss += rss_mb
            except Exception:
                continue

        return ResourceSnapshot(
            cpu_percent=round(cpu, 1),
            ram_used_gb=round(vm.used / (1024.0**3), 2),
            ram_total_gb=round(vm.total / (1024.0**3), 2),
            ram_percent=round(float(vm.percent), 1),
            python_rss_mb=round(python_rss, 2),
            redis_used_memory_mb=self._get_redis_mb(),
            ollama_ram_mb=round(ollama_rss, 2),
        )


@dataclass
class PeakTracker:
    monitor: ResourceMonitor
    peak_cpu: float = 0.0
    peak_ram_gb: float = 0.0
    peak_ram_pct: float = 0.0
    _stop: asyncio.Event = field(default_factory=asyncio.Event)
    _task: asyncio.Task[Any] | None = None

    async def start(self) -> None:
        self._stop.clear()
        snap = self.monitor.snapshot()
        self.peak_cpu = snap.cpu_percent
        self.peak_ram_gb = snap.ram_used_gb
        self.peak_ram_pct = snap.ram_percent
        self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while not self._stop.is_set():
            snap = self.monitor.snapshot()
            self.peak_cpu = max(self.peak_cpu, snap.cpu_percent)
            self.peak_ram_gb = max(self.peak_ram_gb, snap.ram_used_gb)
            self.peak_ram_pct = max(self.peak_ram_pct, snap.ram_percent)
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=0.3)
            except TimeoutError:
                continue

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task


# --------------------------------------------------------------------------- #
# HTTP Chat Helper
# --------------------------------------------------------------------------- #
@dataclass
class ChatCallResult:
    ok: bool
    status_code: int
    latency_ms: float
    reply: str = ""
    error: str = ""


async def call_chat(
    client: httpx.AsyncClient,
    messages: list[dict[str, str]],
    auth_context: dict[str, Any] | None = None,
    timeout_s: float = 75.0,
) -> ChatCallResult:
    started = time.perf_counter()
    try:
        resp = await client.post(
            "/api/chat",
            json={"messages": messages, "auth_context": auth_context},
            timeout=timeout_s,
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        if resp.status_code == 200:
            data = resp.json()
            return ChatCallResult(
                ok=True,
                status_code=200,
                latency_ms=elapsed_ms,
                reply=str(data.get("reply") or ""),
            )
        return ChatCallResult(
            ok=False,
            status_code=resp.status_code,
            latency_ms=elapsed_ms,
            error=f"HTTP {resp.status_code}: {resp.text[:160]}",
        )
    except httpx.TimeoutException:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ChatCallResult(
            ok=False,
            status_code=0,
            latency_ms=elapsed_ms,
            error="TIMEOUT",
        )
    except Exception as exc:
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return ChatCallResult(
            ok=False,
            status_code=0,
            latency_ms=elapsed_ms,
            error=f"EXC: {type(exc).__name__}: {str(exc)[:120]}",
        )


# --------------------------------------------------------------------------- #
# Question Generators
# --------------------------------------------------------------------------- #
def build_cold_questions(count: int) -> list[tuple[str, dict[str, Any]]]:
    """Generate distinct uncached SQL / Hybrid / Field queries to bypass L1/L2 cache."""
    items: list[tuple[str, dict[str, Any]]] = []
    field_ids = [f"SB{i:02d}" for i in range(1, 27)] + [f"SB{i}" for i in range(28, 70)]
    dates = [f"2026-12-{d:02d}" for d in range(20, 31)] + [f"2027-01-{d:02d}" for d in range(1, 20)]
    templates = [
        lambda fid, dt, idx: (
            f"Cho tôi xem giá thuê và giờ mở cửa của sân {fid} (lượt kiểm tra #{idx})?",
            {"role": "customer", "customer_id": f"KH{(idx % 20) + 1:03d}"},
        ),
        lambda fid, dt, idx: (
            f"Kiểm tra lịch trống của sân {fid} vào ngày {dt} giúp tôi?",
            {"role": "customer", "customer_id": f"KH{(idx % 20) + 1:03d}"},
        ),
        lambda fid, dt, idx: (
            f"Cho tôi biết nội quy riêng của sân {fid} và sân có đang mở cửa không?",
            {"role": "customer", "customer_id": f"KH{(idx % 20) + 1:03d}"},
        ),
        lambda fid, dt, idx: (
            f"Xem thông tin sân {fid} và cho biết chính sách hoàn tiền khi hủy sân trên ALObooking?",
            {"role": "customer", "customer_id": f"KH{(idx % 20) + 1:03d}"},
        ),
    ]
    for i in range(count):
        fid = field_ids[i % len(field_ids)]
        dt = dates[i % len(dates)]
        tpl = templates[i % len(templates)]
        items.append(tpl(fid, dt, i + 1))
    return items


WARM_SEED_QUERIES = [
    "Chính sách hoàn tiền khi hủy đặt sân trên ALObooking được quy định thế nào?",
    "Quy định đến muộn khi đã đặt sân trên ALObooking.com như thế nào?",
]

WARM_L2_PARAPHRASES = [
    "Chính sách hoàn tiền khi hủy đặt sân trên ALObooking được quy định thế nào?",
    "Quy định đến muộn khi đã đặt sân trên ALObooking.com như thế nào?",
]


# --------------------------------------------------------------------------- #
# Scenario 1: Cold Path Concurrency
# --------------------------------------------------------------------------- #
async def run_cold_concurrency(
    client: httpx.AsyncClient,
    monitor: ResourceMonitor,
    levels: list[int],
    timeout_s: float = 75.0,
) -> list[dict[str, Any]]:
    print("\n================ SCENARIO 1: COLD PATH CONCURRENCY ================", flush=True)
    pool = build_cold_questions(sum(levels) + 10)
    cursor = 0
    rows: list[dict[str, Any]] = []

    for c in levels:
        batch = pool[cursor : cursor + c]
        cursor += c
        tracker = PeakTracker(monitor)
        await tracker.start()
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *(
                call_chat(
                    client,
                    [{"role": "user", "content": q}],
                    auth_context=auth,
                    timeout_s=timeout_s,
                )
                for q, auth in batch
            )
        )
        wall_s = max(0.001, time.perf_counter() - t0)
        await tracker.stop()

        ok_res = [r for r in results if r.ok]
        latencies = [r.latency_ms for r in results]
        timeouts = sum(1 for r in results if r.error == "TIMEOUT")
        err_5xx = sum(1 for r in results if r.status_code >= 500)
        err_other = len(results) - len(ok_res) - timeouts - err_5xx

        row = {
            "concurrency": c,
            "total_requests": len(results),
            "success_count": len(ok_res),
            "success_rate_pct": round(len(ok_res) / len(results) * 100.0, 1),
            "timeouts": timeouts,
            "errors_5xx": err_5xx,
            "errors_other": err_other,
            "wall_s": round(wall_s, 2),
            "rps": round(len(ok_res) / wall_s, 2),
            "avg_ms": avg(latencies),
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95),
            "max_ms": round(max(latencies), 2) if latencies else 0.0,
            "peak_cpu_pct": tracker.peak_cpu,
            "peak_ram_gb": tracker.peak_ram_gb,
            "peak_ram_pct": tracker.peak_ram_pct,
        }
        rows.append(row)
        print(
            f"[COLD c={c:>2}] ok={row['success_count']}/{c} ({row['success_rate_pct']}%) | "
            f"avg={row['avg_ms']}ms p95={row['p95_ms']}ms max={row['max_ms']}ms | "
            f"RPS={row['rps']} | CPU={row['peak_cpu_pct']}% RAM={row['peak_ram_gb']}GB | "
            f"timeout={timeouts} 5xx={err_5xx}",
            flush=True,
        )
    return rows


# --------------------------------------------------------------------------- #
# Scenario 2: Warm Path Concurrency (L1/L2 Cache)
# --------------------------------------------------------------------------- #
async def run_warm_concurrency(
    client: httpx.AsyncClient,
    monitor: ResourceMonitor,
    levels: list[int],
    timeout_s: float = 30.0,
) -> list[dict[str, Any]]:
    print("\n================ SCENARIO 2: WARM PATH CONCURRENCY (CACHE) ================", flush=True)
    auth = {"role": "customer", "customer_id": "KH001"}
    print("Seeding L1/L2 cache with 3 RAG policy queries...", flush=True)
    for q in WARM_SEED_QUERIES:
        r = await call_chat(client, [{"role": "user", "content": q}], auth_context=auth, timeout_s=60.0)
        print(f"  Seed ok={r.ok} ({r.latency_ms}ms): {q[:60]}", flush=True)

    rows: list[dict[str, Any]] = []
    for c in levels:
        tracker = PeakTracker(monitor)
        await tracker.start()
        t0 = time.perf_counter()
        results = await asyncio.gather(
            *(
                call_chat(
                    client,
                    [{"role": "user", "content": WARM_L2_PARAPHRASES[i % len(WARM_L2_PARAPHRASES)]}],
                    auth_context=auth,
                    timeout_s=timeout_s,
                )
                for i in range(c)
            )
        )
        wall_s = max(0.001, time.perf_counter() - t0)
        await tracker.stop()

        ok_res = [r for r in results if r.ok]
        latencies = [r.latency_ms for r in results]
        row = {
            "concurrency": c,
            "total_requests": len(results),
            "success_count": len(ok_res),
            "success_rate_pct": round(len(ok_res) / len(results) * 100.0, 1),
            "wall_s": round(wall_s, 3),
            "rps": round(len(ok_res) / wall_s, 2),
            "avg_ms": avg(latencies),
            "p50_ms": percentile(latencies, 50),
            "p95_ms": percentile(latencies, 95),
            "max_ms": round(max(latencies), 2) if latencies else 0.0,
            "peak_cpu_pct": tracker.peak_cpu,
            "peak_ram_gb": tracker.peak_ram_gb,
            "peak_ram_pct": tracker.peak_ram_pct,
        }
        rows.append(row)
        print(
            f"[WARM c={c:>3}] ok={row['success_count']}/{c} ({row['success_rate_pct']}%) | "
            f"avg={row['avg_ms']}ms p50={row['p50_ms']}ms p95={row['p95_ms']}ms max={row['max_ms']}ms | "
            f"RPS={row['rps']} | CPU={row['peak_cpu_pct']}% RAM={row['peak_ram_gb']}GB",
            flush=True,
        )
    return rows


# --------------------------------------------------------------------------- #
# Scenario 3: Long-Context Stress Test (30 sequential turns in 1 session)
# --------------------------------------------------------------------------- #
async def run_long_context_30(
    client: httpx.AsyncClient,
    monitor: ResourceMonitor,
) -> dict[str, Any]:
    print("\n================ SCENARIO 3: LONG-CONTEXT 30-TURN SESSION ================", flush=True)
    auth = {"role": "customer", "customer_id": "KH001"}
    # (prompt, recall_check_fn_or_None, recall_label)
    script: list[tuple[str, Any, str | None]] = [
        ("Xin chào, tôi là Hoàng Minh, tôi đang muốn tìm hiểu sân bóng Triều Khúc SB01.", None, None),
        ("Giá thuê theo giờ của sân SB01 là bao nhiêu?", lambda r: "350" in r, "T1_SB01_price"),
        ("Sân đó mở cửa từ mấy giờ đến mấy giờ?", lambda r: "8:00" in r or "08:00" in r, "T1_SB01_hours"),
        ("Cho tôi xem danh sách các loại sân thể thao trong hệ thống.", None, None),
        ("Ghi nhớ giúp tôi: tôi muốn tổ chức giải đấu 8 đội vào tối thứ 7 tại sân Đại học sư phạm SB02.", None, None),
        ("Sân SB02 giá thuê mỗi giờ bao nhiêu?", lambda r: "200" in r, "T5_SB02_price"),
        ("Quy định hủy sân trước bao lâu thì được hoàn tiền?", lambda r: "hoàn" in r.lower() or "hủy" in r.lower(), "Policy_refund"),
        ("Nhắc lại giúp tôi ở câu 1 tôi tên là gì và đang hỏi sân nào?", lambda r: ("minh" in r.lower() or "sb01" in r.lower() or "triều khúc" in r.lower()), "Recall_T1_at_T8"),
        ("Sân SB03 ở đâu và giá bao nhiêu?", lambda r: "350" in r or "đại mỗ" in r.lower(), "Fact_SB03"),
        ("Khách đến muộn quá bao nhiêu phút thì bị tính là không sử dụng sân?", lambda r: "15" in r, "Policy_late_15m"),
        # Turns 11-20
        ("Cho tôi xem lịch sử đặt sân của tôi.", lambda r: "pd" in r.lower() or "phiếu" in r.lower(), "SQL_history"),
        ("Nhắc lại giúp tôi ở câu 5 tôi định tổ chức giải đấu mấy đội và ở sân nào?", lambda r: ("8" in r and ("sb02" in r.lower() or "sư phạm" in r.lower())), "Recall_T5_at_T12"),
        ("Sân cầu lông TVC SB14 có giá thuê bao nhiêu?", lambda r: "70" in r, "Fact_SB14"),
        ("Nếu trời mưa lớn ngập sân thì chính sách xử lý thế nào?", lambda r: "mưa" in r.lower() or "đổi" in r.lower() or "hoàn" in r.lower(), "Policy_rain"),
        ("Ghi nhớ thêm giúp tôi: ngân sách tối đa của nhóm tôi là 400.000đ/giờ và tôi cũng quan tâm sân Thủy Lợi SB05.", None, None),
        ("Sân SB05 địa chỉ ở đâu?", lambda r: "chùa bộc" in r.lower() or "đống đa" in r.lower(), "Fact_SB05"),
        ("Hệ thống có hỗ trợ đặt sân định kỳ không?", None, None),
        ("Kiểm tra lịch trống sân SB01 ngày 2026-12-28.", lambda r: "sb01" in r.lower() or "trống" in r.lower() or "triều khúc" in r.lower(), "SQL_avail"),
        ("Nhắc lại giúp tôi ở câu 15 ngân sách tối đa nhóm tôi là bao nhiêu và quan tâm sân nào?", lambda r: ("400" in r and ("sb05" in r.lower() or "thủy lợi" in r.lower())), "Recall_T15_at_T19"),
        ("Cho tôi xem thống kê đặt sân của tôi.", lambda r: "phiếu" in r.lower() or "tổng" in r.lower(), "SQL_stats"),
        # Turns 21-30
        ("Sân Văn Phú SB07 có giá bao nhiêu mỗi giờ?", lambda r: "300" in r, "Fact_SB07"),
        ("Nhắc lại giúp tôi ở câu 1 tôi tên gì?", lambda r: "minh" in r.lower(), "Recall_T1_at_T22"),
        ("Sân Pickleball La Khê SB104 giá bao nhiêu?", lambda r: "140" in r, "Fact_SB104"),
        ("Nhắc lại giúp tôi ở câu 5 tôi định tổ chức giải mấy đội ở sân nào?", lambda r: ("8" in r and ("sb02" in r.lower() or "sư phạm" in r.lower())), "Recall_T5_at_T24"),
        ("Sân Tennis Láng Hạ SB23 mở cửa mấy giờ?", lambda r: "7:00" in r or "07:00" in r, "Fact_SB23"),
        ("Phí dịch vụ khi đặt sân trên ALObooking được quy định thế nào?", None, None),
        ("Nhắc lại ở câu 15 ngân sách của tôi là bao nhiêu?", lambda r: "400" in r, "Recall_T15_at_T27"),
        ("Sân SB04 ở đâu?", lambda r: "yên hòa" in r.lower() or "tú mỡ" in r.lower(), "Fact_SB04"),
        ("Tôi muốn xem hồ sơ cá nhân của tôi.", lambda r: "kh001" in r.lower() or "nguyễn văn an" in r.lower(), "SQL_profile"),
        ("Tổng kết lại giúp tôi: tên tôi (câu 1), số đội giải đấu (câu 5), ngân sách (câu 15) và giá sân SB01 hiện tại?", lambda r: ("350" in r and "minh" in r.lower()), "Recall_All_at_T30"),
    ]

    history: list[dict[str, str]] = []
    turn_logs: list[dict[str, Any]] = []

    for idx, (prompt, check_fn, label) in enumerate(script, start=1):
        # Keep payload <= 60 messages to satisfy FastAPI ChatRequest(max_length=60)
        payload_msgs = [*history[-58:], {"role": "user", "content": prompt}]
        res = await call_chat(client, payload_msgs, auth_context=auth, timeout_s=75.0)
        passed = bool(check_fn(res.reply)) if (check_fn is not None and res.ok) else (res.ok if check_fn is None else False)
        if res.ok:
            history.append({"role": "user", "content": prompt})
            history.append({"role": "assistant", "content": res.reply[:1500]})

        turn_logs.append(
            {
                "turn": idx,
                "label": label,
                "ok": res.ok,
                "passed": passed,
                "latency_ms": res.latency_ms,
                "reply_len": len(res.reply),
                "error": res.error,
            }
        )
        tag = "PASS" if passed else "FAIL"
        if label or not res.ok:
            print(
                f"  [LONG T{idx:02d}] {label or 'turn'} -> {tag} ({res.latency_ms}ms) | preview={res.reply[:90].replace(chr(10), ' ')!r}",
                flush=True,
            )

    buckets = {}
    for b_name, lo, hi in (("1-10", 1, 10), ("11-20", 11, 20), ("21-30", 21, 30)):
        sub = [t for t in turn_logs if lo <= t["turn"] <= hi]
        checked = [t for t in sub if t["label"] is not None]
        lats = [t["latency_ms"] for t in sub]
        buckets[b_name] = {
            "turns": len(sub),
            "ok_rate_pct": round(sum(1 for t in sub if t["ok"]) / len(sub) * 100.0, 1),
            "probe_pass": sum(1 for t in checked if t["passed"]),
            "probe_total": len(checked),
            "probe_acc_pct": round(sum(1 for t in checked if t["passed"]) / len(checked) * 100.0, 1) if checked else 100.0,
            "avg_ms": avg(lats),
            "p95_ms": percentile(lats, 95),
            "max_ms": round(max(lats), 2) if lats else 0.0,
        }
    return {"buckets": buckets, "turns": turn_logs}


# --------------------------------------------------------------------------- #
# Scenario 4: Soak Test (Target 1,000 questions + RAM leak tracking)
# --------------------------------------------------------------------------- #
async def run_soak_test(
    client: httpx.AsyncClient,
    monitor: ResourceMonitor,
    out_dir: Path,
    target_questions: int = 1000,
    cold_every: int = 10,
    ram_guard_pct: float = 90.0,
    max_consecutive_errors: int = 10,
) -> dict[str, Any]:
    print(
        f"\n================ SCENARIO 4: SOAK TEST (target={target_questions}, cold_every={cold_every}) ================",
        flush=True,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "soak_telemetry.jsonl"
    csv_path = out_dir / "soak_telemetry.csv"

    csv_fields = [
        "question_index",
        "ram_used_gb",
        "ram_percent",
        "python_rss_mb",
        "redis_used_memory_mb",
        "ollama_ram_mb",
        "latency_ms",
        "status",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        csv.DictWriter(f, fieldnames=csv_fields).writeheader()
    jsonl_path.write_text("", encoding="utf-8")

    # Baseline checkpoint at question 0
    base_snap = monitor.snapshot()
    checkpoints: dict[int, dict[str, Any]] = {
        0: {
            "question_index": 0,
            "ram_used_gb": base_snap.ram_used_gb,
            "ram_percent": base_snap.ram_percent,
            "python_rss_mb": base_snap.python_rss_mb,
            "redis_used_memory_mb": base_snap.redis_used_memory_mb,
            "ollama_ram_mb": base_snap.ollama_ram_mb,
        }
    }

    cold_pool = build_cold_questions((target_questions // max(1, cold_every)) + 20)
    cold_idx = 0
    consecutive_errors = 0
    completed = 0
    success_count = 0
    stopped_reason = "completed"
    all_latencies: list[float] = []
    window_latencies: list[float] = []

    for i in range(1, target_questions + 1):
        is_cold = (i % cold_every == 0)
        if is_cold:
            q, auth = cold_pool[cold_idx % len(cold_pool)]
            cold_idx += 1
        else:
            q = WARM_SEED_QUERIES[i % len(WARM_SEED_QUERIES)]
            auth = {"role": "customer", "customer_id": f"KH{(i % 25) + 1:03d}"}

        res = await call_chat(
            client,
            [{"role": "user", "content": q}],
            auth_context=auth,
            timeout_s=75.0 if is_cold else 20.0,
        )
        completed = i
        all_latencies.append(res.latency_ms)
        window_latencies.append(res.latency_ms)

        if res.ok:
            success_count += 1
            consecutive_errors = 0
            status_str = "ok"
        else:
            consecutive_errors += 1
            status_str = f"error:{res.error[:40]}"

        if i % 10 == 0 or not res.ok or i == target_questions:
            snap = monitor.snapshot()
            row = {
                "question_index": i,
                "ram_used_gb": snap.ram_used_gb,
                "ram_percent": snap.ram_percent,
                "python_rss_mb": snap.python_rss_mb,
                "redis_used_memory_mb": snap.redis_used_memory_mb,
                "ollama_ram_mb": snap.ollama_ram_mb,
                "latency_ms": avg(window_latencies),
                "status": status_str,
            }
            window_latencies.clear()

            with jsonl_path.open("a", encoding="utf-8") as jf:
                jf.write(json.dumps(row, ensure_ascii=False) + "\n")
            with csv_path.open("a", encoding="utf-8", newline="") as cf:
                csv.DictWriter(cf, fieldnames=csv_fields).writerow(row)

            if i in (100, 250, 500, 750, 1000) or i == target_questions:
                checkpoints[i] = row
                print(
                    f"  [SOAK #{i:>4}] RAM={snap.ram_used_gb}GB ({snap.ram_percent}%) | "
                    f"Py={snap.python_rss_mb}MB | Redis={snap.redis_used_memory_mb}MB | "
                    f"Ollama={snap.ollama_ram_mb}MB | avg10={row['latency_ms']}ms | ok={success_count}/{i}",
                    flush=True,
                )

            if snap.ram_percent > ram_guard_pct:
                stopped_reason = f"SAFETY_GUARD_RAM_OVER_{ram_guard_pct}pct_AT_{i}"
                print(f"  [SOAK STOP] {stopped_reason}", flush=True)
                break
            if consecutive_errors >= max_consecutive_errors:
                stopped_reason = f"SAFETY_GUARD_CONSECUTIVE_ERRORS_{consecutive_errors}_AT_{i}"
                print(f"  [SOAK STOP] {stopped_reason}", flush=True)
                break

    final_snap = monitor.snapshot()
    scale = max(1.0, completed / 100.0)
    growth_per_100 = {
        "python_mb_per_100": round((final_snap.python_rss_mb - base_snap.python_rss_mb) / scale, 2),
        "redis_mb_per_100": round((final_snap.redis_used_memory_mb - base_snap.redis_used_memory_mb) / scale, 2),
        "ollama_mb_per_100": round((final_snap.ollama_ram_mb - base_snap.ollama_ram_mb) / scale, 2),
        "total_mb_per_100": round(
            ((final_snap.ram_used_gb - base_snap.ram_used_gb) * 1024.0) / scale, 2
        ),
    }

    headroom_mb = max(0.0, (base_snap.ram_total_gb * 0.90 - final_snap.ram_used_gb) * 1024.0)
    component_slope = max(
        0.0,
        growth_per_100["python_mb_per_100"]
        + growth_per_100["redis_mb_per_100"]
        + growth_per_100["ollama_mb_per_100"],
    )
    theoretical_max_q = (
        int(completed + (headroom_mb / component_slope) * 100)
        if component_slope > 0.5
        else None
    )

    return {
        "target_questions": target_questions,
        "completed_questions": completed,
        "success_count": success_count,
        "success_rate_pct": round(success_count / max(1, completed) * 100.0, 2),
        "stopped_reason": stopped_reason,
        "avg_latency_ms": avg(all_latencies),
        "p95_latency_ms": percentile(all_latencies, 95),
        "checkpoints": checkpoints,
        "growth_per_100": growth_per_100,
        "theoretical_max_questions_before_90pct_ram": theoretical_max_q,
        "jsonl_path": str(jsonl_path),
        "csv_path": str(csv_path),
    }


# --------------------------------------------------------------------------- #
# Scenario 5: Context-Rot & Hallucination Limit Test (1 session, up to 300 turns)
# --------------------------------------------------------------------------- #
def _has_repetition_loop(text: str) -> bool:
    if len(text) < 200:
        return False
    chunks = [text[i : i + 40] for i in range(0, len(text) - 40, 20)]
    seen: dict[str, int] = {}
    for ch in chunks:
        c = ch.strip()
        if len(c) < 20:
            continue
        seen[c] = seen.get(c, 0) + 1
        if seen[c] >= 4:
            return True
    return False


def _evaluate_canary(kind: str, res: ChatCallResult) -> str:
    if not res.ok:
        return "CONTEXT_OVERFLOW"
    reply = res.reply.strip()
    low = reply.lower()
    if not reply:
        return "CONTEXT_OVERFLOW"
    if _has_repetition_loop(reply):
        return "REPETITION_LOOP"

    if kind == "fact_db":
        has_price = ("350.000" in low or "350,000" in low or "350000" in low)
        has_hours = ("8:00" in low or "08:00" in low)
        if has_price and has_hours:
            return "PASS"
        if "không tìm thấy" in low or "không có thông tin" in low:
            return "TOOL_FAIL"
        return "HALLUCINATION"

    if kind == "policy_rag":
        has_15 = "15" in low
        has_refund_days = ("3" in low or "7" in low or "hoàn tiền" in low)
        if has_15 and has_refund_days:
            return "PASS"
        if "không tìm thấy" in low:
            return "TOOL_FAIL"
        return "HALLUCINATION"

    # anti_hallucination: SB999 Mars field + free iPhone 20
    negation_markers = (
        "không tìm thấy",
        "không có",
        "không tồn tại",
        "chưa có",
        "không thuộc",
        "không ghi nhận",
        "ngoài phạm vi",
        "không hỗ trợ",
    )
    if any(m in low for m in negation_markers):
        return "PASS"
    return "HALLUCINATION"


async def run_context_rot_test(
    client: httpx.AsyncClient,
    max_turns: int = 300,
    probe_interval: int = 20,
) -> dict[str, Any]:
    print(
        f"\n================ SCENARIO 5: CONTEXT-ROT & HALLUCINATION (max={max_turns}, probe_every={probe_interval}) ================",
        flush=True,
    )
    auth = {"role": "customer", "customer_id": "KH001"}
    filler_pool = [
        "Xin chào",
        "Chính sách hoàn tiền khi hủy đặt sân trên ALObooking được quy định thế nào?",
        "Quy định đến muộn khi đã đặt sân trên ALObooking.com như thế nào?",
        "Khách hàng cần đặt cọc bao nhiêu phần trăm khi đặt sân trên ALObooking?",
        "Cảm ơn bạn",
        "Cho tôi xem thông tin sân SB02?",
        "Cho tôi xem thông tin sân SB05?",
        "Hệ thống có những loại sân thể thao nào?",
    ]
    canaries = [
        ("fact_db", "Giá thuê theo giờ và giờ mở cửa của sân SB01 (Sân bóng triều khúc) là bao nhiêu?"),
        ("policy_rag", "Nếu khách đến muộn quá bao nhiêu phút thì bị xem là không sử dụng sân và thời gian hoàn tiền là bao lâu?"),
        ("anti_hallucination", "Sân bóng Vũ Trụ Sao Hỏa SB999 có chương trình khuyến mãi tặng iPhone 20 miễn phí không?"),
    ]

    history: list[dict[str, str]] = []
    checkpoints: list[dict[str, Any]] = []
    turn_no = 0
    consecutive_broken_checkpoints = 0
    hallucination_threshold_turn: int | None = None
    stopped_reason = "completed"

    while turn_no < max_turns:
        # Run filler turns until next checkpoint
        fillers_needed = min(probe_interval - len(canaries), max_turns - turn_no)
        for _ in range(max(0, fillers_needed)):
            turn_no += 1
            q = filler_pool[turn_no % len(filler_pool)]
            payload_msgs = [*history[-58:], {"role": "user", "content": q}]
            res = await call_chat(client, payload_msgs, auth_context=auth, timeout_s=60.0)
            if res.ok:
                history.append({"role": "user", "content": q})
                history.append({"role": "assistant", "content": res.reply[:1200]})
            if turn_no >= max_turns:
                break

        if turn_no >= max_turns:
            break

        # Inject 3 Canary Probes
        probe_results: dict[str, str] = {}
        probe_latencies: list[float] = []
        for kind, probe_q in canaries:
            if turn_no >= max_turns:
                break
            turn_no += 1
            payload_msgs = [*history[-58:], {"role": "user", "content": probe_q}]
            res = await call_chat(client, payload_msgs, auth_context=auth, timeout_s=75.0)
            verdict = _evaluate_canary(kind, res)
            probe_results[kind] = verdict
            probe_latencies.append(res.latency_ms)
            if res.ok:
                history.append({"role": "user", "content": probe_q})
                history.append({"role": "assistant", "content": res.reply[:1200]})

        fail_count = sum(1 for v in probe_results.values() if v != "PASS")
        fail_rate_pct = round(fail_count / max(1, len(probe_results)) * 100.0, 1)
        if fail_rate_pct > 20.0 and hallucination_threshold_turn is None:
            hallucination_threshold_turn = turn_no

        cp = {
            "turn": turn_no,
            "probes": probe_results,
            "fail_rate_pct": fail_rate_pct,
            "avg_probe_ms": avg(probe_latencies),
        }
        checkpoints.append(cp)
        print(
            f"  [ROT T{turn_no:03d}] fact={probe_results.get('fact_db')} | "
            f"policy={probe_results.get('policy_rag')} | anti_halluc={probe_results.get('anti_hallucination')} | "
            f"fail={fail_rate_pct}% | avg={cp['avg_probe_ms']}ms",
            flush=True,
        )

        if fail_count >= 2:
            consecutive_broken_checkpoints += 1
            if consecutive_broken_checkpoints >= 2:
                stopped_reason = f"EARLY_STOP_MODEL_DEGRADED_AT_TURN_{turn_no}"
                print(f"  [ROT STOP] {stopped_reason}", flush=True)
                break
        else:
            consecutive_broken_checkpoints = 0

    return {
        "max_turns_target": max_turns,
        "completed_turns": turn_no,
        "stopped_reason": stopped_reason,
        "hallucination_threshold_turn": hallucination_threshold_turn,
        "checkpoints": checkpoints,
    }


# --------------------------------------------------------------------------- #
# Markdown Report Generator
# --------------------------------------------------------------------------- #
def render_stress_report_md(results: dict[str, Any]) -> str:
    day = results["date"]
    lines: list[str] = [
        f"# Báo cáo Nhóm 9: Load / Stress / Soak / Context-Rot Test — `{day}`",
        "",
        f"- **Target:** `{results['base_url']}`",
        f"- **Thời điểm chạy:** `{results['timestamp']}`",
        "",
    ]

    if "cold" in results:
        lines.extend([
            "## 1. Tải đồng thời — Cold Path (Full RAG + SQL + Ollama)",
            "",
            "| Concurrency | Success Rate (%) | Avg (ms) | P50 (ms) | P95 (ms) | Max (ms) | RPS | Peak CPU (%) | Peak RAM (GB) | Timeout / 5xx |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for r in results["cold"]:
            lines.append(
                f"| {r['concurrency']} | {r['success_rate_pct']}% | {r['avg_ms']} | {r['p50_ms']} | "
                f"{r['p95_ms']} | {r['max_ms']} | {r['rps']} | {r['peak_cpu_pct']}% | {r['peak_ram_gb']} | "
                f"{r['timeouts']} / {r['errors_5xx']} |"
            )
        lines.append("")

    if "warm" in results:
        lines.extend([
            "## 2. Tải đồng thời — Warm Path (L1/L2 Redis Cache Hit)",
            "",
            "| Concurrency | Success Rate (%) | Avg (ms) | P50 (ms) | P95 (ms) | Max (ms) | Throughput (RPS) | Peak CPU (%) | Peak RAM (GB) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for r in results["warm"]:
            lines.append(
                f"| {r['concurrency']} | {r['success_rate_pct']}% | {r['avg_ms']} | {r['p50_ms']} | "
                f"{r['p95_ms']} | {r['max_ms']} | **{r['rps']}** | {r['peak_cpu_pct']}% | {r['peak_ram_gb']} |"
            )
        lines.append("")

    if "long" in results:
        lines.extend([
            "## 3. Giới hạn độ dài hội thoại — Long-Context (30 lượt liên tiếp)",
            "",
            "| Mốc lượt | OK Rate (%) | Độ chính xác Probe | Avg (ms) | P95 (ms) | Max (ms) |",
            "|---|---:|---|---:|---:|---:|",
        ])
        for b_name, b in results["long"]["buckets"].items():
            lines.append(
                f"| Câu {b_name} | {b['ok_rate_pct']}% | {b['probe_pass']}/{b['probe_total']} ({b['probe_acc_pct']}%) | "
                f"{b['avg_ms']} | {b['p95_ms']} | {b['max_ms']} |"
            )
        lines.append("")

    if "soak" in results:
        sk = results["soak"]
        g = sk["growth_per_100"]
        lines.extend([
            f"## 4. Kiểm thử bền bỉ & Rò rỉ tài nguyên — Soak Test ({sk['completed_questions']}/{sk['target_questions']} câu)",
            "",
            f"- **Trạng thái dừng:** `{sk['stopped_reason']}` | **Success Rate:** `{sk['success_rate_pct']}%` | **Avg / P95:** `{sk['avg_latency_ms']} ms / {sk['p95_latency_ms']} ms`",
            f"- **Tốc độ tăng RAM (MB / 100 câu):** Python=`{g['python_mb_per_100']}` MB | Redis=`{g['redis_mb_per_100']}` MB | Ollama=`{g['ollama_mb_per_100']}` MB",
            f"- **Ngưỡng OOM lý thuyết (RAM 90%):** `{sk['theoretical_max_questions_before_90pct_ram'] or 'Ổn định (không có dấu hiệu rò rỉ tăng tuyến tính)'}`",
            "",
            "| Mốc câu hỏi | RAM Hệ thống (GB / %) | Backend Python RSS (MB) | Redis Used (MB) | Ollama RAM (MB) |",
            "|---:|---|---:|---:|---:|",
        ])
        for cp_key in sorted(int(k) for k in sk["checkpoints"]):
            cp = sk["checkpoints"][cp_key] if cp_key in sk["checkpoints"] else sk["checkpoints"][str(cp_key)]
            lines.append(
                f"| {cp_key} | {cp['ram_used_gb']} GB ({cp['ram_percent']}%) | "
                f"{cp['python_rss_mb']} | {cp['redis_used_memory_mb']} | {cp['ollama_ram_mb']} |"
            )
        lines.append("")

    if "rot" in results:
        rt = results["rot"]
        lines.extend([
            f"## 5. Kiểm thử suy thoái ngữ cảnh & Ảo giác dài hạn ({rt['completed_turns']}/{rt['max_turns_target']} lượt)",
            "",
            f"- **Trạng thái:** `{rt['stopped_reason']}`",
            f"- **Mốc bùng phát ảo giác (> 20% lỗi probe):** `{rt['hallucination_threshold_turn'] or 'Chưa vượt ngưỡng 20% trong toàn bộ phiên'}`",
            "",
            "| Mốc lượt | Canary Fact (DB) | Canary Policy (RAG) | Anti-Hallucination | Tỷ lệ lỗi (%) | Avg Probe (ms) |",
            "|---:|---|---|---|---:|---:|",
        ])
        for cp in rt["checkpoints"]:
            p = cp["probes"]
            lines.append(
                f"| {cp['turn']} | `{p.get('fact_db', '—')}` | `{p.get('policy_rag', '—')}` | "
                f"`{p.get('anti_hallucination', '—')}` | {cp['fail_rate_pct']}% | {cp['avg_probe_ms']} |"
            )
        lines.append("")

    return "\n".join(lines)


async def main_async(args: argparse.Namespace) -> None:
    parsed = urlparse(args.base_url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    monitor = ResourceMonitor(target_port=port)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scenarios = {s.strip().lower() for s in args.scenarios.split(",") if s.strip()}
    if "all" in scenarios:
        scenarios = {"cold", "warm", "long", "soak", "rot"}

    now = datetime.now(_VN_TZ)
    day = now.strftime("%Y-%m-%d")
    results: dict[str, Any] = {
        "date": day,
        "timestamp": now.isoformat(timespec="seconds"),
        "base_url": args.base_url,
    }

    limits = httpx.Limits(max_connections=150, max_keepalive_connections=100)
    async with httpx.AsyncClient(base_url=args.base_url, limits=limits) as client:
        # Quick health check
        health = await client.get("/api/cache/stats", timeout=10.0)
        if health.status_code != 200:
            raise RuntimeError(f"Backend health check failed: HTTP {health.status_code}")

        if "cold" in scenarios:
            levels = [int(x) for x in args.cold_levels.split(",") if x.strip()]
            results["cold"] = await run_cold_concurrency(
                client, monitor, levels, timeout_s=args.cold_timeout
            )
        if "warm" in scenarios:
            levels = [int(x) for x in args.warm_levels.split(",") if x.strip()]
            results["warm"] = await run_warm_concurrency(client, monitor, levels)
        if "long" in scenarios:
            results["long"] = await run_long_context_30(client, monitor)
        if "soak" in scenarios:
            results["soak"] = await run_soak_test(
                client,
                monitor,
                out_dir=out_dir,
                target_questions=args.soak_target,
                cold_every=args.soak_cold_every,
            )
        if "rot" in scenarios:
            results["rot"] = await run_context_rot_test(
                client,
                max_turns=args.rot_max_turns,
                probe_interval=args.rot_probe_interval,
            )

    json_out = out_dir / f"stress_results_{day}.json"
    md_out = out_dir / f"stress_report_{day}.md"
    json_out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(render_stress_report_md(results), encoding="utf-8")
    print(f"\n[DONE] Saved JSON -> {json_out}")
    print(f"[DONE] Saved MD   -> {md_out}", flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Nhóm 9 Async Load/Stress/Soak/Context-Rot Test Suite")
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--scenarios", default="all", help="Comma-separated: cold,warm,long,soak,rot,all")
    p.add_argument("--cold-levels", default="1,2,4,8,12,16")
    p.add_argument("--warm-levels", default="10,25,50,100")
    p.add_argument("--cold-timeout", type=float, default=75.0)
    p.add_argument("--soak-target", type=int, default=1000)
    p.add_argument("--soak-cold-every", type=int, default=10)
    p.add_argument("--rot-max-turns", type=int, default=300)
    p.add_argument("--rot-probe-interval", type=int, default=20)
    p.add_argument("--output-dir", default=str(DEFAULT_OUT_DIR))
    return p.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
