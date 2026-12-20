import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from utils.telemetry import DEFAULT_LOGS_DIR, _VN_TZ, get_aggregator

router = APIRouter(tags=["telemetry-dashboard"])

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BASE_DIR = Path(__file__).resolve().parent.parent
_TEMPLATE_CANDIDATES = (
    Path(__file__).resolve().parent / "templates" / "logs_dashboard.html",
    Path(__file__).resolve().parent / "logs_dashboard.html",
    _BASE_DIR / "frontend" / "logs_dashboard.html",
)


def _find_dashboard_html() -> Path | None:
    for path in _TEMPLATE_CANDIDATES:
        if path.is_file():
            return path
    return None


def _require_access(request: Request) -> None:
    """Mặc định chỉ cho localhost; đặt LOGS_ALLOW_REMOTE=1 nếu muốn xem qua LAN/VPN."""
    if os.getenv("LOGS_ALLOW_REMOTE", "0").strip() == "1":
        return
    client_host = request.client.host if request.client else ""
    if client_host not in {"127.0.0.1", "::1", "localhost"}:
        raise HTTPException(
            status_code=403, detail="Telemetry dashboard is localhost-only."
        )


@router.get("/logs", response_class=HTMLResponse)
def view_logs_dashboard(request: Request) -> HTMLResponse:
    _require_access(request)
    html_path = _find_dashboard_html()
    if html_path is None:
        raise HTTPException(status_code=404, detail="Dashboard template not found.")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@router.get("/api/logs/dates")
def list_log_dates(request: Request) -> dict[str, list[str]]:
    _require_access(request)
    get_aggregator().flush_reports()
    if not DEFAULT_LOGS_DIR.is_dir():
        return {"dates": []}
    dates = sorted(
        (
            p.stem.removeprefix("summary_")
            for p in DEFAULT_LOGS_DIR.glob("summary_*.json")
            if _DATE_RE.match(p.stem.removeprefix("summary_"))
        ),
        reverse=True,
    )
    return {"dates": dates}


@router.get("/api/logs/data")
def get_log_data(
    request: Request,
    date: str | None = Query(default=None, description="YYYY-MM-DD"),
) -> dict[str, Any]:
    _require_access(request)
    target_date = date or datetime.now(_VN_TZ).strftime("%Y-%m-%d")
    if not _DATE_RE.match(target_date):
        raise HTTPException(
            status_code=400, detail="Invalid date format (expected YYYY-MM-DD)."
        )

    get_aggregator().flush_reports()
    json_path = DEFAULT_LOGS_DIR / f"summary_{target_date}.json"
    if not json_path.is_file():
        return {"date": target_date, "summary": None, "turns": []}

    try:
        return json.loads(json_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"date": target_date, "summary": None, "turns": []}
