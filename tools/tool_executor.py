from __future__ import annotations

import contextvars
import json
import logging
import re
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from cache import (
    get_user_profile_cache,
    sanitize_profile_payload,
    set_user_profile_cache,
)

from functions.knowledge import (
    RAG_MAX_TOP_K,
    format_context,
    format_images,
    format_sources,
    search_knowledge,
)
from functions.sql_queries import (
    DEFAULT_LIMIT,
    DEFAULT_UPCOMING_DAYS,
    MAX_LIMIT,
    MAX_UPCOMING_DAYS,
    check_field_availability,
    find_nearest_fields,
    get_booking_details,
    get_booking_statistics,
    get_customer_bookings,
    get_field_monthly_passes,
    get_owner_booking_detail,
    get_owner_bookings,
    get_owner_fields,
    get_owner_profile,
    get_owner_revenue_statistics,
    get_system_booking_statistics,
    get_system_bookings,
    get_upcoming_events,
    list_field_types,
    list_owners,
    search_customer,
    search_fields,
)
from utils.telemetry import get_current_tracer

logger = logging.getLogger(__name__)

DEFAULT_TOP_K = RAG_MAX_TOP_K
MAX_TOP_K = RAG_MAX_TOP_K
RAG_EMPTY_MESSAGE = "Không tìm thấy thông tin liên quan trong tài liệu hệ thống."
VALID_AUDIENCES = {"khach_hang", "chu_san", "chung"}
SOURCES_DELIMITER = "\n\n__SOURCES__\n"
IMAGES_DELIMITER = "\n\n__IMAGES__\n"

VALID_ROLES = {"customer", "chu_san", "admin"}
VALID_BOOKING_ACTIONS = {"history", "detail", "stats", "availability"}
VALID_FIELD_MODES = {"fields", "field_types", "passes", "events"}
VALID_OWNER_ACTIONS = {"profile", "fields", "bookings", "detail", "stats"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^\d{1,2}:\d{2}(?::\d{2})?$")
_OWNER_CODE_RE = re.compile(r"\b(MCS\d+)\b", re.IGNORECASE)
_FORBIDDEN_NEAREST_ARGS = frozenset(
    {
        "vido",
        "kinhdo",
        "lat",
        "lon",
        "lng",
        "latitude",
        "longitude",
        "customer_id",
        "makhach",
        "role",
    }
)

_TRUE_STRINGS = {"true", "1", "yes", "y", "có", "co", "on"}
_FALSE_STRINGS = {"false", "0", "no", "n", "không", "khong", "off", ""}
_SELF_CUSTOMER_KEYWORDS = {
    "tôi",
    "mình",
    "của tôi",
    "cá nhân",
    "hồ sơ",
    "hồ sơ cá nhân",
    "hồ sơ của tôi",
    "thông tin cá nhân",
    "thông tin của tôi",
    "tên người dùng hoặc số điện thoại",
    "tên của bạn hoặc số điện thoại của bạn",
    "tên hoặc số điện thoại",
    "self",
    "me",
}
_SELF_PLACEHOLDER_RE = re.compile(
    r"^(?:hồ sơ|thông tin|tài khoản|tên|mã|số điện thoại|email|địa chỉ)"
    r"(?:\s+(?:cá nhân|của tôi|của bạn|người dùng|hoặc|số điện thoại|email|khách hàng|khách|mã|địa chỉ|tên))*$",
    re.IGNORECASE,
)


def _json_ok(data: Any, count: int) -> str:
    return json.dumps(
        {"ok": True, "data": data, "count": count},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _json_error(message: str) -> str:
    return json.dumps(
        {"ok": False, "error": message}, ensure_ascii=False, separators=(",", ":")
    )


def _clean_str(value: Any, *, field_name: str, max_len: int = 120) -> str | None:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        raise ValueError(f"Tham số '{field_name}' không hợp lệ.")
    cleaned = str(value).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_len:
        raise ValueError(f"Tham số '{field_name}' vượt quá độ dài cho phép.")
    return cleaned


def _parse_int(
    value: Any,
    *,
    field_name: str,
    default: int | None = None,
    min_value: int | None = None,
    max_value: int | None = None,
    clamp: bool = False,
) -> int | None:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if isinstance(value, bool):
        raise ValueError(f"Tham số '{field_name}' phải là số nguyên.")
    try:
        if isinstance(value, str):
            raw = value.strip().replace(",", "").replace("_", "")
            num = int(float(raw)) if "." in raw else int(raw)
        elif isinstance(value, (int, float)):
            num = int(value)
        else:
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Tham số '{field_name}' phải là số nguyên.") from exc

    if clamp:
        if min_value is not None:
            num = max(min_value, num)
        if max_value is not None:
            num = min(max_value, num)
    else:
        if min_value is not None and num < min_value:
            raise ValueError(
                f"Tham số '{field_name}' phải lớn hơn hoặc bằng {min_value}."
            )
        if max_value is not None and num > max_value:
            raise ValueError(f"Tham số '{field_name}' không được vượt quá {max_value}.")
    return num


def _parse_bool(value: Any, *, field_name: str, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
    raise ValueError(f"Tham số '{field_name}' phải là giá trị boolean (true/false).")


def _parse_date(value: Any, *, field_name: str) -> str | None:
    cleaned = _clean_str(value, field_name=field_name, max_len=20)
    if cleaned is None:
        return None
    if not _DATE_RE.match(cleaned):
        raise ValueError(f"Tham số '{field_name}' phải có định dạng YYYY-MM-DD.")
    try:
        datetime.strptime(cleaned, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"Tham số '{field_name}' không phải ngày hợp lệ.") from exc
    return cleaned


def _reject_unknown_args(args: dict[str, Any], allowed: set[str]) -> None:
    unknown = sorted(set(args.keys()) - allowed)
    if unknown:
        raise ValueError(f"Tham số không được hỗ trợ: {', '.join(unknown)}.")


def _extract_auth(auth_context: dict[str, Any] | None) -> tuple[str, str | None] | None:
    """Validate auth_context fail-closed; returns ``(role, actor_id)`` or ``None``."""
    if not isinstance(auth_context, dict):
        return None
    role = str(auth_context.get("role") or "").strip().lower()
    if role == "owner":
        role = "chu_san"
    if role not in VALID_ROLES:
        return None
    if role == "customer":
        raw_cid = auth_context.get("customer_id")
        cid = (
            str(raw_cid).strip().upper()
            if raw_cid is not None and str(raw_cid).strip()
            else None
        )
        if not cid:
            return None
        return role, cid
    if role == "chu_san":
        raw_oid = auth_context.get("ma_chu_san") or auth_context.get("owner_id")
        oid = (
            str(raw_oid).strip().upper()
            if raw_oid is not None and str(raw_oid).strip()
            else None
        )
        if not oid:
            return None
        return role, oid
    return role, None


# --------------------------------------------------------------------------- #
# RAG Tool Handler (unchanged behavior & SOURCES_DELIMITER)
# --------------------------------------------------------------------------- #
def _handle_search_knowledge(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    audience: str | None = None,
    *,
    auth_context: dict[str, Any] | None = None,
) -> str:
    clean_query = str(query or "").strip()
    if not clean_query:
        return "Thiếu từ khóa tra cứu (query)."

    auth = _extract_auth(auth_context)
    is_admin = auth is not None and auth[0] == "admin"

    # Chuẩn hóa top_k phòng trường hợp LLM truyền chuỗi "5" hoặc số quá lớn
    safe_top_k = max(1, min(int(top_k), MAX_TOP_K))
    allowed_audiences = (VALID_AUDIENCES | {"admin"}) if is_admin else VALID_AUDIENCES
    safe_audience = audience if audience in allowed_audiences else None
    # Keep public owner policy lookup working for guests (auth is None),
    # while preventing a logged-in customer or owner from being misrouted to the opposite audience.
    if auth is not None and auth[0] == "customer" and safe_audience == "chu_san":
        safe_audience = "khach_hang"
    elif auth is not None and auth[0] == "chu_san" and safe_audience == "khach_hang":
        safe_audience = "chu_san"

    results = search_knowledge(
        query=clean_query,
        top_k=safe_top_k,
        audience=safe_audience,
        allow_private=is_admin,
        hybrid=True,
        expand=True,
    )
    if not results:
        return RAG_EMPTY_MESSAGE

    context = format_context(
        results,
        include_sources=False,
        strip_article_numbers=True,
    )
    sources = format_sources(results)
    images = format_images(results)
    out = context
    if images:
        img_lines = "\n".join(f"{title}\t{url}" for title, url in images)
        out = f"{out}{IMAGES_DELIMITER}{img_lines}"
    if sources:
        out = f"{out}{SOURCES_DELIMITER}{sources}"
    return out


# --------------------------------------------------------------------------- #
# SQL Tool Handlers (compact JSON output, no SOURCES_DELIMITER)
# --------------------------------------------------------------------------- #
def _handle_search_fields(
    args: dict[str, Any],
    auth_context: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> str:
    del auth_context  # Public catalog data
    _reject_unknown_args(
        args,
        {
            "mode",
            "keyword",
            "field_type",
            "max_price",
            "status",
            "include_rules",
            "include_events",
            "days_ahead",
            "date_from",
            "date_to",
            "sort_by",
            "limit",
        },
    )
    mode = (_clean_str(args.get("mode"), field_name="mode") or "fields").lower()
    if mode not in VALID_FIELD_MODES:
        return _json_error(
            "Tham số 'mode' phải là một trong: fields, field_types, passes, events."
        )

    keyword = _clean_str(args.get("keyword"), field_name="keyword")
    limit = _parse_int(
        args.get("limit"),
        field_name="limit",
        default=DEFAULT_LIMIT,
        min_value=1,
        max_value=MAX_LIMIT,
        clamp=True,
    )

    if mode == "field_types":
        types = list_field_types(db_path=db_path)
        return _json_ok(types, len(types))

    if mode == "passes":
        if not keyword:
            return _json_error(
                "Vui lòng cung cấp tên sân (keyword) để tra cứu vé tháng."
            )
        passes = get_field_monthly_passes(
            field_name=keyword,
            limit=limit or DEFAULT_LIMIT,
            db_path=db_path,
        )
        return _json_ok(passes, len(passes))

    if mode == "events":
        days_ahead = _parse_int(
            args.get("days_ahead"),
            field_name="days_ahead",
            default=DEFAULT_UPCOMING_DAYS,
            min_value=1,
            max_value=MAX_UPCOMING_DAYS,
            clamp=True,
        )
        ev_field_type = _clean_str(args.get("field_type"), field_name="field_type")
        ev_date_from = _clean_str(args.get("date_from"), field_name="date_from")
        ev_date_to = _clean_str(args.get("date_to"), field_name="date_to")
        events = get_upcoming_events(
            field_keyword=keyword,
            field_type=ev_field_type,
            days_ahead=days_ahead or DEFAULT_UPCOMING_DAYS,
            date_from=ev_date_from,
            date_to=ev_date_to,
            limit=limit or DEFAULT_LIMIT,
            db_path=db_path,
        )
        return _json_ok(events, len(events))

    field_type = _clean_str(args.get("field_type"), field_name="field_type")
    max_price = _parse_int(args.get("max_price"), field_name="max_price", min_value=0)
    status = _clean_str(args.get("status"), field_name="status")
    include_rules = _parse_bool(
        args.get("include_rules"), field_name="include_rules", default=False
    )
    include_events = _parse_bool(
        args.get("include_events"), field_name="include_events", default=False
    )
    sort_by = _clean_str(args.get("sort_by"), field_name="sort_by")

    rows = search_fields(
        keyword=keyword,
        field_type=field_type,
        max_price=max_price,
        status=status,
        include_rules=include_rules,
        include_events=include_events,
        sort_by=sort_by,
        limit=limit or DEFAULT_LIMIT,
        db_path=db_path,
    )
    total_matching = len(rows)
    for item in rows:
        tm = item.pop("_TotalMatching", None)
        if isinstance(tm, int) and tm > total_matching:
            total_matching = tm
    payload: dict[str, Any] = {
        "ok": True,
        "count": len(rows),
        "data": rows,
    }
    if total_matching > len(rows):
        payload["total_matching"] = total_matching
    sort_norm = str(sort_by or "").lower()
    if sort_norm == "price_asc" and rows:
        top = rows[0]
        if top.get("GiaTheoGio") is not None:
            payload["cheapest_field"] = {
                "TenSan": top.get("TenSan"),
                "GiaTheoGio": top.get("GiaTheoGio"),
            }
    elif sort_norm == "price_desc" and rows:
        top = rows[0]
        if top.get("GiaTheoGio") is not None:
            payload["most_expensive_field"] = {
                "TenSan": top.get("TenSan"),
                "GiaTheoGio": top.get("GiaTheoGio"),
            }
    if len(payload) > 3:
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return _json_ok(rows, len(rows))


def _handle_get_bookings(
    args: dict[str, Any],
    auth_context: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> str:
    _reject_unknown_args(
        args,
        {
            "action",
            "field_id",
            "date",
            "customer_id",
            "booking_id",
            "status",
            "date_from",
            "date_to",
            "limit",
        },
    )
    action = (_clean_str(args.get("action"), field_name="action") or "").lower()
    if action not in VALID_BOOKING_ACTIONS:
        return _json_error(
            "Tham số 'action' phải là một trong: history, detail, stats, availability."
        )

    # Public availability check (reads v_ai_lich_ban with zero customer PII)
    if action == "availability":
        field_id = _clean_str(args.get("field_id"), field_name="field_id", max_len=100)
        usage_date = _parse_date(
            args.get("date") or args.get("date_from"), field_name="date"
        )
        if not field_id:
            return _json_error(
                "Thiếu tham số 'field_id' (mã hoặc tên sân) để kiểm tra lịch trống."
            )
        if not usage_date:
            return _json_error(
                "Thiếu tham số 'date' (YYYY-MM-DD) để kiểm tra lịch trống."
            )
        avail = check_field_availability(
            field_id_or_name=field_id, usage_date=usage_date, db_path=db_path
        )
        if avail is None:
            return _json_error("Không tìm thấy sân phù hợp để kiểm tra lịch trống.")
        return _json_ok(avail, len(avail["KhungGioDaDat"]))

    auth = _extract_auth(auth_context)
    if auth is None:
        return _json_error("Yêu cầu xác thực để tra cứu thông tin đặt sân.")
    role, current_cid = auth

    req_cid = _clean_str(args.get("customer_id"), field_name="customer_id", max_len=50)
    booking_id = _clean_str(args.get("booking_id"), field_name="booking_id", max_len=50)
    status = _clean_str(args.get("status"), field_name="status", max_len=50)
    date_from = _parse_date(args.get("date_from"), field_name="date_from")
    date_to = _parse_date(args.get("date_to"), field_name="date_to")
    if date_from and date_to and date_from > date_to:
        return _json_error("Tham số 'date_from' không được lớn hơn 'date_to'.")

    limit = _parse_int(
        args.get("limit"),
        field_name="limit",
        default=DEFAULT_LIMIT,
        min_value=1,
        max_value=MAX_LIMIT,
        clamp=True,
    )

    if role == "chu_san":
        assert current_cid is not None
        if req_cid:
            return _json_error(
                "Chủ sân chỉ có quyền xem dữ liệu đặt sân thuộc các sân của chính mình."
            )
        field_filter = _clean_str(
            args.get("field_id"), field_name="field_id", max_len=100
        )
        if action == "history":
            rows = get_owner_bookings(
                owner_id=current_cid,
                field_id=field_filter,
                status=status,
                date_from=date_from,
                date_to=date_to,
                limit=limit or DEFAULT_LIMIT,
                db_path=db_path,
            )
            return _json_ok(rows, len(rows))
        if action == "detail":
            if not booking_id:
                return _json_error("Thiếu tham số 'booking_id' khi action='detail'.")
            detail = get_owner_booking_detail(
                owner_id=current_cid,
                booking_id=booking_id,
                db_path=db_path,
            )
            if detail is None:
                return _json_error(
                    "Không tìm thấy phiếu đặt sân thuộc phạm vi quản lý của bạn."
                )
            return _json_ok(detail, 1)
        stats = get_owner_revenue_statistics(
            owner_id=current_cid,
            date_from=date_from,
            date_to=date_to,
            db_path=db_path,
        )
        if stats is None:
            return _json_error("Không tìm thấy thông tin thống kê cho chủ sân này.")
        return _json_ok(stats, 1)

    if role == "customer":
        assert current_cid is not None
        if req_cid and req_cid.casefold() != current_cid.casefold():
            return _json_error("Bạn chỉ có quyền xem dữ liệu đặt sân của chính mình.")
        effective_cid: str | None = current_cid
    else:
        effective_cid = req_cid

    if action == "history":
        if effective_cid:
            rows = get_customer_bookings(
                customer_id=effective_cid,
                status=status,
                date_from=date_from,
                date_to=date_to,
                limit=limit or DEFAULT_LIMIT,
                db_path=db_path,
            )
            return _json_ok(rows, len(rows))
        # admin system-wide history
        rows = get_system_bookings(
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=limit or DEFAULT_LIMIT,
            db_path=db_path,
        )
        return _json_ok(rows, len(rows))

    if action == "detail":
        if not booking_id:
            return _json_error("Thiếu tham số 'booking_id' khi action='detail'.")
        detail = get_booking_details(
            booking_id=booking_id,
            customer_id=effective_cid if role == "customer" else req_cid,
            db_path=db_path,
        )
        if detail is None:
            return _json_error(
                "Không tìm thấy phiếu đặt sân hoặc bạn không có quyền truy cập."
            )
        return _json_ok(detail, 1)

    # action == "stats"
    if effective_cid:
        stats = get_booking_statistics(customer_id=effective_cid, db_path=db_path)
        if stats is None:
            return _json_error("Không tìm thấy thông tin thống kê cho khách hàng này.")
        return _json_ok(stats, 1)
    # admin system-wide statistics
    sys_stats = get_system_booking_statistics(
        date_from=date_from, date_to=date_to, db_path=db_path
    )
    return _json_ok(sys_stats, 1)


_VERIFIED_WEB_SESSION_VAR: contextvars.ContextVar[tuple[str, str] | None] = (
    contextvars.ContextVar("verified_web_session", default=None)
)


@contextmanager
def bind_verified_user_session(role: str | None, user_id: str | None) -> Iterator[None]:
    """Bind a server-verified Web HttpOnly session (role, user_id) for Redis profile read-through."""
    token = _VERIFIED_WEB_SESSION_VAR.set(
        (role, user_id.upper()) if role in {"customer", "chu_san"} and user_id else None
    )
    try:
        yield
    finally:
        _VERIFIED_WEB_SESSION_VAR.reset(token)


def _handle_search_customer(
    args: dict[str, Any],
    auth_context: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> str:
    auth = _extract_auth(auth_context)
    if auth is None:
        return _json_error("Vui lòng đăng nhập để xem thông tin cá nhân.")
    role, current_cid = auth

    _reject_unknown_args(args, {"keyword", "customer_id", "phone", "limit"})
    keyword = _clean_str(args.get("keyword"), field_name="keyword")
    req_cid = _clean_str(args.get("customer_id"), field_name="customer_id", max_len=50)
    phone = _clean_str(args.get("phone"), field_name="phone", max_len=30)
    limit = _parse_int(
        args.get("limit"),
        field_name="limit",
        default=DEFAULT_LIMIT,
        min_value=1,
        max_value=MAX_LIMIT,
        clamp=True,
    )

    if role == "chu_san":
        return _json_error(
            "Chủ sân không có quyền tra cứu trực tiếp hồ sơ khách hàng toàn hệ thống."
        )

    if role == "customer":
        assert current_cid is not None
        if req_cid and req_cid.casefold() != current_cid.casefold():
            return _json_error("Bạn chỉ có quyền xem hồ sơ cá nhân của chính mình.")
        if keyword and (
            keyword.casefold() in _SELF_CUSTOMER_KEYWORDS
            or _SELF_PLACEHOLDER_RE.match(keyword)
        ):
            keyword = None
        if keyword or phone:
            return _json_error("Bạn không có quyền tìm kiếm thông tin khách hàng khác.")
        verified = _VERIFIED_WEB_SESSION_VAR.get()
        if verified == ("customer", current_cid):
            cached = get_user_profile_cache("customer", current_cid)
            if cached is not None:
                return _json_ok(cached, 1)
        rows = search_customer(customer_id=current_cid, limit=1, db_path=db_path)
        if not rows:
            return _json_error("Không tìm thấy hồ sơ khách hàng.")
        safe_profile = sanitize_profile_payload("customer", rows[0]) or rows[0]
        if verified == ("customer", current_cid):
            set_user_profile_cache("customer", current_cid, safe_profile)
        return _json_ok(safe_profile, 1)

    if not any((keyword, req_cid, phone)):
        return _json_error(
            "Cần cung cấp ít nhất một tiêu chí: customer_id, keyword hoặc phone."
        )
    rows = search_customer(
        keyword=keyword,
        customer_id=req_cid,
        phone=phone,
        limit=limit or DEFAULT_LIMIT,
        db_path=db_path,
    )
    return _json_ok(rows, len(rows))


def _handle_get_owner_info(
    args: dict[str, Any],
    auth_context: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Owner tool: strictly self-scoped for ``chu_san``; full read access for ``admin``."""
    auth = _extract_auth(auth_context)
    if auth is None or auth[0] not in {"chu_san", "admin"}:
        return _json_error("Bạn không có quyền truy cập thông tin nội bộ của chủ sân.")
    role, actor_id = auth
    is_admin = role == "admin"

    if not is_admin:
        if not actor_id:
            return _json_error("Bạn không có quyền truy cập thông tin nội bộ của chủ sân.")
        # Never allow LLM to pass or override ma_chu_san / owner_id for non-admin owners
        if "ma_chu_san" in args or "owner_id" in args:
            return _json_error(
                "Bạn chỉ có quyền xem thông tin và doanh thu thuộc phạm vi chủ sân của chính mình."
            )

    allowed_args = {
        "action",
        "keyword",
        "field_id",
        "booking_id",
        "status",
        "date_from",
        "date_to",
        "limit",
    }
    if is_admin:
        allowed_args.update({"ma_chu_san", "owner_id"})
    _reject_unknown_args(args, allowed_args)

    action = (_clean_str(args.get("action"), field_name="action") or "").lower()
    if action not in VALID_OWNER_ACTIONS:
        return _json_error(
            "Tham số 'action' phải là một trong: profile, fields, bookings, detail, stats."
        )

    keyword = _clean_str(args.get("keyword"), field_name="keyword")
    field_id = _clean_str(args.get("field_id"), field_name="field_id", max_len=100)
    booking_id = _clean_str(args.get("booking_id"), field_name="booking_id", max_len=50)
    status = _clean_str(args.get("status"), field_name="status", max_len=50)
    date_from = _parse_date(args.get("date_from"), field_name="date_from")
    date_to = _parse_date(args.get("date_to"), field_name="date_to")
    if date_from and date_to and date_from > date_to:
        return _json_error("Tham số 'date_from' không được lớn hơn 'date_to'.")

    current_owner_id: str | None = actor_id if not is_admin else None
    if is_admin:
        raw_oid = _clean_str(
            args.get("ma_chu_san") or args.get("owner_id"),
            field_name="ma_chu_san",
            max_len=32,
        )
        if raw_oid:
            current_owner_id = raw_oid.upper()
        elif keyword:
            m_oid = _OWNER_CODE_RE.search(keyword)
            if m_oid:
                current_owner_id = m_oid.group(1).upper()
                if keyword.strip().upper() == current_owner_id:
                    keyword = None
            elif action in {"fields", "bookings", "stats"}:
                # Allow Admin to query owner fields/bookings/revenue by owner name (e.g. 'Minh Anh')
                matched_owners = list_owners(keyword=keyword, limit=5, db_path=db_path)
                if len(matched_owners) == 1:
                    current_owner_id = str(matched_owners[0]["MaChuSan"]).upper()
                    keyword = None
                elif len(matched_owners) > 1:
                    choices = ", ".join(
                        f"{o.get('TenChuSan')} ({o.get('MaChuSan')})" for o in matched_owners
                    )
                    return _json_error(
                        f"Tìm thấy nhiều chủ sân khớp '{keyword}': {choices}. "
                        "Vui lòng chỉ định rõ 'ma_chu_san'."
                    )
    else:
        for text_val in (keyword, field_id):
            if text_val:
                for match in _OWNER_CODE_RE.finditer(text_val):
                    if match.group(1).upper() != current_owner_id:
                        return _json_error(
                            "Bạn chỉ có quyền xem thông tin và doanh thu thuộc phạm vi chủ sân của chính mình."
                        )

    limit = _parse_int(
        args.get("limit"),
        field_name="limit",
        default=DEFAULT_LIMIT,
        min_value=1,
        max_value=MAX_LIMIT,
        clamp=True,
    )

    if action == "profile":
        if is_admin and not current_owner_id:
            owners = list_owners(
                keyword=keyword,
                limit=limit or DEFAULT_LIMIT,
                db_path=db_path,
            )
            return _json_ok(owners, len(owners))
        assert current_owner_id is not None
        verified = _VERIFIED_WEB_SESSION_VAR.get()
        if not is_admin and verified == ("chu_san", current_owner_id):
            cached = get_user_profile_cache("chu_san", current_owner_id)
            if cached is not None:
                return _json_ok(cached, 1)
        profile = get_owner_profile(owner_id=current_owner_id, db_path=db_path)
        if profile is None:
            return _json_error("Không tìm thấy hồ sơ chủ sân.")
        safe_profile = sanitize_profile_payload("chu_san", profile) or profile
        if not is_admin and verified == ("chu_san", current_owner_id):
            set_user_profile_cache("chu_san", current_owner_id, safe_profile)
        return _json_ok(safe_profile, 1)

    if is_admin and not current_owner_id:
        if action == "detail" and booking_id:
            detail = get_booking_details(booking_id=booking_id, db_path=db_path)
            if detail is None:
                return _json_error("Không tìm thấy phiếu đặt sân.")
            return _json_ok(detail, 1)
        return _json_error(
            "Vui lòng cung cấp 'ma_chu_san' (vd MCS01) để xem sân, lịch đặt hoặc doanh thu của một chủ sân cụ thể; "
            "hoặc dùng action='profile' để xem danh sách chủ sân."
        )

    assert current_owner_id is not None
    if action == "fields":
        rows = get_owner_fields(
            owner_id=current_owner_id,
            keyword=keyword,
            status=status,
            limit=limit or DEFAULT_LIMIT,
            db_path=db_path,
        )
        return _json_ok(rows, len(rows))

    if action == "bookings":
        rows = get_owner_bookings(
            owner_id=current_owner_id,
            field_id=field_id or keyword,
            status=status,
            date_from=date_from,
            date_to=date_to,
            limit=limit or DEFAULT_LIMIT,
            db_path=db_path,
        )
        return _json_ok(rows, len(rows))

    if action == "detail":
        if not booking_id:
            return _json_error("Thiếu tham số 'booking_id' khi action='detail'.")
        detail = get_owner_booking_detail(
            owner_id=current_owner_id,
            booking_id=booking_id,
            db_path=db_path,
        )
        if detail is None:
            return _json_error(
                "Không tìm thấy phiếu đặt sân thuộc phạm vi quản lý của bạn."
            )
        return _json_ok(detail, 1)

    stats = get_owner_revenue_statistics(
        owner_id=current_owner_id,
        date_from=date_from,
        date_to=date_to,
        db_path=db_path,
    )
    if stats is None:
        return _json_error("Không tìm thấy thống kê doanh thu cho chủ sân này.")
    return _json_ok(stats, 1)


def _parse_time_hhmm(value: Any, *, field_name: str) -> str | None:
    cleaned = _clean_str(value, field_name=field_name, max_len=10)
    if cleaned is None:
        return None
    if not _TIME_RE.match(cleaned):
        raise ValueError(f"Tham số '{field_name}' phải có định dạng HH:MM.")
    parts = cleaned.split(":")
    hours, minutes = int(parts[0]), int(parts[1])
    if not (0 <= hours <= 24 and 0 <= minutes < 60) or (hours == 24 and minutes != 0):
        raise ValueError(f"Tham số '{field_name}' không phải khung giờ hợp lệ.")
    return f"{hours:02d}:{minutes:02d}"


def _handle_tim_san_gan_nhat(
    args: dict[str, Any],
    auth_context: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> str:
    """Find nearest open fields using ONLY the authenticated customer's stored coordinates."""
    auth = _extract_auth(auth_context)
    if auth is None:
        return _json_error(
            "Vui lòng đăng nhập tài khoản khách hàng để tìm sân gần vị trí của bạn."
        )
    role, current_cid = auth
    if role == "admin":
        che_do_pre = (_clean_str(args.get("che_do"), field_name="che_do") or "gan_nhau").lower()
        if che_do_pre == "gan_toi":
            return _json_error(
                "Tài khoản Admin không có tọa độ cá nhân; vui lòng dùng chế độ tìm cụm sân gần nhau ('gan_nhau') hoặc tìm theo quận/khu vực."
            )
    elif role != "customer" or not current_cid:
        return _json_error(
            "Tính năng tìm sân gần vị trí của tôi chỉ áp dụng cho tài khoản khách hàng đã đăng nhập."
        )

    for key in args:
        if str(key).strip().lower() in _FORBIDDEN_NEAREST_ARGS:
            return _json_error(
                "Tọa độ và mã khách hàng luôn được lấy trực tiếp từ phiên đăng nhập, không thể tự truyền."
            )

    _reject_unknown_args(
        args,
        {"dich_vu", "loai_san", "ngay", "gio_bat_dau", "gio_ket_thuc", "che_do", "limit"},
    )
    dich_vu = _clean_str(args.get("dich_vu"), field_name="dich_vu")
    loai_san = _clean_str(args.get("loai_san"), field_name="loai_san")
    ngay = _parse_date(args.get("ngay"), field_name="ngay")
    gio_bat_dau = _parse_time_hhmm(args.get("gio_bat_dau"), field_name="gio_bat_dau")
    gio_ket_thuc = _parse_time_hhmm(args.get("gio_ket_thuc"), field_name="gio_ket_thuc")
    che_do = (_clean_str(args.get("che_do"), field_name="che_do") or "gan_toi").lower()
    if che_do not in {"gan_toi", "gan_nhau"}:
        return _json_error("Tham số 'che_do' phải là 'gan_toi' hoặc 'gan_nhau'.")
    limit = _parse_int(
        args.get("limit"),
        field_name="limit",
        default=DEFAULT_LIMIT,
        min_value=1,
        max_value=MAX_LIMIT,
        clamp=True,
    )

    rows = find_nearest_fields(
        customer_id=current_cid,
        dich_vu=dich_vu,
        loai_san=loai_san,
        ngay=ngay,
        gio_bat_dau=gio_bat_dau,
        gio_ket_thuc=gio_ket_thuc,
        che_do=che_do,
        limit=limit or DEFAULT_LIMIT,
        db_path=db_path,
    )
    return _json_ok(rows, len(rows))


SQL_TOOL_REGISTRY = {
    "search_fields": _handle_search_fields,
    "get_bookings": _handle_get_bookings,
    "search_customer": _handle_search_customer,
    "get_owner_info": _handle_get_owner_info,
    "tim_san_gan_nhat": _handle_tim_san_gan_nhat,
}

# Bảng ánh xạ tên tool -> hàm xử lý
TOOL_REGISTRY = {
    "search_knowledge": _handle_search_knowledge,
    **SQL_TOOL_REGISTRY,
}


def _record_sql_telemetry(raw_json: str) -> None:
    tracer = get_current_tracer()
    if tracer is None:
        return
    try:
        payload = json.loads(raw_json)
        if isinstance(payload, dict) and payload.get("ok") is True:
            tracer.record_sql_execution(
                ok=True, row_count=int(payload.get("count") or 0)
            )
        else:
            tracer.record_sql_execution(ok=False)
    except Exception:
        tracer.record_sql_execution(ok=False)


def execute_tool(
    name: str,
    arguments: dict[str, Any] | str | None,
    auth_context: dict[str, Any] | None = None,
    *,
    db_path: str | Path | None = None,
) -> str:
    """Thực thi tool theo tên và trả kết quả dạng chuỗi cho LLM."""
    if name == "search_knowledge":
        args: Any = arguments
        if args is None:
            args = {}
        elif isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                return "Lỗi tham số khi gọi 'search_knowledge': JSON không hợp lệ."
        if not isinstance(args, dict):
            return "Lỗi tham số khi gọi 'search_knowledge': tham số phải là object."
        safe_args = {
            k: v for k, v in args.items() if k not in {"auth_context", "allow_private"}
        }
        try:
            return str(_handle_search_knowledge(**safe_args, auth_context=auth_context))
        except (TypeError, ValueError) as exc:
            logger.warning("LLM truyền sai tham số cho %s(%s): %s", name, args, exc)
            return f"Lỗi tham số khi gọi '{name}': {exc}"
        except Exception:
            logger.exception("Lỗi khi thực thi tool %s", name)
            return "Không thể tra cứu tài liệu hệ thống lúc này. Vui lòng thử lại sau."

    sql_handler = SQL_TOOL_REGISTRY.get(name)
    if sql_handler is None:
        return _json_error(f"Tool '{name}' không tồn tại.")

    parsed_args: Any = arguments
    if parsed_args is None:
        parsed_args = {}
    elif isinstance(parsed_args, str):
        try:
            parsed_args = json.loads(parsed_args) if parsed_args.strip() else {}
        except json.JSONDecodeError:
            _record_sql_telemetry("")
            return _json_error("Tham số truyền vào không phải JSON hợp lệ.")

    if not isinstance(parsed_args, dict):
        _record_sql_telemetry("")
        return _json_error("Tham số truyền vào phải là JSON object.")

    try:
        raw_out = sql_handler(parsed_args, auth_context=auth_context, db_path=db_path)
        _record_sql_telemetry(raw_out)
        return raw_out
    except ValueError as exc:
        logger.warning("Tham số không hợp lệ cho SQL tool %s: %s", name, exc)
        _record_sql_telemetry("")
        return _json_error(str(exc))
    except Exception:
        logger.exception("Lỗi hệ thống khi thực thi SQL tool %s", name)
        _record_sql_telemetry("")
        return _json_error("Không thể truy vấn dữ liệu lúc này. Vui lòng thử lại sau.")
