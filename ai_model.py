from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from typing import Any

import ollama

from cache import HybridResponseCache, get_cache_stats, get_hybrid_cache
from functions.table_formatter import format_sql_tool_tables
from tools.tool_definitions import TOOLS, get_tools_for_route
from tools.tool_executor import RAG_EMPTY_MESSAGE, SOURCES_DELIMITER, execute_tool
from utils.telemetry import RequestTracer, bind_tracer, get_current_tracer

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int, *, min_value: int = 1) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return max(min_value, int(raw.strip()))
    except ValueError:
        return default


MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct").strip() or "qwen3:4b-instruct"
OLLAMA_NUM_CTX = _env_int("OLLAMA_NUM_CTX", 8192, min_value=1024)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "15m").strip() or "15m"
OLLAMA_NUM_PREDICT = _env_int("OLLAMA_NUM_PREDICT", 400, min_value=64)
OLLAMA_NUM_PREDICT_HYBRID = _env_int("OLLAMA_NUM_PREDICT_HYBRID", 480, min_value=128)
MAX_HISTORY_TURNS = _env_int("MAX_HISTORY_TURNS", 6, min_value=1)

CACHEABLE_TOOLS: frozenset[str] = frozenset({"search_knowledge"})
_UNCACHEABLE_ANSWER_PHRASES: tuple[str, ...] = (
    "không tìm thấy thông tin liên quan",
    "xin lỗi, hệ thống AI hiện đang tạm gián đoạn",
    "xin lỗi, tôi chưa thể hoàn thành yêu cầu",
    "không thể tra cứu tài liệu hệ thống lúc này",
    "lỗi tham số khi gọi",
    "thiếu từ khóa tra cứu",
)

GREETINGS = {
    "xin chào",
    "xin chào bạn",
    "chào",
    "chào bạn",
    "chào shop",
    "chào ad",
    "hello",
    "hello bạn",
    "hi",
    "hi bạn",
    "cảm ơn",
    "cảm ơn bạn",
    "ok",
    "tạm biệt",
    "bye",
    "goodbye",
    "exit",
    "quit",
}

_STRONG_SQL_LOOKUP_RE = re.compile(
    r"(?:\b(?:sb|pd|kh|mcs)\d+\b|tìm sân|danh sách sân|có những sân|sân nào|sân của tôi|các sân của tôi|"
    r"gần tôi|gần nhất|gần đây|gần khu vực tôi|gần vị trí|"
    r"loại sân|vé tháng|nội quy(?: riêng)?(?: của)? sân|điều khoản riêng|quy định riêng|"
    r"sự kiện|còn trống|(?:kiểm tra|xem|tra|hỏi)\s+(?:giúp\s+tôi\s+)?lịch trống|lịch trống\s+(?:của\s+)?sân|"
    r"khung giờ trống|đang mở|đã đóng|"
    r"lịch sử đặt|đơn đặt của tôi|xem phiếu|chi tiết phiếu|phiếu đặt|mã phiếu|"
    r"thống kê|tổng tiền|doanh thu|hồ sơ|thông tin khách|thông tin cá nhân của tôi|thông tin của tôi|thông tin chủ sân|mã số thuế|\bmst\b|số điện thoại|chusan|chủ sân bí mật)",
    re.IGNORECASE,
)

_SQL_INTENT_RE = re.compile(
    r"(?:sân bóng|sân cầu lông|sân pickleball|sân tennis|sân bóng rổ|sân bơi|sân golf)",
    re.IGNORECASE,
)

_RAG_POLICY_RE = re.compile(
    r"(?:điều khoản|chính sách|quy định|hoàn tiền|hoàn lại tiền|hủy đơn|hủy đặt|hủy lịch|hủy sân|"
    r"đổi lịch|đổi ngày|đổi giờ|đặt cọc|đến muộn|thời tiết|mưa lớn|giông bão|khiếu nại|"
    r"đối soát|hoa hồng|phí dịch vụ|phí đăng ký|thu phí|bảo mật|dữ liệu cá nhân|"
    r"thông tin cá nhân|bảo vệ|sở hữu trí tuệ|nghiêm cấm|vai trò|trung gian|trùng lịch|"
    r"định kỳ|bảo lưu|chuyển buổi|đánh giá|tài khoản|tranh chấp|chờ xác nhận|niêm yết|"
    r"thanh toán trực tiếp|khóa khung giờ|chủ sân có được|chủ sân có thể|"
    r"alobooking|cung cấp những dịch vụ|quản lý sân|chịu trách nhiệm|chất lượng dịch vụ|"
    r"trí tuệ nhân tạo|\bai\b|chatbot|công cụ tự động|cookie|local storage|"
    r"gặp lỗi|gián đoạn|tạm ngừng|chuyển khoản|xác minh|giấy tờ|xét duyệt|"
    r"đăng tải|quảng bá|giới thiệu sân|thu hút khách|thông báo qua đâu|"
    r"gặp sự cố|không thể phục vụ|sát giờ|bồi thường|phản ánh|"
    r"lâu hơn thời gian|không thông báo trước|không thể đến sân|"
    r"truy cập và sử dụng|quên mật khẩu|truy cập trái phép|đặt sân cố định|"
    r"lấy thông tin sân|tiện ích và thông tin|được xác nhận thành công|"
    r"nhận được tiền|thay đổi thông tin sân|cập nhật thông tin sân|cập nhật như thế nào|thông tin liên hệ|"
    r"thanh toán toàn bộ|tiền thuê sân|"
    r"bảng lương|lương cơ bản|lương nhân viên|tổng thu nhập|phụ cấp|tài liệu nội bộ)",
    re.IGNORECASE,
)

# High-precision policy triggers used for compound RAG+SQL safety net (never fires on pure SQL)
_MIXED_RAG_POLICY_RE = re.compile(
    r"(?:chính sách|quy định|hoàn tiền|hoàn lại tiền|hủy đơn|hủy đặt|hủy lịch|hủy sân|"
    r"đổi lịch|đổi ngày|đổi giờ|đặt cọc|đến muộn|thời tiết|mưa lớn|giông bão|khiếu nại|"
    r"đối soát|hoa hồng|phí dịch vụ|phí đăng ký|thu phí|bảo mật|dữ liệu cá nhân|"
    r"thông tin cá nhân|sở hữu trí tuệ|nghiêm cấm|vai trò|trung gian|trùng lịch|"
    r"định kỳ|bảo lưu|chuyển buổi|đăng ký tài khoản|tranh chấp|chờ xác nhận|niêm yết|"
    r"thanh toán trực tiếp|khóa khung giờ|chủ sân có được|chủ sân có thể)",
    re.IGNORECASE,
)

# Platform how-to / feature / policy questions that must route to RAG, never SQL tools
_PLATFORM_HOWTO_RE = re.compile(
    r"(?:làm thế nào để|bằng cách nào|"
    r"tôi có thể\s+(?:tìm kiếm sân|xem hình ảnh|xem lịch sử giao dịch|đăng ký|đặt sân cố định|thiết lập|thanh toán|thay đổi|truy cập|gửi|quản lý)|"
    r"bảng đối soát\s+ở đâu|ở đâu\s*\??$|"
    r"website\s+(?:alobooking\.com\s+)?(?:là gì|lấy thông tin|có trực tiếp|có thu phí|có sử dụng)|"
    r"nền tảng có hỗ trợ)",
    re.IGNORECASE,
)

_EXPLICIT_ENTITY_RE = re.compile(
    r"(?:\b(?:sb|pd|kh|mcs)\d+\b|\b\d{4}-\d{2}-\d{2}\b)",
    re.IGNORECASE,
)

_FOLLOWUP_RE = re.compile(
    r"(?:^(?:vậy|thế|còn|nhưng|nếu vậy|thế còn)\b|\b(?:(?<!sau\s)đó|này|ấy|kia|thì sao|như vậy|của nó|sân đó|sân này|phiếu đó|phiếu này|bên kia)\b)",
    re.IGNORECASE,
)

_CONCISE_STYLE_RULE = "Trả lời thẳng vào trọng tâm, ngắn gọn, ưu tiên liệt kê ý chính hoặc bảng Markdown gọn thay vì diễn giải dài dòng."

_SYSTEM_PROMPT_DIRECT = (
    "Bạn là trợ lý ảo của nền tảng đặt sân thể thao ALObooking.com. "
    "Chào hỏi/cảm ơn ngắn gọn, thân thiện. Nếu câu hỏi ngoài phạm vi đặt sân, từ chối lịch sự. "
    f"{_CONCISE_STYLE_RULE}"
)

_SYSTEM_PROMPT_RAG = (
    "Bạn là trợ lý ảo ALObooking.com. BẮT BUỘC gọi `search_knowledge` cho mọi câu hỏi về chính sách, "
    "điều khoản, quy định, hướng dẫn hoặc tài liệu nội bộ (tự viết lại `query` độc lập nếu hỏi nối tiếp).\n"
    "Quy tắc: Chỉ dùng dữ liệu từ kết quả tra cứu; KHÔNG ghi số Điều/Khoản hay 'Theo Điều...'; "
    "KHÔNG tự ghi tên file hay mục 'Nguồn:'; KHÔNG nhắc tên tool kỹ thuật. "
    "Văn bản từ OCR có thể lỗi dấu nhẹ, dựa ngữ cảnh để hiểu đúng số liệu. "
    'Nếu không có thông tin phù hợp, trả lời đúng câu: "Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống." '
    f"{_CONCISE_STYLE_RULE}"
)

_SQL_ROLE_GUIDES: dict[str, str] = {
    "KhachHang": (
        "Phạm vi dữ liệu (Khách hàng — views: v_ai_san, v_ai_lich_ban, v_ai_phieu_dat, v_ai_khach_hang cá nhân): "
        "`search_fields` (tìm sân/loại sân/vé tháng/sự kiện; chỉ đặt `include_rules=true` khi hỏi nội quy riêng sân), "
        "`tim_san_gan_nhat` (tìm sân gần vị trí khách; trả bảng Markdown: Tên sân | Địa chỉ | Giờ mở cửa | Giá/giờ | Khoảng cách), "
        "`get_bookings` (lịch trống `availability`, lịch sử `history`, chi tiết `detail`, thống kê `stats`), "
        "`search_customer` (bỏ trống tham số khi xem hồ sơ bản thân)."
    ),
    "ChuSan": (
        "Phạm vi dữ liệu (Chủ sân — views: v_ai_chu_san, v_ai_san_chu_san, v_ai_phieu_dat_chu_san): "
        "`get_owner_info` (hồ sơ `profile`, sân của tôi `fields`, lịch đặt `bookings`, chi tiết `detail`, doanh thu `stats`; "
        "KHÔNG tự truyền mã chủ sân), `search_fields` (tra cứu sân công khai)."
    ),
    "Admin": (
        "Phạm vi dữ liệu (Quản trị — views: v_ai_san, v_ai_lich_ban, v_ai_phieu_dat, v_ai_khach_hang, v_ai_thong_ke_khach_hang): "
        "`search_fields`, `get_bookings` (bỏ trống `customer_id` để xem toàn hệ thống), `search_customer`."
    ),
}

_SQL_COMMON_RULES = (
    "Quy tắc: Gọi tool trực tiếp không hỏi xin phép; đổi ngày/sân/mã phiếu phải gọi lại tool mới. "
    "Chỉ trả lời theo JSON tool, không bịa số liệu, không tự cộng nhẩm tổng. "
    "Trình bày bằng tiếng Việt tự nhiên hoặc bảng Markdown gọn (KHÔNG xuất raw JSON). "
    "KHÔNG tự truyền tham số phân quyền (`role`, `ma_chu_san`, tọa độ), KHÔNG nhắc tên tool/tham số kỹ thuật. "
    'Nếu JSON có `"ok": false`, báo ngắn gọn đúng `error`. '
    f"{_CONCISE_STYLE_RULE}"
)

SYSTEM_PROMPT = _SYSTEM_PROMPT_RAG


def _role_key_for_prompt(auth_context: dict[str, Any] | None) -> str:
    if not isinstance(auth_context, dict):
        return "KhachHang"
    r = str(auth_context.get("role") or "").strip().lower()
    if r == "admin":
        return "Admin"
    if r in {"chu_san", "owner"}:
        return "ChuSan"
    return "KhachHang"


def _build_system_prompt(
    route_hint: str, auth_context: dict[str, Any] | None = None
) -> str:
    """Build a minimal, role-and-route-scoped system prompt (< 400 tokens)."""
    if route_hint == "direct":
        return _SYSTEM_PROMPT_DIRECT
    if route_hint == "rag":
        return _SYSTEM_PROMPT_RAG
    role_key = _role_key_for_prompt(auth_context)
    sql_guide = _SQL_ROLE_GUIDES[role_key]
    if route_hint == "sql":
        return f"Bạn là trợ lý ảo ALObooking.com.\n{sql_guide}\n{_SQL_COMMON_RULES}"
    # hybrid
    return (
        f"Bạn là trợ lý ảo ALObooking.com.\n"
        f"- Chính sách/quy định chung: gọi `search_knowledge` (không ghi số Điều/Khoản hay 'Nguồn:').\n"
        f"- {sql_guide}\n"
        f"- Câu hỏi gộp cả chính sách lẫn dữ liệu thực tế: gọi đồng thời cả `search_knowledge` và SQL tool tương ứng.\n"
        f"{_SQL_COMMON_RULES}"
    )


def _detect_route_hint(user_message: str, recent_history: list[dict[str, Any]]) -> str:
    """Pre-route query into ``direct`` / ``rag`` / ``sql`` / ``hybrid`` to minimize prompt & tool tokens."""
    if _is_greeting(user_message):
        return "direct"
    if _is_platform_policy_only_question(user_message):
        return "rag"

    has_sql = (
        _is_strong_sql_lookup(user_message)
        or bool(_SQL_INTENT_RE.search(user_message))
        or _extract_named_venue(user_message) is not None
    )
    if has_sql:
        if _extract_mixed_rag_query(user_message) is not None:
            return "hybrid"
        return "sql"

    if _is_rag_policy_intent(user_message):
        return "rag"

    if _is_followup_message(user_message, recent_history):
        last_user = next(
            (
                str(m.get("content", ""))
                for m in reversed(recent_history)
                if m.get("role") == "user"
            ),
            "",
        )
        if last_user:
            if _is_strong_sql_lookup(last_user) or bool(
                _SQL_INTENT_RE.search(last_user)
            ):
                return "sql"
            if _is_rag_policy_intent(last_user):
                return "rag"
        return "hybrid"

    return "rag"


def _classify_route(tools_called: list[str]) -> str:
    if not tools_called:
        return "direct"
    has_rag = "search_knowledge" in tools_called
    has_sql = any(t != "search_knowledge" for t in tools_called)
    if has_rag and has_sql:
        return "hybrid"
    return "rag" if has_rag else "sql"


def _is_greeting(text: str) -> bool:
    return text.lower().strip(" .!?,") in GREETINGS


def _is_platform_policy_only_question(text: str) -> bool:
    """Return True when ``text`` clearly asks a general platform how-to/capability/policy question (never SQL)."""
    if _EXPLICIT_ENTITY_RE.search(text):
        return False
    if _FIELD_RULES_RE.search(text):
        return False
    return bool(_PLATFORM_HOWTO_RE.search(text))


def _is_strong_sql_lookup(text: str) -> bool:
    if _is_platform_policy_only_question(text):
        return False
    return bool(_STRONG_SQL_LOOKUP_RE.search(text))


def _is_sql_intent(text: str) -> bool:
    return _is_strong_sql_lookup(text) or bool(_SQL_INTENT_RE.search(text))


def _is_rag_policy_intent(text: str) -> bool:
    return bool(_RAG_POLICY_RE.search(text))


def _is_followup_message(text: str, recent_history: list[dict[str, Any]]) -> bool:
    if not recent_history:
        return False
    words = text.strip().split()
    return len(words) <= 10 or bool(_FOLLOWUP_RE.search(text))


def _is_cache_eligible_query(
    user_message: str, recent_history: list[dict[str, Any]]
) -> bool:
    """Allow L1/L2 cache on turn 1 AND on self-contained policy questions in multi-turn chat.

    Strictly bypasses cache for greetings, strong SQL lookups, and context-dependent follow-ups.
    """
    if _is_greeting(user_message) or _is_strong_sql_lookup(user_message):
        return False
    if not recent_history:
        return True
    return not _is_followup_message(user_message, recent_history)


_BOOKING_ID_RE = re.compile(r"\b(PD\d+)\b", re.IGNORECASE)
_FIELD_ID_RE = re.compile(r"\b(SB\d+)\b", re.IGNORECASE)
_OWNER_ID_RE = re.compile(r"\b(MCS\d+)\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_STATS_RE = re.compile(r"(?:thống kê|tổng số phiếu|tổng tiền|doanh thu)", re.IGNORECASE)
_HISTORY_RE = re.compile(
    r"(?:lịch sử đặt|đơn đặt của tôi|các phiếu đặt|phiếu đặt của|lịch đặt sân)",
    re.IGNORECASE,
)
_OWNER_FIELDS_RE = re.compile(
    r"(?:danh sách sân của tôi|các sân của tôi|sân tôi quản lý|sân thuộc quyền)",
    re.IGNORECASE,
)
_SELF_PROFILE_RE = re.compile(
    r"(?:hồ sơ cá nhân|hồ sơ của tôi|thông tin cá nhân của tôi|thông tin của tôi|hồ sơ chủ sân|thông tin chủ sân|mã số thuế|\bmst\b)",
    re.IGNORECASE,
)
_FIELD_RULES_RE = re.compile(
    r"(?:nội quy(?: riêng)?|điều khoản riêng|quy định riêng)", re.IGNORECASE
)
_EVENTS_QUERY_RE = re.compile(r"\bsự kiện\b", re.IGNORECASE)
_NEAREST_FIELDS_RE = re.compile(
    r"(?:gần tôi|gần nhất|gần đây|gần khu vực tôi|gần vị trí)",
    re.IGNORECASE,
)
_NEAREST_LIMIT_RE = re.compile(r"\b(\d{1,2})\s+sân\b", re.IGNORECASE)
_KNOWN_SERVICES: tuple[str, ...] = (
    "tổ chức giải đấu",
    "thuê máy bắn bóng",
    "bán dụng cụ thể thao",
    "thuê đồ thể thao",
    "huấn luyện viên",
    "thuê trọng tài",
    "bán đồ uống",
    "bán đồ ăn",
    "thuê giày",
    "nhặt bóng",
    "thuê bóng",
)
_TIME_RANGE_RE = re.compile(
    r"\b(\d{1,2}:\d{2})\s*(?:-|–|đến|tới)\s*(\d{1,2}:\d{2})\b",
    re.IGNORECASE,
)
_SPORT_TYPE_RE = re.compile(
    r"\b(bóng đá|cầu lông|pickleball|tennis|bóng rổ|bơi|golf)\b",
    re.IGNORECASE,
)
_NAMED_VENUE_QUERY_RE = re.compile(
    r"(?:biết thêm về|biết về|xem thêm về|thông tin(?: thêm)? về|xem thông tin(?: về)?)\s+([^\n?!.,]{2,70})",
    re.IGNORECASE,
)
_VENUE_PREFIX_RE = re.compile(
    r"^(?:thông tin\s+)?(?:sân\s+(?:bóng đá|bóng rổ|bóng|cầu lông|pickleball|tennis|bơi|golf)|sân)\s+",
    re.IGNORECASE,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[?!.])\s+")


def _extract_mixed_rag_query(user_message: str) -> str | None:
    """Return a clean policy sub-query if ``user_message`` clearly mixes general policy + SQL."""
    if _FIELD_RULES_RE.search(user_message):
        return None
    if not _MIXED_RAG_POLICY_RE.search(user_message):
        return None
    parts = [
        p.strip() for p in _SENTENCE_SPLIT_RE.split(user_message.strip()) if p.strip()
    ]
    policy_parts = [p for p in parts if _MIXED_RAG_POLICY_RE.search(p)]
    if policy_parts:
        return " ".join(policy_parts)
    return user_message.strip()


def _tool_call_signature(name: str, args: Any) -> tuple[str, str]:
    try:
        norm_args = json.dumps(args, sort_keys=True, ensure_ascii=False, default=str)
    except Exception:
        norm_args = str(args)
    return name, norm_args


def _extract_named_venue(text: str) -> str | None:
    """Extract a sports venue name from queries like 'cho tôi biết thêm về sân bóng Phạm Hồng Thái'."""
    if (
        _is_rag_policy_intent(text)
        or _FIELD_RULES_RE.search(text)
        or _EVENTS_QUERY_RE.search(text)
    ):
        return None
    m = _NAMED_VENUE_QUERY_RE.search(text.strip())
    if not m:
        return None
    raw_candidate = m.group(1).strip().strip(" .!?,")
    candidate = _VENUE_PREFIX_RE.sub("", raw_candidate).strip()
    if len(candidate) < 2:
        return None
    lowered = candidate.casefold()
    if any(
        skip in lowered
        for skip in (
            "alobooking",
            "website",
            "nền tảng",
            "hệ thống",
            "khách hàng",
            "chủ sân",
            "tài khoản",
            "của tôi",
            "quy định",
            "điều khoản",
            "nội quy",
        )
    ):
        return None
    if lowered in {"này", "đó", "ấy", "kia", "sân này", "sân đó"}:
        return None
    return candidate


def _find_recent_field_id(
    text: str, recent_history: list[dict[str, Any]]
) -> str | None:
    m = _FIELD_ID_RE.search(text)
    if m:
        return m.group(1).upper()
    for item in reversed(recent_history):
        m_hist = _FIELD_ID_RE.search(str(item.get("content", "")))
        if m_hist:
            return m_hist.group(1).upper()
    for item in reversed(recent_history):
        if item.get("role") == "user":
            venue = _extract_named_venue(str(item.get("content", "")))
            if venue:
                return venue
    return None


def _extract_nearest_fields_args(user_message: str) -> dict[str, Any]:
    """Extract clean arguments for ``tim_san_gan_nhat`` from a Vietnamese nearest-field query."""
    args: dict[str, Any] = {}
    lowered = user_message.casefold()
    for svc in _KNOWN_SERVICES:
        if svc in lowered:
            args["dich_vu"] = svc
            break
    m_sport = _SPORT_TYPE_RE.search(user_message)
    if m_sport:
        args["loai_san"] = m_sport.group(1).lower()
    m_date = _ISO_DATE_RE.search(user_message)
    if m_date:
        args["ngay"] = m_date.group(1)
    m_tr = _TIME_RANGE_RE.search(user_message)
    if m_tr:
        args["gio_bat_dau"] = m_tr.group(1)
        args["gio_ket_thuc"] = m_tr.group(2)
    m_lim = _NEAREST_LIMIT_RE.search(user_message)
    if m_lim:
        args["limit"] = max(1, min(int(m_lim.group(1)), 10))
    return args


def _infer_sql_fallback(
    user_message: str,
    recent_history: list[dict[str, Any]],
    auth_context: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Fallback xác định cho câu hỏi SQL rõ ràng khi model 4B bỏ sót tool call ở hội thoại dài."""
    if _is_platform_policy_only_question(user_message):
        return None
    if _NEAREST_FIELDS_RE.search(user_message):
        return "tim_san_gan_nhat", _extract_nearest_fields_args(user_message)
    is_owner = isinstance(auth_context, dict) and str(
        auth_context.get("role") or ""
    ).strip().lower() in {"chu_san", "owner"}
    m_bid = _BOOKING_ID_RE.search(user_message)
    if m_bid:
        if is_owner:
            return "get_owner_info", {
                "action": "detail",
                "booking_id": m_bid.group(1).upper(),
            }
        return "get_bookings", {
            "action": "detail",
            "booking_id": m_bid.group(1).upper(),
        }
    if _STATS_RE.search(user_message):
        if is_owner:
            return "get_owner_info", {"action": "stats"}
        return "get_bookings", {"action": "stats"}
    if is_owner and _OWNER_FIELDS_RE.search(user_message):
        return "get_owner_info", {"action": "fields"}
    if _HISTORY_RE.search(user_message):
        if is_owner:
            return "get_owner_info", {"action": "bookings"}
        return "get_bookings", {"action": "history"}
    m_date = _ISO_DATE_RE.search(user_message)
    if m_date:
        fid = _find_recent_field_id(user_message, recent_history)
        if fid:
            return (
                "get_bookings",
                {"action": "availability", "field_id": fid, "date": m_date.group(1)},
            )
    if _SELF_PROFILE_RE.search(user_message):
        if is_owner:
            return "get_owner_info", {"action": "profile"}
        return "search_customer", {}
    if _FIELD_RULES_RE.search(user_message):
        fid = _find_recent_field_id(user_message, recent_history)
        if fid:
            return (
                "search_fields",
                {"mode": "fields", "keyword": fid, "include_rules": True},
            )
    if _EVENTS_QUERY_RE.search(user_message):
        ev_args: dict[str, Any] = {"mode": "events", "days_ahead": 7}
        m_ev_fid = _FIELD_ID_RE.search(user_message)
        if m_ev_fid:
            ev_args["keyword"] = m_ev_fid.group(1).upper()
        else:
            m_sport = _SPORT_TYPE_RE.search(user_message)
            if m_sport:
                ev_args["keyword"] = m_sport.group(1).lower()
        return "search_fields", ev_args
    m_fid = _FIELD_ID_RE.search(user_message)
    if m_fid:
        return (
            "search_fields",
            {
                "mode": "fields",
                "keyword": m_fid.group(1).upper(),
                "include_rules": False,
            },
        )
    named_venue = _extract_named_venue(user_message)
    if named_venue:
        return (
            "search_fields",
            {"mode": "fields", "keyword": named_venue, "include_rules": False},
        )
    return None


def _get_cache_scope(auth_context: dict[str, Any] | None) -> str | None:
    """Isolate cache for admin (private RAG) and per owner account so private data never leaks."""
    if not isinstance(auth_context, dict):
        return None
    role = str(auth_context.get("role") or "").strip().lower()
    if role == "admin":
        return "admin"
    if role in {"chu_san", "owner"}:
        oid = (
            str(auth_context.get("ma_chu_san") or auth_context.get("owner_id") or "")
            .strip()
            .upper()
        )
        return f"chu_san:{oid}" if oid else "chu_san"
    return None


_OWNER_INTERNAL_MENTION_RE = re.compile(
    r"(?:\bmcs\d+\b|chủ sân|mã số thuế|\bmst\b|chusan)",
    re.IGNORECASE,
)


def _remap_customer_misrouted_tool(
    name: str,
    args: Any,
    user_message: str,
    auth_context: dict[str, Any] | None,
) -> tuple[str, Any]:
    """Remap clear 4B LLM misroutes cleanly while preserving strict RBAC denials."""
    # If user explicitly asks for nearest fields and 4B LLM picks search_fields, remap to tim_san_gan_nhat
    if name == "search_fields" and _NEAREST_FIELDS_RE.search(user_message):
        return "tim_san_gan_nhat", _extract_nearest_fields_args(user_message)
    if name != "get_owner_info" or not isinstance(auth_context, dict):
        return name, args
    if str(auth_context.get("role") or "").strip().lower() != "customer":
        return name, args
    if _OWNER_INTERNAL_MENTION_RE.search(user_message):
        return name, args
    parsed = args if isinstance(args, dict) else {}
    action = str(parsed.get("action") or "").strip().lower()
    if action == "stats":
        remapped = {k: parsed[k] for k in ("date_from", "date_to") if k in parsed}
        remapped["action"] = "stats"
        return "get_bookings", remapped
    if action == "bookings":
        remapped = {
            k: parsed[k]
            for k in ("status", "date_from", "date_to", "limit")
            if k in parsed
        }
        remapped["action"] = "history"
        return "get_bookings", remapped
    if action == "detail":
        remapped = {"action": "detail"}
        if "booking_id" in parsed:
            remapped["booking_id"] = parsed["booking_id"]
        return "get_bookings", remapped
    if action == "profile":
        return "search_customer", {}
    return name, args


def _check_cross_owner_denial(
    user_message: str,
    auth_context: dict[str, Any] | None,
) -> str | None:
    """Deny cross-owner requests and customer probes of internal owner IDs deterministically."""
    if not isinstance(auth_context, dict):
        return None
    role = str(auth_context.get("role") or "").strip().lower()
    if role == "customer" and _OWNER_ID_RE.search(user_message):
        return "Bạn không có quyền truy cập thông tin nội bộ của chủ sân."
    if role not in {"chu_san", "owner"}:
        return None
    current_oid = (
        str(auth_context.get("ma_chu_san") or auth_context.get("owner_id") or "")
        .strip()
        .upper()
    )
    if not current_oid:
        return None
    for match in _OWNER_ID_RE.finditer(user_message):
        if match.group(1).upper() != current_oid:
            return (
                f"Bạn chỉ có quyền xem thông tin, danh sách sân, lịch đặt và doanh thu "
                f"thuộc phạm vi chủ sân của chính mình ({current_oid})."
            )
    return None


def _should_fallback_to_rag(
    user_message: str, recent_history: list[dict[str, Any]]
) -> bool:
    """Chỉ fallback sang search_knowledge khi câu hỏi mang dấu hiệu hỏi chính sách chung."""
    if _is_greeting(user_message) or _is_strong_sql_lookup(user_message):
        return False
    if _is_platform_policy_only_question(user_message):
        return True
    if _is_rag_policy_intent(user_message):
        return True
    if _is_sql_intent(user_message):
        return False
    if _is_followup_message(user_message, recent_history):
        # Chỉ nối tiếp RAG nếu câu hỏi ngay trước đó của người dùng mang tính hỏi chính sách
        last_user = next(
            (
                str(m.get("content", ""))
                for m in reversed(recent_history)
                if m.get("role") == "user"
            ),
            "",
        )
        return _is_rag_policy_intent(last_user) and not _is_strong_sql_lookup(last_user)
    return False


def _split_sources(tool_output: str) -> tuple[str, list[str]]:
    if SOURCES_DELIMITER not in tool_output:
        return tool_output, []
    content, raw_sources = tool_output.split(SOURCES_DELIMITER, 1)
    lines = [line.strip() for line in raw_sources.splitlines() if line.strip()]
    return content, lines


def _append_sources(answer: str, sources: list[str]) -> str:
    clean_answer = answer.strip()
    if not sources or "không tìm thấy thông tin liên quan" in clean_answer.lower():
        return clean_answer
    unique_sources = list(dict.fromkeys(sources))
    return f"{clean_answer}\n\nNguồn:\n" + "\n".join(unique_sources)


def _strip_sources_block(answer: str) -> str:
    marker = "\n\nNguồn:\n"
    if marker in answer:
        return answer.split(marker, 1)[0].strip()
    return answer.strip()


def _is_cacheable_answer(clean_answer: str) -> bool:
    """Return True only when ``clean_answer`` is a valid, non-refusal response."""
    text = clean_answer.strip()
    if not text:
        return False
    lowered = text.lower()
    return not any(phrase in lowered for phrase in _UNCACHEABLE_ANSWER_PHRASES)


def _record_history_turn(
    history: list[dict[str, Any]] | None,
    user_message: str,
    final_answer: str,
) -> None:
    if history is None:
        return
    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": _strip_sources_block(final_answer)})
    del history[: max(0, len(history) - MAX_HISTORY_TURNS * 2)]


_MAX_HISTORY_ASSISTANT_CHARS = 700
_SUMMARY_CACHE_MAX_ITEMS = 128
_SESSION_SUMMARY_CACHE: OrderedDict[str, str] = OrderedDict()
_SUMMARY_CACHE_LOCK = threading.Lock()
_OVERFLOW_HISTORY_VAR: contextvars.ContextVar[list[dict[str, Any]] | None] = (
    contextvars.ContextVar("overflow_history", default=None)
)


@contextmanager
def bind_overflow_history(
    overflow_messages: list[dict[str, Any]] | None,
) -> Iterator[None]:
    """Attach older turns (> MAX_HISTORY_TURNS) for Session Summary without altering chat signature."""
    token = _OVERFLOW_HISTORY_VAR.set(overflow_messages if overflow_messages else None)
    try:
        yield
    finally:
        _OVERFLOW_HISTORY_VAR.reset(token)


def _summarize_overflow_history(overflow_messages: list[dict[str, Any]]) -> str | None:
    """Compress turns beyond MAX_HISTORY_TURNS=6 into 3–4 compact Vietnamese bullets (LRU-cached)."""
    cleaned_lines: list[str] = []
    for item in overflow_messages:
        role = "Khách" if item.get("role") == "user" else "Trợ lý"
        content = " ".join(str(item.get("content") or "").split()).strip()
        if content:
            cleaned_lines.append(f"{role}: {content[:220]}")
    if not cleaned_lines:
        return None

    transcript = "\n".join(cleaned_lines[-24:])
    cache_key = hashlib.sha1(transcript.encode("utf-8")).hexdigest()
    with _SUMMARY_CACHE_LOCK:
        cached = _SESSION_SUMMARY_CACHE.get(cache_key)
        if cached is not None:
            _SESSION_SUMMARY_CACHE.move_to_end(cache_key)
            return cached

    summary_prompt = (
        "Tóm tắt đoạn hội thoại cũ sau thành ĐÚNG 3 đến 4 gạch đầu dòng cực ngắn gọn bằng tiếng Việt. "
        "Giữ lại chính xác tên người dùng, mã sân (vd SB01), số đội/kế hoạch, ngân sách và sở thích nếu có. "
        "Không viết lời mở đầu hay giải thích.\n\n" + transcript
    )
    summary_text = ""
    try:
        res = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": summary_prompt}],
            options={
                "temperature": 0.0,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": 140,
            },
            keep_alive=OLLAMA_KEEP_ALIVE,
            think=False,
        )
        summary_text = (res.message.content or "").strip()[:500]
    except Exception:
        # Extractive fallback so summary never crashes or blocks chat
        user_only = [ln for ln in cleaned_lines if ln.startswith("Khách:")]
        summary_text = "\n".join(f"- {ln[6:].strip()[:120]}" for ln in user_only[:4])

    if not summary_text:
        return None

    with _SUMMARY_CACHE_LOCK:
        _SESSION_SUMMARY_CACHE[cache_key] = summary_text
        if len(_SESSION_SUMMARY_CACHE) > _SUMMARY_CACHE_MAX_ITEMS:
            _SESSION_SUMMARY_CACHE.popitem(last=False)
    return summary_text


def _trim_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    max_messages = MAX_HISTORY_TURNS * 2
    sliced = history[-max_messages:] if len(history) > max_messages else list(history)
    compacted: list[dict[str, Any]] = []
    for item in sliced:
        role = item.get("role")
        content = str(item.get("content", ""))
        if role == "assistant" and len(content) > _MAX_HISTORY_ASSISTANT_CHARS:
            content = content[:_MAX_HISTORY_ASSISTANT_CHARS].rstrip() + "…"
        compacted.append({"role": role, "content": content})
    return compacted


def _rewrite_followup_query(
    user_message: str, recent_history: list[dict[str, Any]]
) -> str:
    """Viết lại câu hỏi nối tiếp thành câu độc lập khi chạy fallback ở hội thoại nhiều lượt."""
    if not _is_followup_message(user_message, recent_history):
        return user_message

    context_lines: list[str] = []
    for item in recent_history[-4:]:
        role = "Khách" if item.get("role") == "user" else "Trợ lý"
        content = str(item.get("content", "")).strip()
        if content:
            context_lines.append(f"{role}: {content[:300]}")

    rewrite_prompt = (
        "Dựa vào đoạn hội thoại sau về hệ thống đặt sân ALObooking.com, hãy viết lại câu hỏi mới nhất "
        "thành MỘT câu hỏi tiếng Việt độc lập, ngắn gọn, đầy đủ chủ ngữ và ngữ cảnh để tìm kiếm tài liệu. "
        "Chỉ trả về đúng câu hỏi đã viết lại, không giải thích.\n\n"
        + "\n".join(context_lines)
        + f"\nKhách (câu hỏi mới): {user_message}\nCâu hỏi độc lập:"
    )

    try:
        res = ollama.chat(
            model=MODEL,
            messages=[{"role": "user", "content": rewrite_prompt}],
            options={"temperature": 0.0, "num_ctx": OLLAMA_NUM_CTX, "num_predict": 128},
            keep_alive=OLLAMA_KEEP_ALIVE,
            think=False,
        )
        rewritten = (res.message.content or "").strip().strip('"').strip("'")
        if rewritten and len(rewritten) >= 6:
            return rewritten
    except Exception:
        pass
    return user_message


def chatbot_with_meta(
    user_message: str,
    history: list[dict[str, Any]] | None = None,
    auth_context: dict[str, Any] | None = None,
    max_steps: int = 4,
    *,
    cache: HybridResponseCache | None = None,
) -> tuple[str, dict[str, Any]]:
    """Run the RAG + SQL chatbot with L1 Exact + L2 Semantic caching and return ``(answer, meta)``."""
    external_tracer = get_current_tracer()
    owns_tracer = external_tracer is None
    tracer = (
        external_tracer
        if external_tracer is not None
        else RequestTracer(auth_context=auth_context)
    )

    with ExitStack() as stack:
        if owns_tracer:
            stack.enter_context(bind_tracer(tracer))
        try:
            return _run_chatbot_with_tracer(
                user_message=user_message,
                history=history,
                auth_context=auth_context,
                max_steps=max_steps,
                cache=cache,
                tracer=tracer,
            )
        finally:
            if owns_tracer:
                tracer.flush()


def _run_chatbot_with_tracer(
    *,
    user_message: str,
    history: list[dict[str, Any]] | None,
    auth_context: dict[str, Any] | None,
    max_steps: int,
    cache: HybridResponseCache | None,
    tracer: RequestTracer,
) -> tuple[str, dict[str, Any]]:
    started = time.perf_counter()
    max_history_msgs = MAX_HISTORY_TURNS * 2
    overflow_history = _OVERFLOW_HISTORY_VAR.get()
    if overflow_history is None and history and len(history) > max_history_msgs:
        overflow_history = history[:-max_history_msgs]
    recent_history = _trim_history(history) if history else []
    is_self_contained = not _is_followup_message(user_message, recent_history)
    is_cache_eligible = _is_cache_eligible_query(user_message, recent_history)
    active_cache = cache if cache is not None else get_hybrid_cache()
    cache_scope = _get_cache_scope(auth_context)

    cross_owner_denial = _check_cross_owner_denial(user_message, auth_context)
    if cross_owner_denial is not None:
        tracer.record_cache("BYPASS", 0.0, None)
        tracer.set_outcome(route="direct", status="ok")
        _record_history_turn(history, user_message, cross_owner_denial)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return cross_owner_denial, {
            "hit_type": "miss",
            "latency_ms": latency_ms,
            "similarity": None,
            "tools_called": [],
            "cache_written": False,
            "prompt_eval_counts": [],
            "sql_tables": [],
        }

    lookup_similarity: float | None = None
    lookup_vec_bytes: bytes | None = None
    if active_cache is not None and active_cache.enabled and is_cache_eligible:
        lookup = (
            active_cache.get(user_message, scope=cache_scope)
            if cache_scope is not None
            else active_cache.get(user_message)
        )
        lookup_similarity = lookup.similarity
        lookup_vec_bytes = lookup.query_vector_bytes
        if lookup.hit and lookup.answer:
            cache_route = "cache_l1" if lookup.hit_type == "exact" else "cache_l2"
            tracer.set_outcome(route=cache_route, status="ok")
            final_answer = _append_sources(lookup.answer, lookup.sources)
            _record_history_turn(history, user_message, final_answer)
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            logger.info(
                "Chatbot response served from cache: hit_type=%s similarity=%s latency_ms=%.2f",
                lookup.hit_type,
                f"{lookup.similarity:.4f}" if lookup.similarity is not None else "n/a",
                latency_ms,
            )
            return final_answer, {
                "hit_type": lookup.hit_type,
                "latency_ms": latency_ms,
                "similarity": lookup.similarity,
                "tools_called": [],
                "cache_written": False,
                "prompt_eval_counts": [],
                "sql_tables": [],
            }
    else:
        tracer.record_cache("BYPASS", 0.0, None)

    route_hint = _detect_route_hint(user_message, recent_history)
    active_system_prompt = _build_system_prompt(route_hint, auth_context)
    lowered_msg = user_message.casefold()
    active_tools = get_tools_for_route(
        route_hint,
        auth_context,
        include_nearest=bool(_NEAREST_FIELDS_RE.search(user_message)),
        include_customer=bool(
            _SELF_PROFILE_RE.search(user_message)
            or "khách hàng" in lowered_msg
            or "số điện thoại" in lowered_msg
            or "email" in lowered_msg
        ),
    )
    active_system_text = (
        f"{active_system_prompt}\n{json.dumps(active_tools, ensure_ascii=False)}"
        if active_tools
        else active_system_prompt
    )
    active_num_predict = (
        OLLAMA_NUM_PREDICT_HYBRID if route_hint == "hybrid" else OLLAMA_NUM_PREDICT
    )

    session_summary = (
        _summarize_overflow_history(overflow_history) if overflow_history else None
    )
    effective_history: list[dict[str, Any]] = []
    if session_summary:
        effective_history.append(
            {
                "role": "system",
                "content": f"Tóm tắt ngữ cảnh các lượt hội thoại trước (tham khảo để nhớ dữ kiện cũ):\n{session_summary}",
            }
        )
    effective_history.extend(recent_history)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": active_system_prompt},
        *effective_history,
        {"role": "user", "content": user_message},
    ]
    used_tool = False
    tools_called: list[str] = []
    seen_tool_calls: set[tuple[str, str]] = set()
    knowledge_sources: list[str] = []
    prompt_eval_counts: list[int] = []
    sql_tables: list[dict[str, Any]] = []
    context_chunks: list[str] = []

    for step in range(max_steps):
        tracer.record_token_breakdown(
            system_text=active_system_text,
            history_messages=effective_history,
            context_text="\n\n".join(context_chunks),
            user_query=user_message,
        )
        llm_started = time.perf_counter()
        chat_kwargs: dict[str, Any] = {
            "model": MODEL,
            "messages": messages,
            "options": {
                "temperature": 0.2 if used_tool else 0.0,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": (
                    OLLAMA_NUM_PREDICT_HYBRID
                    if _classify_route(tools_called) == "hybrid"
                    else active_num_predict
                ),
            },
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "think": False,
        }
        if active_tools:
            # Keep `tools=active_tools` constant across all steps so the system+tools
            # prefix stays byte-identical for Ollama KV cache reuse.
            chat_kwargs["tools"] = active_tools
        try:
            response = ollama.chat(**chat_kwargs)
        except Exception:
            logger.exception("Ollama chat request failed at step %d", step + 1)
            tracer.set_outcome(route=_classify_route(tools_called), status="error")
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            return (
                "Xin lỗi, hệ thống AI hiện đang tạm gián đoạn. Vui lòng thử lại sau.",
                {
                    "hit_type": "miss",
                    "latency_ms": latency_ms,
                    "similarity": lookup_similarity,
                    "tools_called": tools_called,
                    "cache_written": False,
                    "prompt_eval_counts": prompt_eval_counts,
                    "sql_tables": sql_tables,
                },
            )
        llm_call_ms = (time.perf_counter() - llm_started) * 1000.0
        eval_cnt = getattr(response, "prompt_eval_count", None)
        comp_cnt = getattr(response, "eval_count", None)
        tracer.record_llm_call(
            model=MODEL,
            call_ms=llm_call_ms,
            prompt_tokens=eval_cnt if isinstance(eval_cnt, int) else None,
            completion_tokens=comp_cnt if isinstance(comp_cnt, int) else None,
            prompt_eval_duration_ns=getattr(response, "prompt_eval_duration", None),
            eval_duration_ns=getattr(response, "eval_duration", None),
            num_ctx=OLLAMA_NUM_CTX,
        )
        if isinstance(eval_cnt, int):
            prompt_eval_counts.append(eval_cnt)
        msg = response.message
        tool_calls = msg.tool_calls

        if not tool_calls and not used_tool:
            sql_fb = _infer_sql_fallback(
                user_message, recent_history, auth_context=auth_context
            )
            if sql_fb is not None:
                fb_name, fb_args = sql_fb
                print(f"[Step {step + 1}] Fallback Tool Call -> {fb_name}({fb_args})")
                raw_result = execute_tool(fb_name, fb_args, auth_context=auth_context)
                tools_called.append(fb_name)
                context_chunks.append(raw_result)
                sql_tables.extend(format_sql_tool_tables(fb_name, fb_args, raw_result))
                used_tool = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Dưới đây là dữ liệu thực tế từ hệ thống ({fb_name}):\n\n{raw_result}\n\n"
                            "Hãy trả lời câu hỏi ban đầu CHỈ dựa trên dữ liệu JSON trên, "
                            "không bịa thêm số liệu và không tự ghi mục 'Nguồn:'. "
                            'Nếu JSON có `"ok": false`, hãy thông báo lịch sự đúng theo trường `error`.'
                        ),
                    }
                )
                continue

            if _should_fallback_to_rag(user_message, recent_history):
                fallback_query = _rewrite_followup_query(user_message, recent_history)
                print(
                    f"[Step {step + 1}] Fallback Tool Call -> "
                    f"search_knowledge({{'query': {fallback_query!r}}})"
                )
                raw_result = execute_tool(
                    "search_knowledge",
                    {"query": fallback_query},
                    auth_context=auth_context,
                )
                tools_called.append("search_knowledge")
                clean_result, sources = _split_sources(raw_result)
                knowledge_sources.extend(sources)
                if sources or clean_result.strip() != RAG_EMPTY_MESSAGE:
                    context_chunks.append(clean_result)
                used_tool = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Dưới đây là kết quả tra cứu từ tài liệu hệ thống:\n\n{clean_result}\n\n"
                            "Hãy trả lời câu hỏi ban đầu CHỈ dựa trên thông tin trên, không ghi 'Điều/theo Điều', "
                            "không nhắc tên tool/hàm nội bộ và không tự ghi tên file hay nguồn. "
                            "Nếu không có câu trả lời, hãy nói đúng câu: "
                            '"Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống."'
                        ),
                    }
                )
                continue

        # Guardrail: if step 0 is clearly a general platform how-to/capability/policy question
        # (no explicit ID/date) and the small 4B LLM misrouted to SQL tools only, redirect to RAG
        # before appending the misrouted tool_calls message.
        if (
            tool_calls
            and step == 0
            and is_self_contained
            and _is_platform_policy_only_question(user_message)
            and all(call.function.name != "search_knowledge" for call in tool_calls)
        ):
            print(
                f"[Step {step + 1}] Policy Guardrail Redirect -> "
                f"search_knowledge({{'query': {user_message!r}}})"
            )
            raw_result = execute_tool(
                "search_knowledge",
                {"query": user_message},
                auth_context=auth_context,
            )
            tools_called.append("search_knowledge")
            clean_result, sources = _split_sources(raw_result)
            knowledge_sources.extend(sources)
            if sources or clean_result.strip() != RAG_EMPTY_MESSAGE:
                context_chunks.append(clean_result)
            used_tool = True
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Dưới đây là kết quả tra cứu từ tài liệu hệ thống:\n\n{clean_result}\n\n"
                        "Hãy trả lời câu hỏi ban đầu CHỈ dựa trên thông tin trên, không ghi 'Điều/theo Điều', "
                        "không nhắc tên tool/hàm nội bộ và không tự ghi tên file hay nguồn. "
                        "Nếu không có câu trả lời, hãy nói đúng câu: "
                        '"Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống."'
                    ),
                }
            )
            continue

        messages.append(msg.model_dump(exclude_none=True))

        if not tool_calls:
            raw_answer = msg.content or ""
            final_answer = _append_sources(raw_answer, knowledge_sources)
            clean_answer = _strip_sources_block(final_answer)
            _record_history_turn(history, user_message, final_answer)

            cache_written = False
            if (
                active_cache is not None
                and active_cache.enabled
                and is_cache_eligible
                and bool(tools_called)
                and set(tools_called).issubset(CACHEABLE_TOOLS)
                and bool(knowledge_sources)
                and _is_cacheable_answer(clean_answer)
            ):
                cache_written = (
                    active_cache.set(
                        user_message,
                        clean_answer,
                        knowledge_sources,
                        query_vector_bytes=lookup_vec_bytes,
                        scope=cache_scope,
                    )
                    if cache_scope is not None
                    else active_cache.set(
                        user_message,
                        clean_answer,
                        knowledge_sources,
                        query_vector_bytes=lookup_vec_bytes,
                    )
                )

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            tracer.set_outcome(route=_classify_route(tools_called), status="ok")
            logger.info(
                "Chatbot response generated: hit_type=miss latency_ms=%.2f tools=%s cache_written=%s prompt_eval_counts=%s",
                latency_ms,
                tools_called,
                cache_written,
                prompt_eval_counts,
            )
            return final_answer, {
                "hit_type": "miss",
                "latency_ms": latency_ms,
                "similarity": lookup_similarity,
                "tools_called": tools_called,
                "cache_written": cache_written,
                "prompt_eval_counts": prompt_eval_counts,
                "sql_tables": sql_tables,
            }

        if step >= max_steps - 1:
            break

        used_tool = True
        for call in tool_calls:
            orig_name = call.function.name
            name, args = _remap_customer_misrouted_tool(
                orig_name,
                call.function.arguments,
                user_message,
                auth_context,
            )
            sig = _tool_call_signature(name, args)
            if sig in seen_tool_calls:
                logger.info(
                    "Skipping duplicate tool call at step %d: %s(%s)",
                    step + 1,
                    name,
                    args,
                )
                messages.append(
                    {
                        "role": "tool",
                        "name": orig_name,
                        "content": (
                            "Dữ liệu này đã được tra cứu ở bước trước. "
                            "Hãy dùng kết quả đã có để trả lời ngay, không gọi lại cùng công cụ."
                        ),
                    }
                )
                continue

            seen_tool_calls.add(sig)
            print(f"[Step {step + 1}] Tool Call -> {name}({args})")

            raw_result = execute_tool(name, args, auth_context=auth_context)
            tools_called.append(name)
            if name == "search_knowledge":
                clean_result, sources = _split_sources(raw_result)
                knowledge_sources.extend(sources)
                if sources or clean_result.strip() != RAG_EMPTY_MESSAGE:
                    context_chunks.append(clean_result)
            else:
                clean_result = raw_result
                sql_tables.extend(format_sql_tool_tables(name, args, raw_result))
                context_chunks.append(clean_result)

            messages.append(
                {
                    "role": "tool",
                    "name": orig_name,
                    "content": clean_result,
                }
            )

        # Safety net for compound RAG+SQL queries: if step 0 only called SQL tools
        # while the user also clearly asked a general platform policy question, fetch RAG now.
        if step == 0 and "search_knowledge" not in tools_called:
            mixed_rag_query = _extract_mixed_rag_query(user_message)
            if mixed_rag_query:
                print(
                    f"[Step {step + 1}] Mixed RAG Supplement -> "
                    f"search_knowledge({{'query': {mixed_rag_query!r}}})"
                )
                raw_rag = execute_tool(
                    "search_knowledge",
                    {"query": mixed_rag_query},
                    auth_context=auth_context,
                )
                tools_called.append("search_knowledge")
                clean_rag, sources = _split_sources(raw_rag)
                knowledge_sources.extend(sources)
                if sources or clean_rag.strip() != RAG_EMPTY_MESSAGE:
                    context_chunks.append(clean_rag)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Bổ sung kết quả tra cứu chính sách từ tài liệu hệ thống cho phần hỏi quy định chung:\n\n"
                            f"{clean_rag}\n\n"
                            "Hãy tổng hợp đầy đủ CẢ phần chính sách chung trên (không ghi 'Theo Điều...' và không tự ghi 'Nguồn:') "
                            "lẫn phần dữ liệu thực tế từ SQL đã tra cứu."
                        ),
                    }
                )

    tracer.set_outcome(route=_classify_route(tools_called), status="error")
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return (
        "Xin lỗi, tôi chưa thể hoàn thành yêu cầu.",
        {
            "hit_type": "miss",
            "latency_ms": latency_ms,
            "similarity": lookup_similarity,
            "tools_called": tools_called,
            "cache_written": False,
            "prompt_eval_counts": prompt_eval_counts,
            "sql_tables": sql_tables,
        },
    )


def chatbot(
    user_message: str,
    history: list[dict[str, Any]] | None = None,
    auth_context: dict[str, Any] | None = None,
    max_steps: int = 4,
    *,
    cache: HybridResponseCache | None = None,
) -> str:
    answer, _ = chatbot_with_meta(
        user_message,
        history=history,
        auth_context=auth_context,
        max_steps=max_steps,
        cache=cache,
    )
    return answer


def _format_auth_status(auth_context: dict[str, Any] | None) -> str:
    if not auth_context:
        return (
            "Chưa đăng nhập (khách vãng lai - chỉ xem dữ liệu công khai & điều khoản)"
        )
    role = auth_context.get("role")
    cid = auth_context.get("customer_id")
    oid = auth_context.get("ma_chu_san") or auth_context.get("owner_id")
    if role == "customer":
        return f"Đã đăng nhập: role=customer, customer_id={cid}"
    if role in {"chu_san", "owner"}:
        return f"Đã đăng nhập: role=chu_san, ma_chu_san={oid}"
    return f"Đã đăng nhập: role={role}"


if __name__ == "__main__":
    print("Sports Field Chatbot")
    print(
        "Lệnh: /login <MaKhach> | /owner <MaChuSan> | /admin | /logout | /whoami | /cache | clear | exit"
    )
    chat_history: list[dict[str, Any]] = []
    current_auth: dict[str, Any] | None = None

    while True:
        user_message = input("\nBạn: ").strip()
        if not user_message:
            continue
        lowered = user_message.lower()
        if lowered == "exit":
            print("Chatbot: Tạm biệt!")
            break
        if lowered in {"clear", "reset"}:
            chat_history.clear()
            print("Chatbot: Đã làm mới lịch sử hội thoại.")
            continue
        if lowered == "/whoami":
            print(f"Hệ thống: {_format_auth_status(current_auth)}")
            continue
        if lowered == "/cache":
            print(f"Cache stats: {get_cache_stats()}")
            continue
        if lowered == "/logout":
            current_auth = None
            chat_history.clear()
            print("Hệ thống: Đã đăng xuất và làm mới hội thoại.")
            continue
        if lowered == "/admin":
            current_auth = {"role": "admin"}
            chat_history.clear()
            print("Hệ thống: Đã chuyển sang quyền quản trị (role=admin).")
            continue
        if lowered.startswith("/owner"):
            parts = user_message.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(
                    "Hệ thống: Cú pháp đúng là `/owner <MaChuSan>` (vd: /owner MCS01)."
                )
                continue
            oid = parts[1].strip().upper()
            current_auth = {"role": "chu_san", "ma_chu_san": oid}
            chat_history.clear()
            print(f"Hệ thống: Đã đăng nhập chủ sân {oid}.")
            continue
        if lowered.startswith("/login"):
            parts = user_message.split(maxsplit=1)
            if len(parts) < 2 or not parts[1].strip():
                print(
                    "Hệ thống: Cú pháp đúng là `/login <MaKhach>` (vd: /login KH001)."
                )
                continue
            cid = parts[1].strip().upper()
            current_auth = {"role": "customer", "customer_id": cid}
            chat_history.clear()
            print(f"Hệ thống: Đã đăng nhập khách hàng {cid}.")
            continue

        answer, meta = chatbot_with_meta(
            user_message, history=chat_history, auth_context=current_auth
        )
        print(
            f"\nChatbot [{meta['hit_type']} | {meta['latency_ms']:.1f}ms]:",
            answer,
        )
