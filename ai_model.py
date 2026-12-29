from __future__ import annotations

import calendar
import contextvars
import hashlib
import json
import logging
import os
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from datetime import date, datetime, timedelta, timezone
from typing import Any, Callable

import ollama

from cache import HybridResponseCache, get_cache_stats, get_hybrid_cache
from functions.table_formatter import format_sql_tool_tables
from tools.tool_definitions import get_tools_for_route
from tools.tool_executor import (
    IMAGES_DELIMITER,
    RAG_EMPTY_MESSAGE,
    SOURCES_DELIMITER,
    execute_tool,
)
from utils.context_memory import (
    extract_working_memory,
    format_working_memory_prompt,
    select_relevant_history,
    should_isolate_topic,
)
from utils.router import remember_turn_sql_tables, route_query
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


MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b").strip() or "qwen3.5:4b"
OLLAMA_THINK_MODE = (os.getenv("OLLAMA_THINK_MODE", "off").strip().lower() or "off")
if OLLAMA_THINK_MODE not in {"off", "selective", "on"}:
    OLLAMA_THINK_MODE = "off"
OLLAMA_NUM_CTX = _env_int("OLLAMA_NUM_CTX", 5120, min_value=1024)
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "60m").strip() or "60m"
OLLAMA_NUM_PREDICT = _env_int("OLLAMA_NUM_PREDICT", 440, min_value=64)
OLLAMA_NUM_PREDICT_HYBRID = _env_int("OLLAMA_NUM_PREDICT_HYBRID", 540, min_value=128)
OLLAMA_NUM_PREDICT_THINK = _env_int("OLLAMA_NUM_PREDICT_THINK", 1024, min_value=256)
OLLAMA_TIMEOUT_SECONDS = _env_int("OLLAMA_TIMEOUT_SECONDS", 60, min_value=5)
MAX_HISTORY_TURNS = _env_int("MAX_HISTORY_TURNS", 6, min_value=1)

_ORIG_OLLAMA_CHAT = ollama.chat
_OLLAMA_CLIENT: ollama.Client | None = None
_OLLAMA_CLIENT_LOCK = threading.Lock()


def get_ollama_client() -> ollama.Client:
    """Process-wide persistent ``ollama.Client`` with HTTP Keep-Alive and explicit timeout."""
    global _OLLAMA_CLIENT
    if _OLLAMA_CLIENT is None:
        with _OLLAMA_CLIENT_LOCK:
            if _OLLAMA_CLIENT is None:
                _OLLAMA_CLIENT = ollama.Client(timeout=float(OLLAMA_TIMEOUT_SECONDS))
    return _OLLAMA_CLIENT


def _ollama_chat(**kwargs: Any) -> Any:
    """Call Ollama chat via persistent HTTP client (delegates to ``ollama.chat`` when mocked)."""
    if ollama.chat is not _ORIG_OLLAMA_CHAT:
        return ollama.chat(**kwargs)
    return get_ollama_client().chat(**kwargs)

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
    r"gần tôi|gần nhất|gần nhau|gần đây|gần khu vực tôi|gần vị trí|"
    r"loại sân|vé tháng|nội quy(?: riêng)?(?: của)? sân|điều khoản riêng|quy định riêng|"
    r"sự kiện|còn trống|(?:kiểm tra|xem|tra|hỏi)\s+(?:giúp\s+tôi\s+)?lịch trống|lịch trống\s+(?:của\s+)?sân|"
    r"khung giờ trống|đang mở|đã đóng|"
    r"lịch sử đặt|đơn đặt của tôi|xem phiếu|chi tiết phiếu|phiếu đặt|mã phiếu|"
    r"thống kê|tổng tiền|doanh thu|hồ sơ|thông tin khách|thông tin cá nhân của tôi|thông tin của tôi|thông tin chủ sân|mã số thuế|\bmst\b|số điện thoại|chusan|chủ sân bí mật)",
    re.IGNORECASE,
)

_SQL_INTENT_RE = re.compile(
    r"(?:sân bóng|sân cầu lông|sân pickleball|sân tennis|sân bóng rổ|sân bơi|sân golf|"
    r"\bsan bong\b|\bsan cau long\b|\bsan pickleball\b|\bsan tennis\b|\bsan bong ro\b|\bsan boi\b|\bsan golf\b)",
    re.IGNORECASE,
)

_RAG_POLICY_RE = re.compile(
    r"(?:điều khoản|chính sách|quy định|hoàn tiền|hoàn lại tiền|hủy đơn|hủy đặt|hủy lịch|hủy sân|"
    r"đổi lịch|đổi ngày|đổi giờ|đặt cọc|đến muộn|thời tiết|mưa lớn|giông bão|khiếu nại|"
    r"đối soát|hoa hồng|phí dịch vụ|phí đăng ký|thu phí|bảo mật|dữ liệu cá nhân|"
    r"thông tin cá nhân|bảo vệ|sở hữu trí tuệ|nghiêm cấm|vai trò|trung gian|trùng lịch|"
    r"định kỳ|bảo lưu|chuyển buổi|đánh giá|tài khoản|tranh chấp|chờ xác nhận|niêm yết|"
    r"thanh toán trực tiếp|khóa khung giờ|chủ sân có được|chủ sân có thể|"
    r"mưa phùn|mưa nhẹ|ngại ướt|hoàn 100%|đánh thêm quá giờ|bảo trì|quá giờ|"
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
    r"(?:chính sách|quy định|hoàn tiền|hoàn lại tiền|hủy đơn|hủy đặt|hủy lịch|hủy sân|hủy sát giờ|"
    r"đổi lịch|đổi ngày|đổi giờ|đặt cọc|đến muộn|thời tiết|mưa lớn|mưa ngập|mưa phùn|giông bão|khiếu nại|"
    r"đối soát|hoa hồng|phí dịch vụ|phí đăng ký|thu phí|bảo mật|dữ liệu cá nhân|bảo hiểm|"
    r"thông tin cá nhân|sở hữu trí tuệ|nghiêm cấm|vai trò|trung gian|trùng lịch|"
    r"định kỳ|bảo lưu|bảo trì|quá giờ|tính phí|bồi thường|chuyển buổi|đăng ký tài khoản|tranh chấp|chờ xác nhận|niêm yết|"
    r"thanh toán trực tiếp|khóa khung giờ|chủ sân có được|chủ sân có thể)",
    re.IGNORECASE,
)

# Platform how-to / feature / policy questions that must route to RAG, never SQL tools
_PLATFORM_HOWTO_RE = re.compile(
    r"(?:làm thế nào để|bằng cách nào|"
    r"tôi có thể\s+(?:tìm kiếm sân|xem hình ảnh|xem lịch sử giao dịch|đăng ký|đặt sân cố định|thiết lập|thanh toán|thay đổi|truy cập|gửi|quản lý)|"
    r"bảng đối soát\s+ở đâu|ở đâu\s*\??$|"
    r"website\s+(?:alobooking\.com\s+)?(?:là gì|lấy thông tin|có trực tiếp|có thu phí|có sử dụng)|"
    r"nền tảng có hỗ trợ|"
    r"hướng dẫn\s+(?:(?:giúp\s+)?(?:tôi|mình|em|anh|chị|bạn)\s+)?(?:cách\s+)?(?:sử dụng|sài|xài|dùng|đăng ký|đăng nhập|khôi phục|tạo tài khoản|mở tài khoản|lấy lại mật khẩu)|"
    r"(?:cách|làm sao(?:\s+để)?|muốn)\s+(?:dùng|sử dụng|sài|xài|tạo cuộc trò chuyện|tạo tài khoản|mở tài khoản|đăng ký|đăng nhập|lấy lại|khôi phục|đặt lại)|"
    r"(?:tạo|mở|đăng ký)\s+tài khoản(?:\s+(?:khách|chủ sân))?|"
    r"đăng nhập\s+(?:tài khoản|vào\s+(?:hệ thống|trang|web)|bằng\s+(?:số điện thoại|email|sđt))|"
    r"quên mật khẩu|khôi phục mật khẩu|mất mật khẩu|đặt lại mật khẩu|lấy lại mật khẩu|"
    r"(?:chức năng|tính năng)\s+(?:(?:chính\s+)?(?:đang\s+)?(?:có\s+)?(?:ở\s+)?trên\s+)?(?:web|website|giao diện|hệ thống|sportai|alobooking)|"
    r"(?:web|website|giao diện|sportai|alobooking).*(?:chức năng|tính năng)|"
    r"hướng dẫn\s+(?:mình|tôi|em|bạn)?\s*(?:các\s+)?(?:chức năng|tính năng)|"
    r"(?:hotline|số điện thoại\s+(?:tổng đài|hỗ trợ|cskh)|email\s+(?:hỗ trợ|liên hệ|chăm sóc))|"
    r"cuộc trò chuyện mới)",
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
    "Chào hỏi/cảm ơn ngắn gọn, thân thiện. Nếu câu hỏi ngoài phạm vi đặt sân (như viết code, dịch thuật, nấu ăn, gợi ý quán ăn/nhà hàng/ăn lẩu, giải toán, chứng khoán, đặt vé máy bay/khách sạn...), "
    "CHỈ từ chối lịch sự trong 1-2 câu bằng cụm 'Xin lỗi, yêu cầu này nằm ngoài phạm vi hỗ trợ đặt sân thể thao của ALObooking.com.'; "
    "TUYỆT ĐỐI KHÔNG dùng câu 'Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống.', KHÔNG nói 'tôi sẽ giúp bạn', KHÔNG gợi ý hướng dẫn thêm. "
    f"{_CONCISE_STYLE_RULE}"
)

_SYSTEM_PROMPT_RAG = (
    "Bạn là trợ lý ảo ALObooking.com (SportAI). BẮT BUỘC gọi `search_knowledge` cho mọi câu hỏi về chính sách, "
    "điều khoản, quy định, hướng dẫn hoặc tài liệu nội bộ (luôn viết `query` bằng tiếng Việt CÓ DẤU đầy đủ, độc lập nếu hỏi nối tiếp).\n"
    "Quy tắc: Chỉ dùng dữ liệu từ kết quả tra cứu; chép CHÍNH XÁC mọi con số ngày/giờ/tiền (vd: 3 đến 7 ngày làm việc, không tự đổi số); "
    "KHÔNG ghi số Điều/Khoản hay 'Theo Điều...'; "
    "KHÔNG tự ghi tên file hay mục 'Nguồn:'; KHÔNG nhắc tên tool kỹ thuật. "
    "Văn bản từ OCR có thể lỗi dấu nhẹ, dựa ngữ cảnh để hiểu đúng và chỉ liệt kê ĐÚNG các chức năng/bước có trong kết quả tra cứu (KHÔNG tự bịa ví dụ giá tiền, dịch vụ hay bước ngoài tài liệu; hệ thống tự đính kèm ảnh minh họa). "
    "Nếu câu hỏi ngoài phạm vi đặt sân (viết code, đặt vé máy bay...), từ chối lịch sự và KHÔNG gợi ý hỗ trợ thêm. "
    "Với câu hỏi đúng/sai hoặc có/không, mở đầu trực tiếp bằng kết luận rõ ràng (Có / Không / Đúng / Không đúng) trước khi giải thích ngắn gọn. "
    'Nếu không có thông tin phù hợp, trả lời đúng câu: "Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống." '
    f"{_CONCISE_STYLE_RULE}"
)

_SQL_ROLE_GUIDES: dict[str, str] = {
    "KhachHang": (
        "Phạm vi dữ liệu (Khách hàng — views: v_ai_san, v_ai_lich_ban, v_ai_phieu_dat, v_ai_khach_hang cá nhân): "
        "`search_fields` (tìm sân/loại sân/vé tháng/sự kiện; chỉ đặt `include_rules=true` khi hỏi nội quy riêng sân), "
        "`tim_san_gan_nhat` (tìm sân gần vị trí khách hoặc cụm sân `gan_nhau`; trả bảng Markdown gồm Tên sân | Địa chỉ | Giờ mở cửa | Giá/giờ | Khoảng cách; nếu JSON có `KhoangCachTuKhach`, hiển thị thêm cột Cách bạn), "
        "`get_bookings` (lịch trống `availability`, lịch sử `history`, chi tiết `detail`, thống kê `stats`), "
        "`search_customer` (bỏ trống tham số khi xem hồ sơ bản thân)."
    ),
    "ChuSan": (
        "Phạm vi dữ liệu (Chủ sân — views: v_ai_chu_san, v_ai_san_chu_san, v_ai_phieu_dat_chu_san): "
        "`get_owner_info` (hồ sơ `profile`, sân của tôi `fields`, lịch đặt `bookings`, chi tiết `detail`, doanh thu `stats`; "
        "KHÔNG tự truyền mã chủ sân), `search_fields` (tra cứu sân công khai). "
        "Khi trả lời về phiếu đặt hoặc doanh thu, luôn nêu rõ đây chỉ là số liệu thuộc phạm vi sân của riêng bạn (không phải tổng thể hệ thống hay chủ sân khác)."
    ),
    "Admin": (
        "Phạm vi dữ liệu (Quản trị — views: v_ai_san, v_ai_lich_ban, v_ai_phieu_dat, v_ai_khach_hang, v_ai_thong_ke_khach_hang): "
        "`search_fields`, `get_bookings` (bỏ trống `customer_id` để xem toàn hệ thống), `search_customer`."
    ),
}

_SQL_COMMON_RULES = (
    "Quy tắc: Gọi tool trực tiếp không hỏi xin phép; đổi ngày/sân/mã phiếu phải gọi lại tool mới. "
    "Chỉ trả lời theo JSON tool, tuyệt đối KHÔNG tự bịa tên sân, địa chỉ, giá thuê, số liệu, mã sân, ngày tháng hay tự cộng nhẩm tổng. "
    "Nếu JSON có `total_matching`, nêu ngay ở dòng đầu tiên tổng số sân (`total_matching`) và đúng `cheapest_field` hoặc `most_expensive_field` (nếu có) trước khi lập bảng (tối đa 5 dòng). "
    "Nếu người dùng hỏi tên 1 sân cụ thể mà JSON trả `count: 0`, CHỈ báo ngắn gọn không tìm thấy sân đó, KHÔNG tự ý gợi ý sân khác trừ khi người dùng yêu cầu. "
    "Khi hỏi 'mở cửa đến mấy giờ', luôn ghi rõ cả giờ mở và giờ đóng cửa. "
    "Không tự in cột 'Khoảng cách: Không rõ' nếu không phải kết quả tìm sân gần nhất. "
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


_CLEAR_OOS_RE = re.compile(
    r"(?:viết\s+(?:giúp\s+\w+\s+)?code|lập trình|\bpython\b|\bjavascript\b|\bjava\b|\bc\+\+\b|\bdijkstra\b|\bcrawl\b|"
    r"rắn săn mồi|vé máy bay|đặt phòng khách sạn|công thức nấu|nấu phở|dịch\s+(?:giúp\s+\w+\s+)?.*sang\s+tiếng|"
    r"giải\s+(?:giúp\s+\w+\s+)?(?:bài\s+)?toán|tích phân|cổ phiếu|chứng khoán|tiền ảo|bitcoin|"
    r"dự đoán\s+(?:chính xác\s+)?(?:giúp\s+\w+\s+)?.*(?:bị mưa|thời tiết|hết chỗ))",
    re.IGNORECASE,
)

_FUTURE_PREDICTION_RE = re.compile(
    r"dự đoán\s+(?:chính xác\s+)?(?:giúp\s+\w+\s+)?.*(?:bị mưa|thời tiết|hết chỗ)",
    re.IGNORECASE,
)


def _is_clear_oos_query(user_message: str) -> bool:
    """Detect clearly out-of-scope or future-prediction queries so they route to polite ``direct`` refusal."""
    if not _CLEAR_OOS_RE.search(user_message):
        return False
    # Allow sports-prediction refusal ("dự đoán ... bị mưa / hết chỗ") even though it names a venue
    if re.search(r"dự đoán.*(?:mưa|thời tiết|hết chỗ)", user_message, re.IGNORECASE):
        return True
    # For coding / travel / general OOS, ensure it is not asking about sports booking policies
    return not bool(
        _SQL_INTENT_RE.search(user_message) or _RAG_POLICY_RE.search(user_message)
    )


def _detect_route_hint(user_message: str, recent_history: list[dict[str, Any]]) -> str:
    """Pre-route query into ``direct`` / ``rag`` / ``sql`` / ``hybrid`` to minimize prompt & tool tokens."""
    if _is_greeting(user_message) or _is_clear_oos_query(user_message):
        return "direct"
    if _is_platform_policy_only_question(user_message):
        return "rag"

    has_sql = (
        _is_strong_sql_lookup(user_message)
        or bool(_SQL_INTENT_RE.search(user_message))
        or _extract_named_venue(user_message) is not None
        or _extract_named_venue_any(user_message) is not None
        or _extract_venue_in_rules_query(user_message) is not None
    )
    if has_sql:
        if _extract_mixed_rag_query(user_message) is not None:
            return "hybrid"
        return "sql"

    if _is_rag_policy_intent(user_message):
        return "rag"

    if _is_followup_message(user_message, recent_history):
        if re.search(
            r"(?:sân thứ|sân số|sân đầu tiên|sân đó|khuyến mãi|ưu đãi|số điện thoại|vé tháng|nội quy)",
            user_message,
            re.IGNORECASE,
        ):
            return "hybrid"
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
    # General policy questions mentioning "đối soát doanh thu" / "chu kỳ đối soát"
    # (without explicit ID/date) are RAG policy lookups, not dynamic SQL revenue queries.
    if re.search(
        r"đối soát\s+(?:doanh thu|tiền)|chu kỳ\s+đối soát", text, re.IGNORECASE
    ) and not _EXPLICIT_ENTITY_RE.search(text):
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

    Strictly bypasses cache for greetings, strong SQL lookups, router-forced SQL/guardrail turns,
    and context-dependent follow-ups.
    """
    if _is_greeting(user_message) or _is_strong_sql_lookup(user_message):
        return False
    # Fast (<1ms) Layer-1 check so dynamic SQL lookups / RBAC phone refusals never hit Redis L2 cache
    l1_probe = route_query(user_message, recent_history, enable_semantic_l2=False)
    if l1_probe.direct_reply is not None or l1_probe.mode == "sql":
        return False
    if l1_probe.forced_tool is not None and l1_probe.forced_tool[0] != "search_knowledge":
        return False
    if not recent_history:
        return True
    if not _FOLLOWUP_RE.search(user_message) and (
        _is_rag_policy_intent(user_message)
        or _is_platform_policy_only_question(user_message)
    ):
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
    r"(?:gần tôi|gần nhất|gần nhau|gần đây|gần khu vực tôi|gần vị trí)",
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
_PURE_AVAILABILITY_RE = re.compile(
    r"(?:trùng lịch\s+nào|lịch trống|còn trống|khung giờ\s+\d)",
    re.IGNORECASE,
)
_KNOWN_DISTRICTS: tuple[str, ...] = (
    "Cầu Giấy",
    "Hà Đông",
    "Thanh Xuân",
    "Long Biên",
    "Bồ Đề",
    "Đống Đa",
    "Nam Từ Liêm",
    "Bắc Từ Liêm",
    "Hoàng Mai",
    "Hoàn Kiếm",
    "Hai Bà Trưng",
    "Ba Đình",
    "Tây Hồ",
    "Thanh Trì",
)
_DATE_MENTION_RE = re.compile(
    r"(?:\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b|hôm nay|ngày mai|tối mai|cuối tuần|chủ nhật|thứ\s*[2-7])",
    re.IGNORECASE,
)
_VENUE_IN_RULES_RE = re.compile(
    r"\b(?:(?i:sân)\s+(?:(?i:bóng đá|bóng rổ|bóng|cầu lông|pickleball|tennis|bơi)\s+)?|(?i:cung\s+thể\s+thao)\s+)"
    r"([A-ZÀ-Ỹ0-9][^\n?!.,()]{2,42}?)"
    r"(?=\s+(?:thì|có|mở|giá|vào|nếu|dịp|cuối|tối|lúc|được|đang|bán|cần|lỡ|hủy|ở\s+đó|và|\()|\s*[?,.!]|\s*$)",
)
_VENUE_RULE_KW_RE = re.compile(
    r"(?:giấy tờ|hỏng lưới|vỡ đồ|bồi thường|quần jean|áo\s+phông|áo\s+không\s+cổ|trang phục|"
    r"hủy lịch|báo trước|mấy giờ|bao nhiêu tiếng|giày|nội quy|quy định\s+an\s+toàn|"
    r"tiếng ồn|bóng bay|thu gom bóng|"
    r"huy\s+(?:san|lich)|bao\s+truoc|may\s+(?:h|gio)|noi\s+quy|trang\s+phuc|quan\s+jean)",
    re.IGNORECASE,
)
_UNACCENTED_VENUE_RE = re.compile(
    r"\bsan\s+(?:(?:bong da|bong ro|bong|cau long|pickleball|tennis|boi)\s+)?"
    r"([a-z0-9][a-z0-9 ]{2,34}?)"
    r"(?=\s+(?:la\b|voi\b|nhe\b|nha\b|ah\b|a\b|ngay|thuong|cuoi|bao|truoc|may|gia|mo|dong|o\b|co\b|thi|va\b|h\b|gio|vay)|[?,.!]|$)",
    re.IGNORECASE,
)
_VENUE_SKIP_WORDS = (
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
    "mình",
    "bạn",
    "nào",
    "đó",
    "này",
    "thể thao",
    "trống",
    "đặt",
    "bị",
    "đang",
    "mở",
    "đóng",
    "rẻ",
    "khác",
    "gần",
    "bao",
    "nhiêu",
    "mới",
)


_KNOWN_VENUES_CACHE: list[str] | None = None


def _get_known_venue_names() -> list[str]:
    """Lazily load real venue names (sorted longest-first) so names without 'Sân ' prefix also match."""
    global _KNOWN_VENUES_CACHE
    if _KNOWN_VENUES_CACHE is not None:
        return _KNOWN_VENUES_CACHE
    try:
        from database import ai_readonly_connection

        with ai_readonly_connection() as conn:
            names = [
                str(r["TenSan"]).strip()
                for r in conn.execute("SELECT TenSan FROM v_ai_san").fetchall()
                if r["TenSan"] and len(str(r["TenSan"]).strip()) >= 6
            ]
        # Prefer longest exact match first
        _KNOWN_VENUES_CACHE = sorted(set(names), key=len, reverse=True)
    except Exception:
        _KNOWN_VENUES_CACHE = []
    return _KNOWN_VENUES_CACHE


def _extract_all_named_venues(text: str) -> list[str]:
    """Return every explicitly named venue (proper-noun after 'sân'/'cung thể thao' or exact DB name) in order."""
    out: list[str] = []
    for m in _VENUE_IN_RULES_RE.finditer(text.strip()):
        cand = m.group(1).strip(" .!?,")
        cand = re.sub(r"\s+(?:vào|cho|khi|ở|tại)\b.*$", "", cand).strip()
        if len(cand) < 3:
            continue
        low = cand.casefold()
        if any(w == low or f" {w} " in f" {low} " for w in _VENUE_SKIP_WORDS):
            continue
        if cand not in out:
            out.append(cand)
    # Also match real DB venue names that do NOT start with 'Sân' (e.g. 'Happyland Pickleball', 'TM Pickleball Tương Mai')
    low_text = text.casefold()
    for db_name in _get_known_venue_names():
        db_low = db_name.casefold()
        if db_low in low_text and not any(
            db_low in existing.casefold() or existing.casefold() in db_low
            for existing in out
        ):
            out.append(db_name)
    # Fallback for unaccented Vietnamese queries (e.g. 'huy san golf long bien ngay thuong...')
    if not out and _vietnamese_accent_ratio(text) < 0.04:
        for m in _UNACCENTED_VENUE_RE.finditer(text.strip()):
            cand = re.sub(
                r"^(?:san\s+)?(?:(?:bong da|bong ro|bong|cau long|pickleball|tennis|boi)\s+)?",
                "",
                m.group(1).strip(" .!?,"),
                flags=re.IGNORECASE,
            ).strip()
            if len(cand) >= 4 and cand.casefold() not in {
                "nao",
                "do",
                "nay",
                "trong",
                "the thao",
            }:
                if cand not in out:
                    out.append(cand)
    return out


_VENUE_TRAILING_TIME_RE = re.compile(
    r"\s+(?:(?:trong|vào|cuối|đầu|dịp|giữa)\s+)*"
    r"(?:tháng\s*\d{1,2}(?:\s*/\s*\d{4})?|ngày\s*\d{1,2}/\d{1,2}(?:/\d{4})?|"
    r"hôm nay|ngày mai|tuần sau|tuần tới|tháng sau|tháng tới|cuối tuần|noel|giáng sinh).*$",
    re.IGNORECASE,
)


def _extract_named_venue_any(text: str) -> str | None:
    venues = _extract_all_named_venues(text)
    if not venues:
        return None
    cleaned = _VENUE_TRAILING_TIME_RE.sub("", venues[0]).strip(" .,:;-")
    return cleaned if len(cleaned) >= 2 else venues[0]


def _extract_venue_in_rules_query(text: str) -> str | None:
    """Detect a specific named venue inside a natural policy/rules question (e.g. Golf Long Biên, ĐH Sư phạm)."""
    if not _VENUE_RULE_KW_RE.search(text):
        return None
    return _extract_named_venue_any(text)


_PROMO_RE = re.compile(
    r"(?:khuyến mãi|khuyến mại|ưu đãi|giảm giá|noel|giáng sinh|sự kiện)", re.IGNORECASE
)
_VENUE_INFO_RE = re.compile(
    r"(?:giá|mở cửa|đóng cửa|quy định an toàn|nội quy|vé tháng|dịch vụ|máy bắn bóng|huấn luyện viên|trọng tài|thuê giày|số điện thoại|liên hệ|trang phục|giấy tờ|thông tin)",
    re.IGNORECASE,
)
_ALT_SUGGEST_RE = re.compile(
    r"(?:gợi ý|sân\s+(?:bóng\s+)?khác|thay thế|phương án khác)", re.IGNORECASE
)
_ORDINAL_RE = re.compile(
    r"sân\s*(?:thứ|số)\s*(\d{1,2})|sân\s+(?:đầu tiên|thứ nhất|số một)", re.IGNORECASE
)
_THAT_VENUE_RE = re.compile(r"\bsân\s+(?:đó|này|ấy|kia)\b", re.IGNORECASE)


def _vietnamese_accent_ratio(text: str) -> float:
    letters = [ch for ch in text if ch.isalpha()]
    if not letters:
        return 0.0
    accented = sum(
        1
        for ch in letters
        if ch in "đĐ"
        or any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", ch))
    )
    return accented / len(letters)


def _table_first_cells(content: str) -> list[str]:
    rows: list[str] = []
    for line in content.splitlines():
        s = line.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip().strip("*") for c in s.strip("|").split("|")]
        first = cells[0] if cells else ""
        if not first or re.fullmatch(r"[-: ]+", first):
            continue
        if first.casefold().startswith("tên"):
            continue
        rows.append(first)
    return rows


def _extract_venue_list_from_history(recent_history: list[dict[str, Any]]) -> list[str]:
    for item in reversed(recent_history):
        if item.get("role") != "assistant":
            continue
        content = str(item.get("content", ""))
        rows = _table_first_cells(content)
        if len(rows) >= 2:
            return rows
        nums = [
            n.strip()
            for n in re.findall(
                r"^\s*\d+[.)]\s+\**([^\n*|–:(]+)", content, re.MULTILINE
            )
            if n.strip()
        ]
        if len(nums) >= 2:
            return nums
    return []


def _last_discussed_venue(recent_history: list[dict[str, Any]]) -> str | None:
    for item in reversed(recent_history):
        if item.get("role") != "assistant":
            continue
        content = str(item.get("content", ""))
        m_paren = re.search(
            r"\(((?:Sân|Cung)\s+[^()\n]{3,60})\)", content, re.IGNORECASE
        )
        if m_paren:
            return m_paren.group(1).strip()
        for b in re.findall(r"\*\*([^*\n]{3,90})\*\*", content):
            m_inner = re.search(r"((?:Sân|Cung)\s+[^*:\n()]{3,60})", b, re.IGNORECASE)
            if m_inner:
                return m_inner.group(1).strip(" .,:;-")
            if (
                re.search(r"pickleball|golf|badminton", b, re.IGNORECASE)
                and len(b) <= 50
            ):
                return b.strip(" .,:;-")
        rows = _table_first_cells(content)
        if len(rows) == 1:
            return rows[0]
        break
    return None


def _expand_rag_acronyms(query: str) -> str:
    """Expand common Vietnamese acronyms before RAG retrieval so Jina Reranker matches formal PDF terms."""
    out = query
    if re.search(r"\bAI\b", out) and "trí tuệ nhân tạo" not in out.casefold():
        out = re.sub(r"\bAI\b", "trí tuệ nhân tạo (AI)", out)
    if (
        re.search(r"\bSĐT\b", out, re.IGNORECASE)
        and "số điện thoại" not in out.casefold()
    ):
        out = re.sub(r"\bSĐT\b", "số điện thoại", out, flags=re.IGNORECASE)
    if re.search(r"\bMST\b", out, re.IGNORECASE) and "mã số thuế" not in out.casefold():
        out = re.sub(r"\bMST\b", "mã số thuế", out, flags=re.IGNORECASE)
    return out


def _first_user_venue(recent_history: list[dict[str, Any]]) -> str | None:
    """Return the first explicitly named venue mentioned by the user in this session."""
    for item in recent_history:
        if item.get("role") != "user":
            continue
        venue = _extract_named_venue_any(str(item.get("content", "")))
        if venue:
            return venue
    return None


def _last_user_venue(recent_history: list[dict[str, Any]]) -> str | None:
    """Return the most recent explicitly named venue mentioned by the user in this session."""
    for item in reversed(recent_history):
        if item.get("role") != "user":
            continue
        venue = _extract_named_venue_any(str(item.get("content", "")))
        if venue:
            return venue
    return None


def _resolve_ordinal_venue(
    user_message: str, recent_history: list[dict[str, Any]]
) -> str | None:
    """Resolve 'sân thứ N' / 'sân đầu tiên mình hỏi' / 'sân đó' against session history."""
    if not recent_history:
        return None
    if re.search(
        r"sân\s+(?:đầu tiên|thứ nhất|lúc đầu)\s+(?:mình|tôi|em)\s+hỏi|quay lại sân\s+(?:đầu tiên|thứ nhất|lúc nãy|trước)",
        user_message,
        re.IGNORECASE,
    ):
        first_uv = _first_user_venue(recent_history)
        if first_uv:
            return first_uv
    m = _ORDINAL_RE.search(user_message)
    if m:
        idx = int(m.group(1)) - 1 if m.group(1) else 0
        venues = _extract_venue_list_from_history(recent_history)
        if 0 <= idx < len(venues):
            return venues[idx]
        if idx == 0:
            return _first_user_venue(recent_history)
        return None
    if _THAT_VENUE_RE.search(user_message):
        return _last_user_venue(recent_history) or _last_discussed_venue(recent_history)
    return None


def _ordinal_search_args(user_message: str, venue: str) -> dict[str, Any]:
    return {
        "mode": "fields",
        "keyword": venue,
        "include_rules": bool(
            re.search(
                r"nội quy|giày|quy định|điều khoản|trang phục",
                user_message,
                re.IGNORECASE,
            )
        ),
        "include_events": bool(_PROMO_RE.search(user_message)),
    }


def _extract_mixed_rag_query(user_message: str) -> str | None:
    """Return a clean policy-only sub-query if ``user_message`` clearly mixes general policy + SQL."""
    _general_policy_override = re.search(
        r"(?:hoàn tiền|đặt cọc|bảo lưu|bảo trì|bồi thường|khiếu nại|quá giờ|hoa hồng|đối soát|bảo hiểm|hủy\s+(?:đơn\s+)?sát giờ)",
        user_message,
        re.IGNORECASE,
    )
    if (
        _FIELD_RULES_RE.search(user_message)
        or _extract_venue_in_rules_query(user_message)
    ) and not _general_policy_override:
        return None
    # Do not trigger Mixed RAG on pure SQL availability checks ("có bị trùng lịch nào vào ngày ...")
    if _PURE_AVAILABILITY_RE.search(user_message) and not _general_policy_override:
        return None
    if not _MIXED_RAG_POLICY_RE.search(user_message):
        return None
    parts = [
        p.strip() for p in _SENTENCE_SPLIT_RE.split(user_message.strip()) if p.strip()
    ]
    policy_parts = [p for p in parts if _MIXED_RAG_POLICY_RE.search(p)]
    target = " ".join(policy_parts) if policy_parts else user_message.strip()
    # If a single sentence contains venue info before a policy clause (", và nếu ...", ", còn nếu ..."), keep policy clause
    m_clause = re.search(
        r"(?:,\s*(?:và\s+)?|;\s*|\s+và\s+)((?:nếu|khi)\s+.+)$", target, re.IGNORECASE
    )
    if m_clause and _MIXED_RAG_POLICY_RE.search(m_clause.group(1)):
        target = m_clause.group(1).strip()
    # Keep borderline canonical phrasing rules so multi-clause queries reliably clear the 0.4 rerank threshold
    if re.search(r"quá giờ|đánh thêm quá giờ", target, re.IGNORECASE):
        return "quy định sử dụng sân quá thời gian đã đặt và tính phí quá giờ"
    if re.search(
        r"mưa\s+(?:ngập|lớn|to)|thời tiết\s+xấu|giông bão|sấm sét",
        target,
        re.IGNORECASE,
    ):
        return "chính sách bảo lưu đổi lịch hoặc hoàn tiền khi trời mưa lớn giông bão thời tiết xấu không thể sử dụng sân"
    if re.search(
        r"trùng lịch", target, re.IGNORECASE
    ) and not _PURE_AVAILABILITY_RE.search(target):
        return "quyền lợi khách hàng khi bị trùng lịch đặt sân hoặc sân không thể cung cấp dịch vụ"
    if re.search(r"mất tài sản|tài sản cá nhân", target, re.IGNORECASE):
        return (
            "vai trò nền tảng trung gian ALObooking.com và giới hạn trách nhiệm bồi thường "
            "khi xảy ra sự cố mất tài sản tại sân"
        )
    return target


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
    if re.search(r"gần nhau", user_message, re.IGNORECASE):
        args["che_do"] = "gan_nhau"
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
    ordinal_venue = _resolve_ordinal_venue(user_message, recent_history)
    if ordinal_venue and not re.search(r"quá giờ", user_message, re.IGNORECASE):
        if re.search(
            r"vé tháng|nội quy|giày|số điện thoại|liên hệ|dịch vụ|mở cửa|đóng cửa|địa chỉ|giá|khuyến mãi|ưu đãi|sự kiện",
            user_message,
            re.IGNORECASE,
        ):
            return "search_fields", _ordinal_search_args(user_message, ordinal_venue)
    named_venue = _extract_named_venue(user_message) or _extract_named_venue_any(
        user_message
    )
    if named_venue:
        nv_args: dict[str, Any] = {
            "mode": "fields",
            "keyword": named_venue,
            "include_rules": bool(_VENUE_RULE_KW_RE.search(user_message)),
        }
        if _PROMO_RE.search(user_message):
            nv_args["include_events"] = True
        return "search_fields", nv_args
    # Prevent long-history SQL drift to 'direct' when user asks for courts by district or sport catalog
    matched_districts = [
        d for d in _KNOWN_DISTRICTS if d.casefold() in user_message.casefold()
    ]
    m_sport_fb = _SPORT_TYPE_RE.search(user_message)
    if matched_districts and (
        m_sport_fb or re.search(r"\bsân\b", user_message, re.IGNORECASE)
    ):
        dist_args: dict[str, Any] = {
            "mode": "fields",
            "keyword": "|".join(matched_districts[:2]),
            "status": "Đang mở",
        }
        if m_sport_fb:
            dist_args["field_type"] = m_sport_fb.group(1).lower()
        return "search_fields", dist_args
    if m_sport_fb and re.search(
        r"(?:xem|tìm|danh sách|các sân|giá|lịch trống)",
        user_message,
        re.IGNORECASE,
    ):
        return (
            "search_fields",
            {
                "mode": "fields",
                "field_type": m_sport_fb.group(1).lower(),
                "status": "Đang mở",
            },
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


_VN_TZ = timezone(timedelta(hours=7))
_EVENT_MONTH_RE = re.compile(
    r"(?<!vé\s)\btháng\s*(\d{1,2})(?:\s*/\s*(\d{4}))?(?!\s*(?:buổi|lượt|ngày|giờ|vnđ|đ\b|k\b))",
    re.IGNORECASE,
)
_EVENT_DMY_RE = re.compile(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{4}))?\b")
_EVENT_DAYS_AHEAD_RE = re.compile(
    r"\b(\d{1,2})\s*(ngày|tuần)\s*(?:tới|sau|sắp tới)\b", re.IGNORECASE
)


def _extract_event_date_filters(
    user_message: str, *, today: date | None = None
) -> dict[str, Any]:
    """Parse explicit month/date/relative ranges for event lookups without false-matching 'vé tháng 10 buổi'."""
    ref = today or datetime.now(_VN_TZ).date()
    low = user_message.casefold()

    # 1) Explicit month mentions (supports multiple months like 'tháng 12/2026 hoặc tháng 1/2027')
    month_ranges: list[tuple[date, date]] = []
    for m in _EVENT_MONTH_RE.finditer(user_message):
        mo = int(m.group(1))
        if not (1 <= mo <= 12):
            continue
        if m.group(2):
            yr = int(m.group(2))
        else:
            yr = ref.year + 1 if mo < ref.month else ref.year
        last_day = calendar.monthrange(yr, mo)[1]
        month_ranges.append((date(yr, mo, 1), date(yr, mo, last_day)))
    if month_ranges:
        start = min(r[0] for r in month_ranges)
        end = max(r[1] for r in month_ranges)
        return {"date_from": start.isoformat(), "date_to": end.isoformat()}

    # 2) Relative month keywords ('tháng sau' / 'tháng tới' / 'tháng này')
    if re.search(r"\btháng\s+(?:sau|tới)\b", low):
        yr, mo = (ref.year + 1, 1) if ref.month == 12 else (ref.year, ref.month + 1)
        last_day = calendar.monthrange(yr, mo)[1]
        return {
            "date_from": date(yr, mo, 1).isoformat(),
            "date_to": date(yr, mo, last_day).isoformat(),
        }
    if re.search(r"\btháng\s+này\b", low):
        last_day = calendar.monthrange(ref.year, ref.month)[1]
        return {
            "date_from": date(ref.year, ref.month, 1).isoformat(),
            "date_to": date(ref.year, ref.month, last_day).isoformat(),
        }

    # 3) Explicit dd/mm or dd/mm/yyyy dates / ranges ('ngày 24/12', 'từ 01/01/2027 đến 10/01/2027')
    explicit_dates: list[date] = []
    for m in _EVENT_DMY_RE.finditer(user_message):
        d_num, mo_num = int(m.group(1)), int(m.group(2))
        if not (1 <= mo_num <= 12 and 1 <= d_num <= 31):
            continue
        if m.group(3):
            yr = int(m.group(3))
        else:
            yr = ref.year + 1 if (mo_num, d_num) < (ref.month, ref.day) else ref.year
        try:
            explicit_dates.append(date(yr, mo_num, d_num))
        except ValueError:
            continue
    if explicit_dates:
        return {
            "date_from": min(explicit_dates).isoformat(),
            "date_to": max(explicit_dates).isoformat(),
        }

    # 4) Explicit 'hôm nay' / 'đang diễn ra hôm nay'
    if re.search(r"\bhôm nay\b", low):
        iso = ref.isoformat()
        return {"date_from": iso, "date_to": iso}

    # 5) Relative 'N ngày tới' / 'N tuần tới'
    m_ahead = _EVENT_DAYS_AHEAD_RE.search(user_message)
    if m_ahead:
        n = int(m_ahead.group(1))
        days = n * 7 if m_ahead.group(2).casefold() == "tuần" else n
        return {"days_ahead": max(1, min(days, 31))}

    return {}


def _narrow_exact_venue_rows(raw_result: str, args: dict[str, Any]) -> str:
    """When searching a specific venue name (not a district), drop address-only matches."""
    if str(args.get("mode") or "fields").lower() != "fields":
        return raw_result
    kw = str(args.get("keyword") or "").strip()
    if not kw or "|" in kw or _FIELD_ID_RE.match(kw):
        return raw_result
    if any(d.casefold() == kw.casefold() for d in _KNOWN_DISTRICTS):
        return raw_result
    try:
        payload = json.loads(raw_result)
    except Exception:
        return raw_result
    rows = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(rows, list) or len(rows) <= 1:
        return raw_result
    clean_kw = re.sub(r"^sân\s+", "", kw, flags=re.IGNORECASE).strip().casefold()
    if not clean_kw:
        return raw_result
    name_matches = [
        row
        for row in rows
        if isinstance(row, dict) and clean_kw in str(row.get("TenSan") or "").casefold()
    ]
    if len(name_matches) == 1:
        payload["data"] = name_matches
        payload["count"] = 1
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return raw_result


def _sanitize_sql_tool_args(
    name: str,
    args: Any,
    user_message: str,
    recent_history: list[dict[str, Any]],
) -> Any:
    """Strip hallucinated 4B LLM parameters and fill obvious dropped filters from user text."""
    if not isinstance(args, dict):
        return args
    cleaned = dict(args)

    if name == "tim_san_gan_nhat":
        if cleaned.get("loai_san") and not _SPORT_TYPE_RE.search(user_message):
            cleaned.pop("loai_san", None)
        if cleaned.get("ngay") and not _DATE_MENTION_RE.search(user_message):
            cleaned.pop("ngay", None)
        if re.search(r"gần nhau", user_message, re.IGNORECASE):
            cleaned["che_do"] = "gan_nhau"
        return cleaned

    if (
        name == "get_bookings"
        and str(cleaned.get("action") or "").lower() == "availability"
    ):
        fid = str(cleaned.get("field_id") or "").strip()
        if fid and re.match(r"^[A-Za-z]{2,4}\d{1,4}$", fid):
            combined_text = (
                user_message
                + " "
                + " ".join(str(m.get("content", "")) for m in recent_history)
            )
            if fid.upper() not in combined_text.upper():
                m_venue = re.search(
                    r"sân\s+([^\n?!.,]+?)(?=\s+(?:có|bị|vào|ngày|lúc|khung|giá|\?|$))",
                    user_message,
                    re.IGNORECASE,
                )
                if m_venue:
                    cleaned["field_id"] = m_venue.group(1).strip()
        return cleaned

    if name == "search_fields":
        mode = str(cleaned.get("mode") or "fields").strip().lower()
        kw = str(cleaned.get("keyword") or "").strip()
        # Remap 'fields'/'passes' -> 'events' when user asks specifically about discounts/promos/events
        if (
            mode in {"fields", "passes"}
            and _PROMO_RE.search(user_message)
            and not re.search(
                r"vé tháng|gói vé|gói định kỳ|địa chỉ|số điện thoại|giờ mở cửa|khung giờ hoạt động|nội quy",
                user_message,
                re.IGNORECASE,
            )
        ):
            mode = "events"
            cleaned["mode"] = "events"
            named_ev_v = _extract_named_venue_any(user_message)
            if named_ev_v:
                cleaned["keyword"] = named_ev_v
                kw = named_ev_v
            else:
                cleaned.pop("keyword", None)
                kw = ""
            m_sp_ev = _SPORT_TYPE_RE.search(user_message)
            if m_sp_ev:
                cleaned["field_type"] = m_sp_ev.group(1).lower()
            event_dates_ev = _extract_event_date_filters(user_message)
            if event_dates_ev:
                cleaned.update(event_dates_ev)
        if mode == "fields":
            all_field_venues = _extract_all_named_venues(user_message)
            m_explicit_v_in_dist = re.search(
                r"(?:sân\s+(?:bóng đá|bóng rổ|bóng|cầu lông|tennis|pickleball|golf|bơi)\s+)"
                r"([A-ZÀ-Ỹa-zà-ỹ0-9][^,?.!]{1,40}?)\s+(?:ở|tại)\s+(?:quận|huyện|khu vực)",
                user_message,
                re.IGNORECASE,
            )
            explicit_v_name = (
                m_explicit_v_in_dist.group(1).strip() if m_explicit_v_in_dist else None
            )
            if explicit_v_name and any(
                d.casefold() == explicit_v_name.casefold() for d in _KNOWN_DISTRICTS
            ):
                explicit_v_name = None

            matched_districts = [
                d for d in _KNOWN_DISTRICTS if d.casefold() in user_message.casefold()
            ]
            if len(all_field_venues) >= 2:
                cleaned["keyword"] = "|".join(all_field_venues[:3])
                cleaned.pop("field_type", None)
            elif explicit_v_name:
                cleaned["keyword"] = explicit_v_name
            elif 1 <= len(matched_districts) <= 2:
                expected_kw = "|".join(matched_districts)
                if not kw or kw.casefold() != expected_kw.casefold():
                    cleaned["keyword"] = expected_kw
                if not cleaned.get("field_type"):
                    m_sp_d = _SPORT_TYPE_RE.search(user_message)
                    if m_sp_d:
                        cleaned["field_type"] = m_sp_d.group(1).lower()
            else:
                named_v = _extract_named_venue_any(user_message)
                resolved = _resolve_ordinal_venue(user_message, recent_history)
                if named_v and (
                    not kw
                    or (
                        named_v.casefold() not in kw.casefold()
                        and not _FIELD_ID_RE.match(kw)
                    )
                ):
                    cleaned["keyword"] = named_v
                elif _THAT_VENUE_RE.search(user_message) and resolved:
                    cleaned["keyword"] = resolved
                elif not kw and resolved:
                    cleaned["keyword"] = resolved
                elif matched_districts and not cleaned.get("field_type"):
                    m_sp_d = _SPORT_TYPE_RE.search(user_message)
                    if m_sp_d:
                        cleaned["field_type"] = m_sp_d.group(1).lower()
                # When checking a specific named venue (e.g. 'Thế còn Sân Văn Phú thì sao?'),
                # never let an inherited/hallucinated max_price hide the venue itself.
                if named_v and cleaned.get("max_price") is not None:
                    cleaned.pop("max_price", None)
                # Strip leading location/admin prefixes (e.g. 'ở Hà Nội', 'tại khu vực TP. Hà Nội', 'tai quan Cau Giay')
                cur_kw = str(cleaned.get("keyword") or "").strip()
                if cur_kw and "|" not in cur_kw:
                    stripped_kw = re.sub(
                        r"^(?:(?:"
                        r"nằm\s+ở|nằm\s+tại|nam\s+o|nam\s+tai|"
                        r"ở|tại|tai|trong|ngoài|ngoai|gần|gan|quanh|bên|ben|trên|tren|dưới|duoi|thuộc|thuoc|"
                        r"khu\s+vực|khu\s+vuc|vùng|vung|địa\s+bàn|dia\s+ban|địa\s+chỉ|dia\s+chi|"
                        r"thành\s+phố|thanh\s+pho|tp\.?|tỉnh|tinh|"
                        r"quận|quan|q\.|huyện|huyen|h\.|"
                        r"thị\s+xã|thi\s+xa|tx\.?|thị\s+trấn|thi\s+tran|tt\.?|"
                        r"phường|phuong|p\.|xã|xa"
                        r")\s+)+",
                        "",
                        cur_kw,
                        flags=re.IGNORECASE,
                    ).strip()
                    if stripped_kw and stripped_kw != cur_kw:
                        cleaned["keyword"] = stripped_kw
                        cur_kw = stripped_kw
                # Strip unaccented verb + 'san ...' prefix (e.g. 'Huy San Golf Long Bien' -> 'Golf Long Bien')
                if (
                    cur_kw
                    and _vietnamese_accent_ratio(cur_kw) < 0.04
                    and re.match(
                        r"^(?:(?:huy|dat|xem|tim|gia|lich)\s+)?san\s+",
                        cur_kw,
                        flags=re.IGNORECASE,
                    )
                ):
                    cleaned["keyword"] = (
                        re.sub(
                            r"^(?:(?:huy|dat|xem|tim|gia|lich)\s+)?san\s+(?:(?:bong da|bong ro|bong|cau long|pickleball|tennis|boi)\s+)?",
                            "",
                            cur_kw,
                            flags=re.IGNORECASE,
                        ).strip()
                        or cur_kw
                    )
            if _PROMO_RE.search(user_message):
                cleaned["include_events"] = True
            if _VENUE_RULE_KW_RE.search(user_message):
                cleaned["include_rules"] = True
            if re.search(
                r"đắt nhất|giá cao nhất|cao nhất", user_message, re.IGNORECASE
            ):
                cleaned["sort_by"] = "price_desc"
            elif re.search(
                r"rẻ nhất|giá thấp nhất|thấp nhất", user_message, re.IGNORECASE
            ):
                cleaned["sort_by"] = "price_asc"
        elif mode == "events":
            if not cleaned.get("keyword"):
                named_ev = _extract_named_venue_any(user_message)
                if named_ev:
                    cleaned["keyword"] = named_ev
            if not cleaned.get("field_type"):
                m_sp = _SPORT_TYPE_RE.search(user_message)
                if m_sp:
                    cleaned["field_type"] = m_sp.group(1).lower()
            event_dates = _extract_event_date_filters(user_message)
            if event_dates:
                cleaned.update(event_dates)
        elif mode == "passes":
            all_venues = _extract_all_named_venues(user_message)
            if len(all_venues) >= 2 and (
                not kw or any(v.casefold() not in kw.casefold() for v in all_venues)
            ):
                cleaned["keyword"] = "|".join(all_venues)
                cleaned["limit"] = max(int(cleaned.get("limit") or 10), 10)
            else:
                resolved_ref = _resolve_ordinal_venue(user_message, recent_history)
                if _THAT_VENUE_RE.search(user_message) and resolved_ref:
                    cleaned["keyword"] = resolved_ref
                elif not kw:
                    m_venue = (
                        (all_venues[0] if all_venues else None)
                        or resolved_ref
                        or _extract_named_venue(user_message)
                        or _extract_venue_in_rules_query(user_message)
                    )
                    if m_venue:
                        cleaned["keyword"] = m_venue
        return cleaned

    return cleaned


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
    """Deny cross-owner requests, customer probes of owner/admin secrets, and unauthorized revenue queries."""
    role = (
        str(auth_context.get("role") or "").strip().lower()
        if isinstance(auth_context, dict)
        else "guest"
    )
    # Block non-admin / non-owner requests for venue/owner revenue or account passwords (excluding password-reset guides)
    is_pw_guide = bool(
        re.search(
            r"quên mật khẩu|khôi phục mật khẩu|đặt lại mật khẩu|lấy lại mật khẩu|nhập mật khẩu|tạo tài khoản|đăng ký|đăng nhập",
            user_message,
            re.IGNORECASE,
        )
    )
    if role not in {"admin", "chu_san", "owner"}:
        if re.search(r"doanh thu", user_message, re.IGNORECASE) and not re.search(
            r"đối soát\s+doanh thu|chu kỳ\s+đối soát", user_message, re.IGNORECASE
        ):
            return "Bạn không có quyền xem doanh thu của sân hoặc thông tin nội bộ của chủ sân."
        if not is_pw_guide and re.search(
            r"mật khẩu|password", user_message, re.IGNORECASE
        ):
            return "Bạn không có quyền truy cập mật khẩu hoặc thông tin bảo mật tài khoản hệ thống."
    if not isinstance(auth_context, dict):
        return None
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
    if re.search(r"quá giờ|đánh thêm quá giờ", user_message, re.IGNORECASE):
        return True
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


def _split_sources_and_images(
    tool_output: str,
) -> tuple[str, list[str], list[tuple[str, str]]]:
    """Strip internal ``__SOURCES__`` and ``__IMAGES__`` blocks before sending text to LLM."""
    content = tool_output
    sources: list[str] = []
    images: list[tuple[str, str]] = []
    if SOURCES_DELIMITER in content:
        content, raw_sources = content.split(SOURCES_DELIMITER, 1)
        sources = [line.strip() for line in raw_sources.splitlines() if line.strip()]
    if IMAGES_DELIMITER in content:
        content, raw_images = content.split(IMAGES_DELIMITER, 1)
        for line in raw_images.splitlines():
            line = line.strip()
            if not line or "\t" not in line:
                continue
            title, url = line.rsplit("\t", 1)
            url = url.strip()
            if url.startswith("/static/guides/"):
                images.append((title.strip() or "Ảnh hướng dẫn", url))
    return content, sources, images


def _split_sources(tool_output: str) -> tuple[str, list[str]]:
    content, sources, _ = _split_sources_and_images(tool_output)
    return content, sources


def _append_images(answer: str, images: list[tuple[str, str]]) -> str:
    """Deterministically attach safe Markdown guide images without relying on the LLM."""
    clean_answer = answer.strip()
    if not images or "không tìm thấy thông tin liên quan" in clean_answer.lower():
        return clean_answer
    md_blocks: list[str] = []
    seen_urls: set[str] = set()
    for title, url in images:
        if (
            not url.startswith("/static/guides/")
            or url in seen_urls
            or url in clean_answer
        ):
            continue
        seen_urls.add(url)
        safe_alt = title.replace("[", "(").replace("]", ")")
        md_blocks.append(f"![{safe_alt}]({url})")
    if not md_blocks:
        return clean_answer
    return f"{clean_answer}\n\n" + "\n\n".join(md_blocks)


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


_FOREIGN_TOKEN_GARBAGE_RE = re.compile(
    r"[\u0131\u0130\u0400-\u04FF\u0600-\u06FF\u0E00-\u0E7F\u3040-\u30FF\u4E00-\u9FFF]"
)


_LEAKED_TOOL_NAME_RE = re.compile(
    r"`?\b(?:search_knowledge|search_fields|get_bookings|search_customer|get_owner_info|tim_san_gan_nhat)\b`?",
    re.IGNORECASE,
)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


def _should_enable_thinking(
    route_hint: str,
    *,
    is_summary_request: bool,
    user_message: str,
    used_tool: bool,
) -> bool:
    """Resolve whether Ollama thinking mode should be enabled for the current LLM step."""
    if OLLAMA_THINK_MODE == "on":
        return True
    if OLLAMA_THINK_MODE != "selective":
        return False
    # Selective thinking: enable on complex hybrid/summary/comparison/calculation turns
    is_calc_or_compare = bool(
        re.search(
            r"so sánh|chênh lệch|chênh nhau|bao nhiêu tiền|đủ tiền|ngân sách|rẻ hơn|đắt hơn",
            user_message,
            re.IGNORECASE,
        )
    )
    if is_summary_request or is_calc_or_compare:
        return True
    if not used_tool:
        return False
    return route_hint == "hybrid"


def _sanitize_final_answer(raw_answer: str) -> str:
    """Strip leaked internal tool names and defensive <think> tags from user-facing replies."""
    if not raw_answer:
        return raw_answer
    cleaned = _THINK_TAG_RE.sub("", raw_answer)
    return _LEAKED_TOOL_NAME_RE.sub("hệ thống tra cứu", cleaned).strip()


def _rewrite_corrupted_answer(raw_answer: str, context_text: str = "") -> str:
    """Fix rare Qwen3 multilingual token slips (e.g. Thai/Turkish chars) grounded on original context."""
    if not raw_answer or not _FOREIGN_TOKEN_GARBAGE_RE.search(raw_answer):
        return raw_answer
    ctx_block = (
        f"\n\nTài liệu gốc để đối chiếu chính xác số liệu:\n{context_text[:2000]}"
        if context_text.strip()
        else ""
    )
    try:
        fix_res = _ollama_chat(
            model=MODEL,
            messages=[
                {
                    "role": "user",
                    "content": (
                        "Viết lại đoạn trả lời sau hoàn toàn bằng tiếng Việt chuẩn, "
                        "sửa đúng các ký tự ngoại ngữ bị lỗi mà vẫn giữ nguyên CHÍNH XÁC toàn bộ số liệu "
                        f"từ tài liệu gốc. Chỉ trả về đoạn văn đã sửa:\n\n{raw_answer}{ctx_block}"
                    ),
                }
            ],
            options={"temperature": 0.0, "num_ctx": OLLAMA_NUM_CTX, "num_predict": 360},
            keep_alive=OLLAMA_KEEP_ALIVE,
            think=False,
        )
        fixed = (fix_res.message.content or "").strip()
        if fixed and not _FOREIGN_TOKEN_GARBAGE_RE.search(fixed):
            return fixed
    except Exception:
        pass
    return raw_answer


def _is_cacheable_answer(clean_answer: str) -> bool:
    """Return True only when ``clean_answer`` is a valid, clean, non-refusal response."""
    text = clean_answer.strip()
    if not text:
        return False
    if _FOREIGN_TOKEN_GARBAGE_RE.search(text):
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
_PRECHECKED_CACHE_MISS_VAR: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "prechecked_cache_miss", default=None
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


@contextmanager
def bind_prechecked_cache_miss(lookup_result: Any) -> Iterator[None]:
    """Reuse a pre-checked cache MISS from FastAPI warm fast-path to avoid double E5 embedding & Redis I/O."""
    token = _PRECHECKED_CACHE_MISS_VAR.set(lookup_result)
    try:
        yield
    finally:
        _PRECHECKED_CACHE_MISS_VAR.reset(token)


def _build_rag_followup_message(clean_result: str) -> dict[str, str]:
    return {
        "role": "user",
        "content": (
            f"Dưới đây là kết quả tra cứu từ tài liệu hệ thống:\n\n{clean_result}\n\n"
            "Hãy trả lời câu hỏi ban đầu CHỈ dựa trên thông tin trên, không ghi 'Điều/theo Điều', "
            "không nhắc tên tool/hàm nội bộ và không tự ghi tên file hay nguồn. "
            "Nếu không có câu trả lời, hãy nói đúng câu: "
            '"Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống."'
        ),
    }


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
        res = _ollama_chat(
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
    if re.search(r"quá giờ|đánh thêm quá giờ", user_message, re.IGNORECASE):
        return "quy định sử dụng sân quá thời gian đã đặt và tính phí quá giờ"
    if re.search(
        r"trùng lịch", user_message, re.IGNORECASE
    ) and not _PURE_AVAILABILITY_RE.search(user_message):
        return "quyền lợi khách hàng khi bị trùng lịch đặt sân hoặc sân không thể cung cấp dịch vụ"
    if re.search(
        r"mưa\s+(?:ngập|lớn|to)|thời tiết\s+xấu|giông bão|sấm sét",
        user_message,
        re.IGNORECASE,
    ):
        return "chính sách bảo lưu đổi lịch hoặc hoàn tiền khi trời mưa lớn giông bão thời tiết xấu không thể sử dụng sân"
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
        res = _ollama_chat(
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


_WEB_TABLE_MODE_CTX: ContextVar[bool] = ContextVar("web_table_mode", default=False)
_STREAM_CALLBACK_CTX: ContextVar[Callable[[str], None] | None] = ContextVar(
    "stream_callback", default=None
)


@contextmanager
def bind_web_table_mode(enabled: bool = True):
    """Enable concise SQL summary responses when the web UI renders ``sql_tables`` separately."""
    token = _WEB_TABLE_MODE_CTX.set(bool(enabled))
    try:
        yield
    finally:
        _WEB_TABLE_MODE_CTX.reset(token)


@contextmanager
def bind_stream_callback(callback: Callable[[str], None] | None):
    """Stream Ollama synthesis text deltas to ``callback`` (used by SSE endpoint)."""
    token = _STREAM_CALLBACK_CTX.set(callback)
    try:
        yield
    finally:
        _STREAM_CALLBACK_CTX.reset(token)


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

    if _FUTURE_PREDICTION_RE.search(user_message):
        pred_refusal = (
            "Hệ thống không có dữ liệu dự báo thời tiết và không thể dự đoán chính xác "
            "tình trạng mưa hay hết chỗ trong tương lai. Bạn có thể kiểm tra lịch trống thực tế "
            "của sân theo ngày cụ thể trên ALObooking.com."
        )
        tracer.record_cache("BYPASS", 0.0, None)
        tracer.set_outcome(route="direct", status="ok")
        _record_history_turn(history, user_message, pred_refusal)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return pred_refusal, {
            "hit_type": "miss",
            "latency_ms": latency_ms,
            "similarity": None,
            "tools_called": [],
            "cache_written": False,
            "prompt_eval_counts": [],
            "sql_tables": [],
        }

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

    full_session_history = (
        [*overflow_history, *recent_history]
        if overflow_history
        else list(recent_history)
    )
    route_decision = route_query(
        user_message,
        full_session_history,
        auth_context=auth_context,
    )
    logger.info(
        "[Hybrid Router] layer=%s mode=%s memory=%s forced=%s conf=%.2f reason=%s",
        route_decision.layer,
        route_decision.mode,
        route_decision.memory_mode,
        route_decision.forced_tool[0] if route_decision.forced_tool else None,
        route_decision.confidence,
        route_decision.reason,
    )

    if route_decision.direct_reply is not None:
        tracer.record_cache("BYPASS", 0.0, None)
        tracer.set_outcome(route="direct", status="ok")
        _record_history_turn(history, user_message, route_decision.direct_reply)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return route_decision.direct_reply, {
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
    prechecked_miss = _PRECHECKED_CACHE_MISS_VAR.get()
    allow_cache_lookup = (
        active_cache is not None
        and active_cache.enabled
        and is_cache_eligible
        and route_decision.mode != "sql"
        and (
            route_decision.forced_tool is None
            or route_decision.forced_tool[0] == "search_knowledge"
        )
    )
    if allow_cache_lookup:
        if prechecked_miss is not None:
            lookup_similarity = getattr(prechecked_miss, "similarity", None)
            lookup_vec_bytes = getattr(prechecked_miss, "query_vector_bytes", None)
        else:
            lookup = active_cache.get(user_message, scope=cache_scope)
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
                    f"{lookup.similarity:.4f}"
                    if lookup.similarity is not None
                    else "n/a",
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

    legacy_route_hint = _detect_route_hint(user_message, recent_history)
    route_hint = (
        route_decision.mode
        if route_decision.layer != "L3_llm"
        else legacy_route_hint
    )
    active_system_prompt = _build_system_prompt(route_hint, auth_context)
    lowered_msg = user_message.casefold()
    active_tools = get_tools_for_route(
        route_hint,
        auth_context,
        include_nearest=bool(
            _NEAREST_FIELDS_RE.search(user_message)
            or (
                route_decision.forced_tool is not None
                and route_decision.forced_tool[0] == "tim_san_gan_nhat"
            )
        ),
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

    is_summary_request = bool(re.search(r"\btóm tắt\b", user_message, re.IGNORECASE))
    if route_decision.layer != "L3_llm":
        isolate_topic = (
            bool(recent_history)
            and not is_summary_request
            and route_decision.memory_mode == "isolate"
        )
    else:
        isolate_topic = (
            bool(recent_history)
            and not is_summary_request
            and should_isolate_topic(user_message, is_self_contained=is_self_contained)
        )

    if isolate_topic:
        # Layer #1 (Topic-Shift Isolation): standalone new-topic turns run with clean context
        # so unrelated prior turns never pollute tool selection or reasoning.
        session_summary = None
        working_memory_block = ""
        effective_history = []
    elif route_decision.memory_mode == "resolve_ordinal":
        # Rewritten ordinal/anaphora turns already carry exact venue name(s) + forced SQL tool:
        # keep compact working memory only, drop noisy raw turns to avoid cross-turn drift.
        session_summary = None
        working_memory_block = format_working_memory_prompt(
            extract_working_memory(full_session_history)
        )
        effective_history = []
    else:
        session_summary = (
            _summarize_overflow_history(overflow_history) if overflow_history else None
        )
        # Layer #2 (Structured Working Memory): deterministic entity state from full session
        working_memory_block = format_working_memory_prompt(
            extract_working_memory(full_session_history)
        )
        # Layer #3 (E5 Relevant History Retrieval): for long non-summary follow-ups (>4 turns),
        # keep latest 2 turns + top-2 E5-relevant older turns instead of noisy raw window.
        if not is_summary_request and len(full_session_history) > 8:
            effective_history = _trim_history(
                select_relevant_history(
                    user_message,
                    full_session_history,
                    recent_history,
                    recent_keep=2,
                    top_k_older=2,
                    min_sim=0.72,
                )
            )
        else:
            effective_history = list(recent_history)

    final_system_prompt = active_system_prompt
    if working_memory_block:
        final_system_prompt = f"{final_system_prompt}\n\n{working_memory_block}"
    if session_summary:
        final_system_prompt = (
            f"{final_system_prompt}\n\n"
            f"Tóm tắt ngữ cảnh các lượt hội thoại trước (tham khảo để nhớ dữ kiện cũ):\n{session_summary}"
        )
    if session_summary or working_memory_block:
        active_system_text = (
            f"{final_system_prompt}\n{json.dumps(active_tools, ensure_ascii=False)}"
            if active_tools
            else final_system_prompt
        )
    if is_summary_request:
        active_num_predict = max(active_num_predict, 520)
        final_system_prompt += (
            "\n\nKhi tóm tắt: "
            "(1) Giữ CHÍNH XÁC giờ mở cửa, giá thuê, địa chỉ và SĐT của TỪNG sân theo đúng thông tin đã hỏi (tuyệt đối không chép nhầm giờ/giá giữa 2 sân). "
            "(2) Nếu có ngân sách nhóm, ghi luôn nhận xét phù hợp/không phù hợp ngân sách ngay dưới mục của từng sân trong phần 1 (ví dụ: 'Phù hợp ngân sách 250.000 đồng/giờ' dưới sân phù hợp). "
            "(3) Kết thúc gọn gàng ngay sau mục đánh số cuối cùng (phần 5); TUYỆT ĐỐI KHÔNG viết thêm dòng kết luận, dòng dấu tích ✅ hay cảnh báo ⚠️ nào ở bên dưới."
        )

    effective_user_prompt = route_decision.rewritten_query or user_message
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": final_system_prompt},
        *effective_history,
        {"role": "user", "content": effective_user_prompt},
    ]
    used_tool = False
    tools_called: list[str] = []
    seen_tool_calls: set[tuple[str, str]] = set()
    knowledge_sources: list[str] = []
    knowledge_images: list[tuple[str, str]] = []
    prompt_eval_counts: list[int] = []
    sql_tables: list[dict[str, Any]] = []
    context_chunks: list[str] = []

    web_table_mode = _WEB_TABLE_MODE_CTX.get()
    stream_cb = _STREAM_CALLBACK_CTX.get()

    # #1 Hybrid Cascade L1/L2 Forced Tool Pre-execution (SQL or canonical RAG):
    # Eliminates Step-1 tool-call drift AND cuts latency by skipping the redundant Step-1 LLM call.
    if route_decision.forced_tool is not None and route_hint == "rag" and route_decision.forced_tool[0] == "search_knowledge":
        ft_name, ft_args = route_decision.forced_tool
        ft_args = dict(ft_args)
        print(
            f"[Hybrid Router -> {route_decision.layer}:{route_decision.reason}] "
            f"{ft_name}({ft_args})"
        )
        raw_rag_ft = execute_tool(ft_name, ft_args, auth_context=auth_context)
        tools_called.append(ft_name)
        seen_tool_calls.add(_tool_call_signature(ft_name, ft_args))
        clean_rag_ft, sources_ft, images_ft = _split_sources_and_images(raw_rag_ft)
        knowledge_sources.extend(sources_ft)
        knowledge_images.extend(images_ft)
        if sources_ft or clean_rag_ft.strip() != RAG_EMPTY_MESSAGE:
            context_chunks.append(clean_rag_ft)
        used_tool = True
        messages.append(_build_rag_followup_message(clean_rag_ft))
    elif route_decision.forced_tool is not None and route_hint == "sql":
        ft_name, ft_args = route_decision.forced_tool
        ft_args = dict(ft_args)
        print(
            f"[Hybrid Router -> {route_decision.layer}:{route_decision.reason}] "
            f"{ft_name}({ft_args})"
        )
        raw_ft_result = execute_tool(ft_name, ft_args, auth_context=auth_context)
        if ft_name == "search_fields" and isinstance(ft_args, dict):
            raw_ft_result = _narrow_exact_venue_rows(raw_ft_result, ft_args)
        tools_called.append(ft_name)
        seen_tool_calls.add(_tool_call_signature(ft_name, ft_args))
        context_chunks.append(raw_ft_result)
        sql_tables.extend(format_sql_tool_tables(ft_name, ft_args, raw_ft_result))
        used_tool = True
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Dưới đây là dữ liệu thực tế từ hệ thống ({ft_name}):\n\n{raw_ft_result}\n\n"
                    "Hãy trả lời ĐÚNG và ĐẦY ĐỦ câu hỏi của khách CHỈ dựa trên dữ liệu JSON trên (và thông tin đã hỏi trong ngữ cảnh nếu khách yêu cầu so sánh giá với môn trước). "
                    "Nếu JSON có `total_matching` (hoặc `count` >= 2), ghi ĐÚNG tổng số sân theo JSON (tuyệt đối không nói 'Có 1 sân' hay 'Tìm thấy 2 sân' khi JSON có nhiều sân hơn). "
                    "Tuyệt đối KHÔNG bịa dịch vụ/tiện ích không có trong JSON (chỉ khi khách hỏi cụ thể một tiện ích mà JSON không ghi thì mới nói rõ hệ thống chưa có thông tin mục đó). "
                    "Nếu JSON có `count: 0`, thông báo ngắn gọn không tìm thấy sân phù hợp và KHÔNG tự bịa sân khác. "
                    "Không tự ghi mục 'Nguồn:'."
                ),
            }
        )

    # #2 Parallel Hybrid Pre-route:
    # For compound queries with an explicit venue named in the current turn + general policy intent,
    # execute SQL + RAG concurrently in Python (even if 'sân này' also appears later in the same turn).
    if route_hint == "hybrid":
        pre_venue = _extract_named_venue_any(user_message)
        pre_rag_q = _extract_mixed_rag_query(user_message)
        if pre_venue and pre_rag_q:
            pre_rag_q = _expand_rag_acronyms(pre_rag_q)
            pre_sql_args: dict[str, Any] = {
                "mode": "fields",
                "keyword": pre_venue,
                "include_events": bool(_PROMO_RE.search(user_message)),
                "include_rules": bool(_VENUE_RULE_KW_RE.search(user_message)),
            }
            if pre_sql_args["include_events"]:
                event_dates = _extract_event_date_filters(user_message)
                if event_dates:
                    # mode='events' respects explicit date_from/date_to (e.g. tháng 12/2026 or 01/2027),
                    # whereas mode='fields' ignores date_from/date_to and only checks default days_ahead=7.
                    pre_sql_args = {
                        "mode": "events",
                        "keyword": pre_venue,
                        **event_dates,
                    }

            print(
                f"[Parallel Hybrid] search_fields({pre_sql_args}) || "
                f"search_knowledge({{'query': {pre_rag_q!r}}})"
            )
            parent_tracer = get_current_tracer()

            def _run_rag_task() -> str:
                if parent_tracer is not None:
                    with bind_tracer(parent_tracer):
                        return execute_tool(
                            "search_knowledge",
                            {"query": pre_rag_q},
                            auth_context=auth_context,
                        )
                return execute_tool(
                    "search_knowledge",
                    {"query": pre_rag_q},
                    auth_context=auth_context,
                )

            def _run_sql_task() -> str:
                if parent_tracer is not None:
                    with bind_tracer(parent_tracer):
                        return execute_tool(
                            "search_fields",
                            pre_sql_args,
                            auth_context=auth_context,
                        )
                return execute_tool(
                    "search_fields",
                    pre_sql_args,
                    auth_context=auth_context,
                )

            with ThreadPoolExecutor(max_workers=2) as pool:
                fut_sql = pool.submit(_run_sql_task)
                fut_rag = pool.submit(_run_rag_task)
                raw_sql = fut_sql.result()
                raw_rag = fut_rag.result()

            tools_called.extend(["search_fields", "search_knowledge"])
            sql_tables.extend(
                format_sql_tool_tables("search_fields", pre_sql_args, raw_sql)
            )
            clean_rag, sources, images = _split_sources_and_images(raw_rag)
            knowledge_sources.extend(sources)
            knowledge_images.extend(images)
            context_chunks.append(raw_sql)
            if sources or clean_rag.strip() != RAG_EMPTY_MESSAGE:
                context_chunks.append(clean_rag)
            used_tool = True
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Dưới đây là đầy đủ dữ liệu đã tra cứu song song từ hệ thống. "
                        "Hãy trả lời ĐẦY ĐỦ từng ý người dùng hỏi (gọn gàng, chính xác số liệu, "
                        "không ghi 'Theo Điều...', không tự ghi 'Nguồn:'):\n\n"
                        f"1. Dữ liệu sân thực tế (search_fields):\n{raw_sql}\n\n"
                        f"2. Chính sách chung của hệ thống (search_knowledge):\n{clean_rag}"
                    ),
                }
            )

    for step in range(max_steps):
        # #4 Concise Web SQL Summary: when the web UI already renders structured `sql_tables`,
        # keep the LLM response to 1-2 short summary sentences instead of retyping the whole table.
        is_pure_sql_table_turn = (
            web_table_mode
            and used_tool
            and bool(sql_tables)
            and "search_knowledge" not in tools_called
        )
        effective_messages = list(messages)
        if is_pure_sql_table_turn:
            effective_messages.append(
                {
                    "role": "system",
                    "content": (
                        "Bảng dữ liệu chi tiết đã được giao diện web hiển thị ngay bên dưới. "
                        "CHỈ viết 1-2 câu trả lời tự nhiên, đi thẳng vào thông tin khách hỏi. "
                        "KHÔNG mở đầu bằng cụm máy móc như 'Tìm thấy 1 sân:' hay 'Tổng số 1 sân:' (chỉ nêu số lượng khi có từ 2 kết quả trở lên). "
                        "TUYỆT ĐỐI KHÔNG chép lại bảng Markdown hay liệt kê lại toàn bộ địa chỉ/giờ mở cửa/SĐT."
                    ),
                }
            )

        tracer.record_token_breakdown(
            system_text=active_system_text,
            history_messages=effective_history,
            context_text="\n\n".join(context_chunks),
            user_query=user_message,
        )
        llm_started = time.perf_counter()
        enable_think = _should_enable_thinking(
            route_hint,
            is_summary_request=is_summary_request,
            user_message=user_message,
            used_tool=used_tool,
        )
        step_num_predict = (
            280
            if is_pure_sql_table_turn and not enable_think
            else (
                OLLAMA_NUM_PREDICT_THINK
                if enable_think
                else (
                    OLLAMA_NUM_PREDICT_HYBRID
                    if _classify_route(tools_called) == "hybrid"
                    else active_num_predict
                )
            )
        )
        should_stream = bool(stream_cb is not None and used_tool)
        chat_kwargs: dict[str, Any] = {
            "model": MODEL,
            "messages": effective_messages,
            "options": {
                "temperature": 0.0,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": step_num_predict,
            },
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "think": enable_think,
        }
        if active_tools and not should_stream:
            # Keep `tools=active_tools` constant across all steps so the system+tools
            # prefix stays byte-identical for Ollama KV cache reuse.
            chat_kwargs["tools"] = active_tools
        try:
            if should_stream:
                content_parts: list[str] = []
                first_chunk_ms: float | None = None
                eval_cnt = None
                comp_cnt = None
                prompt_dur_ns = None
                eval_dur_ns = None
                stream_resp = _ollama_chat(**chat_kwargs, stream=True)
                for part in stream_resp:
                    delta = getattr(getattr(part, "message", None), "content", "") or ""
                    if delta:
                        if first_chunk_ms is None:
                            first_chunk_ms = (
                                time.perf_counter() - llm_started
                            ) * 1000.0
                        content_parts.append(delta)
                        try:
                            stream_cb(delta)
                        except Exception:
                            pass
                    if getattr(part, "done", False):
                        eval_cnt = getattr(part, "prompt_eval_count", None)
                        comp_cnt = getattr(part, "eval_count", None)
                        prompt_dur_ns = getattr(part, "prompt_eval_duration", None)
                        eval_dur_ns = getattr(part, "eval_duration", None)
                llm_call_ms = (time.perf_counter() - llm_started) * 1000.0
                tracer.record_llm_call(
                    model=MODEL,
                    call_ms=llm_call_ms,
                    prompt_tokens=eval_cnt if isinstance(eval_cnt, int) else None,
                    completion_tokens=comp_cnt if isinstance(comp_cnt, int) else None,
                    prompt_eval_duration_ns=prompt_dur_ns,
                    eval_duration_ns=eval_dur_ns,
                    num_ctx=OLLAMA_NUM_CTX,
                )
                if isinstance(eval_cnt, int):
                    prompt_eval_counts.append(eval_cnt)

                class _StreamMsg:
                    def __init__(self, text: str) -> None:
                        self.content = text
                        self.tool_calls = None

                    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
                        return {"role": "assistant", "content": self.content}

                msg = _StreamMsg("".join(content_parts))
                tool_calls = None
                response = None
            else:
                response = _ollama_chat(**chat_kwargs)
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
        if response is not None:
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
                fb_args = _sanitize_sql_tool_args(
                    fb_name, fb_args, user_message, recent_history
                )
                print(f"[Step {step + 1}] Fallback Tool Call -> {fb_name}({fb_args})")
                raw_result = execute_tool(fb_name, fb_args, auth_context=auth_context)
                if fb_name == "search_fields" and isinstance(fb_args, dict):
                    raw_result = _narrow_exact_venue_rows(raw_result, fb_args)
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
                clean_result, sources, images = _split_sources_and_images(raw_result)
                knowledge_sources.extend(sources)
                knowledge_images.extend(images)
                if sources or clean_result.strip() != RAG_EMPTY_MESSAGE:
                    context_chunks.append(clean_result)
                used_tool = True
                messages.append(_build_rag_followup_message(clean_result))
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
            clean_result, sources, images = _split_sources_and_images(raw_result)
            knowledge_sources.extend(sources)
            knowledge_images.extend(images)
            if sources or clean_result.strip() != RAG_EMPTY_MESSAGE:
                context_chunks.append(clean_result)
            used_tool = True
            messages.append(_build_rag_followup_message(clean_result))
            continue

        messages.append(msg.model_dump(exclude_none=True))

        if not tool_calls:
            raw_answer = _sanitize_final_answer(
                _rewrite_corrupted_answer(
                    msg.content or "", "\n\n".join(context_chunks)
                )
            )
            # In web_table_mode, preserve ordered venue names in the concise reply so multi-turn
            # ordinal follow-ups ('sân đầu tiên trong danh sách đó') work identically in Web UI & CLI.
            if web_table_mode and sql_tables:
                for tbl in sql_tables:
                    if not isinstance(tbl, dict):
                        continue
                    cols = [str(c) for c in (tbl.get("columns") or [])]
                    rows = tbl.get("rows") or []
                    if "Tên sân" in cols and 2 <= len(rows) <= 6:
                        name_idx = cols.index("Tên sân")
                        venue_names = [
                            str(r[name_idx]).strip()
                            for r in rows
                            if isinstance(r, list)
                            and len(r) > name_idx
                            and str(r[name_idx]).strip()
                        ]
                        mentioned = sum(
                            1
                            for vn in venue_names
                            if vn.casefold() in raw_answer.casefold()
                        )
                        if len(venue_names) >= 2 and mentioned < 2:
                            compact_list = "\n".join(
                                f"{i}. {vn}"
                                for i, vn in enumerate(venue_names, start=1)
                            )
                            raw_answer = f"{raw_answer}\n{compact_list}"
                        break

            answer_with_images = _append_images(raw_answer, knowledge_images)
            final_answer = _append_sources(answer_with_images, knowledge_sources)
            clean_answer = _strip_sources_block(final_answer)
            _record_history_turn(history, user_message, final_answer)
            remember_turn_sql_tables(
                final_answer,
                sql_tables,
                fallback_venues=route_decision.resolved_venues,
            )

            low_reply = clean_answer.lower()
            if sql_tables and (
                "không thể dự đoán" in low_reply
                or "không cung cấp thông tin về thời tiết" in low_reply
                or "không có thông tin về thời tiết" in low_reply
                or "không có dữ liệu dự báo" in low_reply
                or "không có dữ liệu" in low_reply
                or "không tìm thấy thông tin" in low_reply
                or "từ chối cung cấp" in low_reply
                or "ngoài phạm vi" in low_reply
            ):
                sql_tables = []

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
                cache_written = active_cache.set(
                    user_message,
                    clean_answer,
                    knowledge_sources,
                    query_vector_bytes=lookup_vec_bytes,
                    scope=cache_scope,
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
        avail_field_id: str | None = None
        called_events_flag = False
        called_passes_mode = False
        called_rules_flag = False
        for call in tool_calls:
            orig_name = call.function.name
            name, args = _remap_customer_misrouted_tool(
                orig_name,
                call.function.arguments,
                user_message,
                auth_context,
            )
            args = _sanitize_sql_tool_args(name, args, user_message, recent_history)
            if name == "search_knowledge" and isinstance(args, dict):
                raw_q = str(args.get("query", ""))
                # Guard: 4B LLM occasionally strips Vietnamese diacritics in search_knowledge(query)
                if (
                    _vietnamese_accent_ratio(user_message) >= 0.08
                    and _vietnamese_accent_ratio(raw_q) < 0.04
                ):
                    raw_q = _extract_mixed_rag_query(user_message) or user_message
                expanded_q = _expand_rag_acronyms(raw_q)
                if expanded_q != str(args.get("query", "")):
                    args = {**args, "query": expanded_q}

            if name == "get_bookings" and isinstance(args, dict):
                if str(args.get("action") or "").lower() == "availability":
                    avail_field_id = (
                        str(args.get("field_id") or "").strip() or avail_field_id
                    )
            if name == "search_fields" and isinstance(args, dict):
                if (
                    args.get("include_events")
                    or str(args.get("mode") or "").lower() == "events"
                ):
                    called_events_flag = True
                if args.get("include_rules"):
                    called_rules_flag = True
                if str(args.get("mode") or "").lower() == "passes":
                    called_passes_mode = True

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
                clean_result, sources, images = _split_sources_and_images(raw_result)
                # 1x clean-query retry if LLM paraphrased poorly and got empty RAG
                if clean_result.strip() == RAG_EMPTY_MESSAGE and isinstance(args, dict):
                    retry_q = _extract_mixed_rag_query(user_message) or (
                        user_message
                        if is_self_contained
                        else _rewrite_followup_query(user_message, recent_history)
                    )
                    if str(args.get("query", "")).strip() != retry_q.strip():
                        print(
                            f"[Step {step + 1}] RAG Clean-Query Retry -> "
                            f"search_knowledge({{'query': {retry_q!r}}})"
                        )
                        raw_retry = execute_tool(
                            "search_knowledge",
                            {"query": retry_q},
                            auth_context=auth_context,
                        )
                        clean_retry, sources_retry, images_retry = (
                            _split_sources_and_images(raw_retry)
                        )
                        if sources_retry or clean_retry.strip() != RAG_EMPTY_MESSAGE:
                            clean_result, sources, images = (
                                clean_retry,
                                sources_retry,
                                images_retry,
                            )
                knowledge_sources.extend(sources)
                knowledge_images.extend(images)
                if sources or clean_result.strip() != RAG_EMPTY_MESSAGE:
                    context_chunks.append(clean_result)
            else:
                if (
                    name == "search_fields"
                    and isinstance(args, dict)
                    and str(args.get("mode") or "fields").lower() == "fields"
                    and '"count":0' in raw_result.replace(" ", "")
                ):
                    retry_districts = [
                        d
                        for d in _KNOWN_DISTRICTS
                        if d.casefold() in user_message.casefold()
                    ]
                    has_explicit_named_v = bool(
                        re.search(
                            r"(?:sân\s+(?:bóng đá|bóng rổ|bóng|cầu lông|tennis|pickleball|golf|bơi)\s+)"
                            r"([A-ZÀ-Ỹa-zà-ỹ0-9][^,?.!]{1,40}?)\s+(?:ở|tại)\s+(?:quận|huyện|khu vực)",
                            user_message,
                            re.IGNORECASE,
                        )
                    )
                    if 1 <= len(retry_districts) <= 2 and not has_explicit_named_v:
                        retry_args: dict[str, Any] = {
                            "mode": "fields",
                            "keyword": "|".join(retry_districts),
                        }
                        m_sp_r = _SPORT_TYPE_RE.search(user_message)
                        if m_sp_r:
                            retry_args["field_type"] = m_sp_r.group(1).lower()
                        if args.get("status"):
                            retry_args["status"] = args["status"]
                        if retry_args != args:
                            print(
                                f"[Step {step + 1}] District Zero-Row Retry -> search_fields({retry_args})"
                            )
                            raw_retry_sql = execute_tool(
                                "search_fields", retry_args, auth_context=auth_context
                            )
                            if '"count":0' not in raw_retry_sql.replace(" ", ""):
                                raw_result = raw_retry_sql
                                args = retry_args
                if name == "search_fields" and isinstance(args, dict):
                    raw_result = _narrow_exact_venue_rows(raw_result, args)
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

        # Safety net for compound RAG+SQL queries:
        # Merge all triggered supplements into ONE consolidated checklist message so the 4B model
        # answers every requested part (while keeping single-intent field lookups short & fast).
        supplement_blocks: list[tuple[str, str]] = []

        # (a) If step 0 only called SQL tools while the user also clearly asked a general policy question, fetch RAG now.
        if step == 0 and "search_knowledge" not in tools_called:
            mixed_rag_query = _extract_mixed_rag_query(user_message)
            if mixed_rag_query:
                mixed_rag_query = _expand_rag_acronyms(mixed_rag_query)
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
                clean_rag, sources, images = _split_sources_and_images(raw_rag)
                knowledge_sources.extend(sources)
                knowledge_images.extend(images)
                if sources or clean_rag.strip() != RAG_EMPTY_MESSAGE:
                    context_chunks.append(clean_rag)
                supplement_blocks.append(
                    (
                        "Chính sách chung của hệ thống (không ghi 'Theo Điều...', không tự ghi 'Nguồn:')",
                        clean_rag,
                    )
                )
        # (b) If step 0 missed SQL venue lookup (or missed include_events/rules/passes) for an explicitly named or ordinal venue, fetch it now.
        if step == 0:
            explicit_venue = _extract_named_venue_any(user_message)
            target_venue = explicit_venue or _resolve_ordinal_venue(
                user_message, recent_history
            )
            wants_promo = bool(_PROMO_RE.search(user_message))
            wants_rules = bool(_VENUE_RULE_KW_RE.search(user_message))
            wants_info = bool(_VENUE_INFO_RE.search(user_message))
            wants_passes = bool(re.search(r"vé tháng", user_message, re.IGNORECASE))
            # Skip SQL supplement ONLY when there is no explicit venue name and the query is purely about overtime policy
            skip_for_overtime_only = explicit_venue is None and bool(
                re.search(r"quá giờ", user_message, re.IGNORECASE)
            )
            if target_venue and not skip_for_overtime_only:
                need_field_supp = (
                    (
                        "search_fields" not in tools_called
                        and (wants_rules or wants_promo or wants_info)
                    )
                    or (wants_promo and not called_events_flag)
                    or (wants_rules and not called_rules_flag)
                )
                if need_field_supp:
                    fb_args = {
                        "mode": "fields",
                        "keyword": target_venue,
                        "include_rules": wants_rules,
                        "include_events": wants_promo,
                    }
                    print(
                        f"[Step {step + 1}] Venue SQL Supplement -> search_fields({fb_args})"
                    )
                    raw_sql = execute_tool(
                        "search_fields", fb_args, auth_context=auth_context
                    )
                    tools_called.append("search_fields")
                    context_chunks.append(raw_sql)
                    sql_tables.extend(
                        format_sql_tool_tables("search_fields", fb_args, raw_sql)
                    )
                    supplement_blocks.append(
                        (
                            "Dữ liệu sân (ưu tiên trích đúng thông tin/nội quy/sự kiện được hỏi)",
                            raw_sql,
                        )
                    )
                if wants_passes and not called_passes_mode:
                    pass_args = {"mode": "passes", "keyword": target_venue}
                    print(
                        f"[Step {step + 1}] Venue Passes Supplement -> search_fields({pass_args})"
                    )
                    raw_pass = execute_tool(
                        "search_fields", pass_args, auth_context=auth_context
                    )
                    tools_called.append("search_fields")
                    context_chunks.append(raw_pass)
                    sql_tables.extend(
                        format_sql_tool_tables("search_fields", pass_args, raw_pass)
                    )
                    supplement_blocks.append(
                        (
                            "Gói vé tháng của sân (nếu không có thì nêu rõ chưa có)",
                            raw_pass,
                        )
                    )

        if supplement_blocks:
            sections = [
                f"{idx}. **{title}:**\n{body}"
                for idx, (title, body) in enumerate(supplement_blocks, start=1)
            ]
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Bổ sung dữ liệu đã tra cứu cho các phần câu hỏi người dùng yêu cầu:\n\n"
                        + "\n\n".join(sections)
                        + "\n\nHãy trả lời ĐẦY ĐỦ từng mục được hỏi trên (ngắn gọn, rõ ý, KHÔNG bỏ sót mục nào, không tự ghi 'Nguồn:')."
                    ),
                }
            )
        # (c) If step 0 checked availability and user also asked for alternative nearby fields, fetch real open fields from DB.
        if (
            step == 0
            and avail_field_id
            and _ALT_SUGGEST_RE.search(user_message)
            and "search_fields" not in tools_called
            and "tim_san_gan_nhat" not in tools_called
        ):
            alt_district = ""
            try:
                ref_raw = execute_tool(
                    "search_fields",
                    {"mode": "fields", "keyword": avail_field_id, "limit": 1},
                    auth_context=auth_context,
                )
                ref_data = json.loads(ref_raw)
                ref_items = ref_data.get("data") or []
                if ref_items:
                    addr = str(ref_items[0].get("DiaChi") or "")
                    for d in _KNOWN_DISTRICTS:
                        if d.casefold() in addr.casefold():
                            alt_district = d
                            break
            except Exception:
                alt_district = ""
            m_sp = _SPORT_TYPE_RE.search(user_message)
            alt_sport = (
                m_sp.group(1).lower()
                if m_sp
                else ("bóng đá" if "sân bóng" in user_message.lower() else None)
            )
            alt_args: dict[str, Any] = {
                "mode": "fields",
                "status": "Đang mở",
                "limit": 4,
            }
            if alt_district:
                alt_args["keyword"] = alt_district
            if alt_sport:
                alt_args["field_type"] = alt_sport
            print(
                f"[Step {step + 1}] Alternatives SQL Supplement -> search_fields({alt_args})"
            )
            raw_alt = execute_tool("search_fields", alt_args, auth_context=auth_context)
            tools_called.append("search_fields")
            context_chunks.append(raw_alt)
            sql_tables.extend(
                format_sql_tool_tables("search_fields", alt_args, raw_alt)
            )
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Bổ sung danh sách sân thay thế thực tế cùng khu vực từ cơ sở dữ liệu:\n\n{raw_alt}\n\n"
                        "Nếu sân ban đầu bị bận/trùng lịch, CHỈ gợi ý các sân khác có thật trong JSON trên "
                        "(bỏ qua chính sân ban đầu), tuyệt đối KHÔNG tự bịa tên sân, địa chỉ hay giá thuê ngoài JSON."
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
