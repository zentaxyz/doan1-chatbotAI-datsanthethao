from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

import ollama

from cache import HybridResponseCache, get_cache_stats, get_hybrid_cache
from tools.tool_definitions import TOOLS
from tools.tool_executor import SOURCES_DELIMITER, execute_tool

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
    "chào",
    "chào bạn",
    "hello",
    "hi",
    "cảm ơn",
    "cảm ơn bạn",
    "ok",
}

_STRONG_SQL_LOOKUP_RE = re.compile(
    r"(?:\b(?:sb|pd|kh)\d+\b|tìm sân|danh sách sân|có những sân|sân nào|"
    r"loại sân|vé tháng|nội quy(?: riêng)?(?: của)? sân|điều khoản riêng|"
    r"sự kiện|còn trống|(?:kiểm tra|xem|tra|hỏi)\s+(?:giúp\s+tôi\s+)?lịch trống|lịch trống\s+(?:của\s+)?sân|"
    r"khung giờ trống|đang mở|đã đóng|"
    r"lịch sử đặt|đơn đặt của tôi|xem phiếu|chi tiết phiếu|phiếu đặt|mã phiếu|"
    r"thống kê|tổng tiền|hồ sơ|thông tin khách|số điện thoại|chusan|chủ sân bí mật)",
    re.IGNORECASE,
)

_SQL_INTENT_RE = re.compile(
    r"(?:sân bóng|sân cầu lông|sân pickleball|sân tennis|sân bóng rổ|sân bơi|sân golf)",
    re.IGNORECASE,
)

_RAG_POLICY_RE = re.compile(
    r"(?:điều khoản|chính sách|quy định|hoàn tiền|hủy đơn|hủy đặt|hủy lịch|"
    r"đổi lịch|đổi ngày|đổi giờ|đặt cọc|đến muộn|thời tiết|mưa lớn|giông bão|khiếu nại|"
    r"đối soát|hoa hồng|phí dịch vụ|phí đăng ký|thu phí|bảo mật|dữ liệu cá nhân|"
    r"thông tin cá nhân|bảo vệ|sở hữu trí tuệ|nghiêm cấm|vai trò|trung gian|trùng lịch|"
    r"định kỳ|bảo lưu|chuyển buổi|đánh giá|tài khoản|tranh chấp|chờ xác nhận|niêm yết|"
    r"thanh toán trực tiếp|khóa khung giờ|chủ sân có được|chủ sân có thể)",
    re.IGNORECASE,
)

# High-precision policy triggers used for compound RAG+SQL safety net (never fires on pure SQL)
_MIXED_RAG_POLICY_RE = re.compile(
    r"(?:chính sách|quy định|hoàn tiền|hủy đơn|hủy đặt|hủy lịch|"
    r"đổi lịch|đổi ngày|đổi giờ|đặt cọc|đến muộn|thời tiết|mưa lớn|giông bão|khiếu nại|"
    r"đối soát|hoa hồng|phí dịch vụ|phí đăng ký|thu phí|bảo mật|dữ liệu cá nhân|"
    r"thông tin cá nhân|sở hữu trí tuệ|nghiêm cấm|vai trò|trung gian|trùng lịch|"
    r"định kỳ|bảo lưu|chuyển buổi|đăng ký tài khoản|tranh chấp|chờ xác nhận|niêm yết|"
    r"thanh toán trực tiếp|khóa khung giờ|chủ sân có được|chủ sân có thể)",
    re.IGNORECASE,
)

_FOLLOWUP_RE = re.compile(
    r"(?:^(?:vậy|thế|còn|nhưng|nếu vậy|thế còn)\b|\b(?:đó|này|ấy|kia|thì sao|như vậy|của nó|sân đó|phiếu đó|bên kia)\b)",
    re.IGNORECASE,
)

SYSTEM_PROMPT = """Bạn là trợ lý ảo của nền tảng đặt sân thể thao ALObooking.com. Tuân thủ nghiêm ngặt quy tắc chọn tool:

1) PHÂN LUỒNG TOOL (gọi trực tiếp, KHÔNG hỏi xin phép "Bạn có muốn tôi tra cứu không?"):
   - Chính sách, điều khoản, quy định CHUNG của nền tảng ALObooking.com (đặt cọc, hủy/đổi lịch, hoàn tiền, đến muộn, thời tiết xấu, tài khoản, bảo mật, dữ liệu cá nhân, khiếu nại, vai trò website, phí dịch vụ, đối soát chủ sân...) -> gọi `search_knowledge`.
   - Dữ liệu thực tế về sân -> gọi `search_fields` (luôn giữ dấu tiếng Việt trong tham số):
     * Tìm/liệt kê danh sách sân hoặc hỏi thông tin chung của 1 sân (tên, địa chỉ, giá, dịch vụ, trạng thái) -> `mode="fields"`, BẮT BUỘC `include_rules=false`, `include_events=false`.
     * CHỈ đặt `include_rules=true` khi câu hỏi nhắc rõ tới "nội quy" hoặc "điều khoản riêng" của một sân cụ thể -> gọi `search_fields(mode="fields", keyword="<tên/mã sân>", include_rules=true)`, KHÔNG gọi `search_knowledge`.
     * Chỉ dùng `mode="field_types"` khi hỏi "hệ thống có những loại sân thể thao nào?"; `mode="passes"` khi hỏi vé tháng theo tên sân; `mode="events"` khi hỏi sự kiện sắp tới.
   - Lịch sử đặt sân (`action="history"`), chi tiết 1 mã phiếu (`action="detail"`, kèm `booking_id`), thống kê đặt sân (`action="stats"`), hoặc kiểm tra lịch trống của sân theo ngày (`action="availability"`, kèm `field_id`, `date`) -> gọi `get_bookings`.
   - Tra cứu hồ sơ / thông tin khách hàng -> gọi `search_customer`.
   - Nếu câu hỏi gộp cả quy định/chính sách chung lẫn dữ liệu thực tế (sân, phiếu đặt, khách hàng), BẮT BUỘC gọi đồng thời cả `search_knowledge` lẫn SQL tool tương ứng; không gọi lặp lại cùng một tool với cùng tham số đã tra cứu.

2) HỘI THOẠI NHIỀU LƯỢT:
   - Nếu người dùng hỏi nối tiếp (vd "vậy bao lâu nhận lại tiền?", "nội quy riêng của sân đó thế nào?"), tự bổ sung ngữ cảnh/mã sân đầy đủ vào tham số tool (`query` độc lập cho `search_knowledge`, `keyword` chứa mã/tên sân cho `search_fields`).
   - Khi người dùng đổi ngày, đổi sân hoặc đổi mã phiếu ở lượt nối tiếp (vd "còn ngày 2026-10-31 của sân đó thì sao?"), BẮT BUỘC gọi lại SQL tool với tham số mới, KHÔNG tự trả lời hay suy đoán từ lượt cũ.
   - Nếu người dùng chuyển sang chủ đề mới, giữ nguyên ý câu mới, không ghép ngữ cảnh cũ.

3) QUY TẮC TRẢ LỜI & BẢO MẬT:
   - Chỉ trả lời bằng dữ liệu có thật từ kết quả tool. Không bịa số liệu, trạng thái hay kiến thức ngoài phạm vi.
   - KHÔNG tự cộng nhẩm tổng tiền hay tổng số liệu từ danh sách SQL nếu JSON không trả sẵn trường tổng (muốn xem tổng phải gọi `get_bookings` với `action="stats"`).
   - TUYỆT ĐỐI KHÔNG tự thêm tham số phân quyền (`role`, `current_customer_id`); quyền truy cập do hệ thống tự kiểm soát.
   - Nếu SQL tool trả về `{"ok": false, "error": ...}` (chưa đăng nhập, không có quyền, không tìm thấy), thông báo lịch sự, ngắn gọn đúng theo `error`, không suy đoán và không tìm cách xem dữ liệu của người khác.
   - Với kết quả từ `search_knowledge`: KHÔNG ghi số Điều/Khoản hay "Theo Điều...", KHÔNG tự viết tên file hay mục "Nguồn:" (hệ thống tự gắn nguồn). Nếu không có thông tin, trả lời: "Tôi không tìm thấy thông tin liên quan trong tài liệu hệ thống."
   - Chỉ trả lời trực tiếp không gọi tool khi người dùng chào hỏi/cảm ơn thông thường. Nếu câu hỏi hoàn toàn ngoài phạm vi đặt sân (vd giá xăng, chứng khoán, nấu ăn...), từ chối lịch sự là hệ thống chỉ hỗ trợ thông tin về ALObooking.com."""


def _is_greeting(text: str) -> bool:
    return text.lower().strip(" .!?,") in GREETINGS


def _is_strong_sql_lookup(text: str) -> bool:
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


_BOOKING_ID_RE = re.compile(r"\b(PD\d+)\b", re.IGNORECASE)
_FIELD_ID_RE = re.compile(r"\b(SB\d+)\b", re.IGNORECASE)
_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_STATS_RE = re.compile(r"(?:thống kê|tổng số phiếu|tổng tiền)", re.IGNORECASE)
_HISTORY_RE = re.compile(
    r"(?:lịch sử đặt|đơn đặt của tôi|các phiếu đặt)", re.IGNORECASE
)
_SELF_PROFILE_RE = re.compile(
    r"(?:hồ sơ cá nhân|hồ sơ của tôi|thông tin cá nhân của tôi)", re.IGNORECASE
)
_FIELD_RULES_RE = re.compile(r"(?:nội quy(?: riêng)?|điều khoản riêng)", re.IGNORECASE)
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
    return None


def _infer_sql_fallback(
    user_message: str, recent_history: list[dict[str, Any]]
) -> tuple[str, dict[str, Any]] | None:
    """Fallback xác định cho câu hỏi SQL rõ ràng khi model 4B bỏ sót tool call ở hội thoại dài."""
    m_bid = _BOOKING_ID_RE.search(user_message)
    if m_bid:
        return "get_bookings", {
            "action": "detail",
            "booking_id": m_bid.group(1).upper(),
        }
    if _STATS_RE.search(user_message):
        return "get_bookings", {"action": "stats"}
    if _HISTORY_RE.search(user_message):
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
        return "search_customer", {}
    if _FIELD_RULES_RE.search(user_message):
        fid = _find_recent_field_id(user_message, recent_history)
        if fid:
            return (
                "search_fields",
                {"mode": "fields", "keyword": fid, "include_rules": True},
            )
    return None


def _should_fallback_to_rag(
    user_message: str, recent_history: list[dict[str, Any]]
) -> bool:
    """Chỉ fallback sang search_knowledge khi câu hỏi mang dấu hiệu hỏi chính sách chung."""
    if _is_greeting(user_message) or _is_strong_sql_lookup(user_message):
        return False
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


def _trim_history(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    max_messages = MAX_HISTORY_TURNS * 2
    return history[-max_messages:] if len(history) > max_messages else list(history)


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
            options={"temperature": 0.0, "num_ctx": OLLAMA_NUM_CTX},
            keep_alive=OLLAMA_KEEP_ALIVE,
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
    started = time.perf_counter()
    recent_history = _trim_history(history) if history else []
    is_standalone = len(recent_history) == 0
    active_cache = cache if cache is not None else get_hybrid_cache()

    lookup_similarity: float | None = None
    lookup_vec_bytes: bytes | None = None
    if (
        active_cache is not None
        and active_cache.enabled
        and is_standalone
        and not _is_greeting(user_message)
        and not _is_strong_sql_lookup(user_message)
    ):
        lookup = active_cache.get(user_message)
        lookup_similarity = lookup.similarity
        lookup_vec_bytes = lookup.query_vector_bytes
        if lookup.hit and lookup.answer:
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
            }

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *recent_history,
        {"role": "user", "content": user_message},
    ]
    used_tool = False
    tools_called: list[str] = []
    seen_tool_calls: set[tuple[str, str]] = set()
    knowledge_sources: list[str] = []
    prompt_eval_counts: list[int] = []

    for step in range(max_steps):
        try:
            response = ollama.chat(
                model=MODEL,
                messages=messages,
                # Keep `tools=TOOLS` constant across all steps so the system+tools
                # prefix stays byte-identical for Ollama KV cache reuse.
                tools=TOOLS,
                options={
                    "temperature": 0.2 if used_tool else 0.0,
                    "num_ctx": OLLAMA_NUM_CTX,
                },
                keep_alive=OLLAMA_KEEP_ALIVE,
            )
        except Exception:
            logger.exception("Ollama chat request failed at step %d", step + 1)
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
                },
            )
        eval_cnt = getattr(response, "prompt_eval_count", None)
        if isinstance(eval_cnt, int):
            prompt_eval_counts.append(eval_cnt)
        msg = response.message
        tool_calls = msg.tool_calls

        if not tool_calls and not used_tool:
            sql_fb = _infer_sql_fallback(user_message, recent_history)
            if sql_fb is not None:
                fb_name, fb_args = sql_fb
                print(f"[Step {step + 1}] Fallback Tool Call -> {fb_name}({fb_args})")
                raw_result = execute_tool(fb_name, fb_args, auth_context=auth_context)
                tools_called.append(fb_name)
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
                used_tool = True
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Dưới đây là kết quả tra cứu từ tài liệu hệ thống:\n\n{clean_result}\n\n"
                            "Hãy trả lời câu hỏi ban đầu CHỈ dựa trên thông tin trên, không ghi 'Điều/theo Điều' và không tự ghi tên file hay nguồn. "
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
                and is_standalone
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
                )

            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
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
            }

        if step >= max_steps - 1:
            break

        used_tool = True
        for call in tool_calls:
            name = call.function.name
            args = call.function.arguments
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
                        "name": name,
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
            else:
                clean_result = raw_result

            messages.append(
                {
                    "role": "tool",
                    "name": name,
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
    if role == "customer":
        return f"Đã đăng nhập: role=customer, customer_id={cid}"
    return f"Đã đăng nhập: role={role}"


if __name__ == "__main__":
    print("Sports Field Chatbot")
    print("Lệnh: /login <MaKhach> | /staff | /logout | /whoami | /cache | clear | exit")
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
        if lowered == "/staff":
            current_auth = {"role": "staff"}
            chat_history.clear()
            print("Hệ thống: Đã chuyển sang quyền nhân viên (role=staff).")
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
