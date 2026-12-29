"""Anti-Context-Pollution 3-Layer Memory Engine for long continuous Web chat sessions.

Implements three complementary defenses against multi-turn context rot on small local LLMs:
1. **Topic-Shift Isolation:** Self-contained queries on a new venue/policy run with clean
   ``history=[]`` so unrelated prior turns cannot cause cross-task interference.
2. **Structured Working Memory:** Deterministic Python entity extraction (budget, queried
   venues with price/hours/phone/code) injected as a compact (~150-token) reference block
   for follow-up, comparison, and summary turns.
3. **E5 Relevant History Retrieval:** Uses the process-wide cached ONNX E5 embedder to keep
   the most recent turns plus the top-K semantically relevant older turns (preserving
   chronological order) when a session grows beyond ``recent_keep`` turns.
"""

from __future__ import annotations

import logging
import math
import re
from typing import Any

logger = logging.getLogger(__name__)

_HISTORY_DEPENDENT_RE = re.compile(
    r"(?:\btóm tắt\b|từ đầu|đã hỏi|lúc nãy|vừa hỏi|vừa rồi|ở trên|phía trên|"
    r"trong\s+\d+\s+sân|trong\s+danh\s+sách|hai sân|cả hai|2 sân|các sân đó|sân đó|sân này|sân kia|chỗ đó|quanh đó|"
    r"sân đầu tiên|sân cuối|sân\s+(?:thứ|số)\s*(?:\d+|nhất|một|hai|ba|tư|bốn|năm)|"
    r"\bsân\s+[1-5](?!\s*(?:người|lỗ|hố))\b|phiếu đó|phiếu này|"
    r"đủ tiền|vừa túi tiền|sân nào\s+(?:rẻ|đắt|gần|sớm|muộn|tốt|phù hợp)\s+hơn|"
    r"^(?:vậy|thế|còn|nhưng|nếu vậy|thế còn|so sánh giúp|chênh lệch|lọc giúp|à nhầm)\b|"
    r"ngân sách(?:\s+của\s+(?:mình|tôi|nhóm))?(?!\s*(?:tối đa|là|:)?\s*\d))",
    re.IGNORECASE,
)

_BUDGET_RE = re.compile(
    r"ngân sách[^\n.,?!]{0,30}?(\d[\d.,]*\s*(?:đồng/giờ|đ/giờ|vnđ/giờ|k/giờ|đồng|vnđ|đ|k))",
    re.IGNORECASE,
)

_VENUE_LINE_RE = re.compile(
    r"(?:^|\n|\s)(?:[-•*]|\d+[.)])\s*\*{0,2}"
    r"((?:Sân|Cung|CLB|Câu lạc bộ|MƯỜNG|Happyland|PEA|MÂY|Lemon|TM|789)[^\n:;(]{2,55}?)"
    r"\*{0,2}(?:\s*[:(—–-]|\n|$)",
    re.IGNORECASE,
)

_VENUE_INLINE_RE = re.compile(
    r"\b((?:Sân\s+(?:bóng đá|bóng rổ|bóng|cầu lông|tennis|pickleball|golf|Đại học|Thủy Lợi|Văn Phú|Bách Khoa|Mỹ Đình|Triều Khúc)[^\n,.;:?!()]{0,40})|"
    r"(?:Cung Thể thao[^\n,.;:?!()]{0,35}))",
    re.IGNORECASE,
)

_PRICE_RE = re.compile(r"(\d{2,3}(?:[.,]\d{3})+\s*(?:đồng/giờ|vnđ/giờ|đ/giờ|đồng|vnđ|đ))", re.IGNORECASE)
_HOURS_RE = re.compile(r"(\d{1,2}:\d{2}\s*(?:[-–—]|đến)\s*\d{1,2}:\d{2})", re.IGNORECASE)
_PHONE_RE = re.compile(r"\b(0\d{8,10})\b")
_CODE_RE = re.compile(r"\b(SB\d+|PD\d+|KH\d+|MCS\d+)\b", re.IGNORECASE)


def should_isolate_topic(user_message: str, *, is_self_contained: bool) -> bool:
    """Layer #1: Return True when a standalone new-topic query should run with clean history."""
    if not is_self_contained:
        return False
    text = (user_message or "").strip()
    if not text:
        return False
    if _HISTORY_DEPENDENT_RE.search(text):
        return False
    return True


def _pair_turns(messages: list[dict[str, Any]]) -> list[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Group raw flat chat messages into (user_msg, assistant_msg) turn pairs."""
    turns: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        role = str(msg.get("role") or "").strip().lower()
        if role == "user":
            nxt = messages[i + 1] if i + 1 < n and str(messages[i + 1].get("role") or "").lower() == "assistant" else None
            turns.append((msg, nxt))
            i += 2 if nxt is not None else 1
        else:
            i += 1
    return turns


def extract_working_memory(full_history: list[dict[str, Any]]) -> dict[str, Any]:
    """Layer #2: Deterministically extract structured facts (budget, venues) from session history."""
    if not full_history:
        return {}

    budget: str | None = None
    venues: dict[str, dict[str, str]] = {}
    venue_order: list[str] = []

    for user_msg, asst_msg in _pair_turns(full_history):
        u_text = str(user_msg.get("content") or "")
        a_text = str(asst_msg.get("content") or "") if asst_msg else ""

        m_budget = _BUDGET_RE.search(u_text)
        if m_budget:
            budget = m_budget.group(1).strip()

        # Extract venue names mentioned in user or assistant turn
        found_names: list[str] = []
        for pat in (_VENUE_INLINE_RE, _VENUE_LINE_RE):
            for m in pat.finditer(a_text):
                name = m.group(1).strip(" .,:;-*")
                if 4 <= len(name) <= 60 and not re.search(
                    r"^(?:sân nào|sân đó|sân này|sân thể thao|sân bóng đá$|sân cầu lông$|sân tennis$|sân pickleball$)",
                    name,
                    re.IGNORECASE,
                ):
                    found_names.append(name)

        # Deduplicate preserving order
        seen_turn: set[str] = set()
        unique_turn_names: list[str] = []
        for nm in found_names:
            k = nm.casefold()
            if k not in seen_turn:
                seen_turn.add(k)
                unique_turn_names.append(nm)

        # Only attach single-turn attributes (price/hours/phone) cleanly when 1 venue dominates the reply
        single_price = _PRICE_RE.search(a_text)
        single_hours = _HOURS_RE.search(a_text)
        single_phone = _PHONE_RE.search(a_text)
        single_code = _CODE_RE.search(a_text)

        for nm in unique_turn_names[:6]:
            key = nm.casefold()
            if key not in venues:
                venues[key] = {"ten": nm}
                venue_order.append(key)
            entry = venues[key]
            if len(unique_turn_names) == 1:
                if single_code and single_code.group(1).upper().startswith("SB"):
                    entry["ma"] = single_code.group(1).upper()
                if single_price:
                    entry["gia"] = single_price.group(1).strip()
                if single_hours:
                    entry["gio"] = single_hours.group(1).strip()
                if single_phone:
                    entry["sdt"] = single_phone.group(1).strip()

    # Keep last 8 venues to bound prompt size tightly
    recent_keys = venue_order[-8:]
    venue_list = [
        {"stt": idx + 1, **venues[k]} for idx, k in enumerate(recent_keys)
    ]

    state: dict[str, Any] = {}
    if budget:
        state["ngan_sach"] = budget
    if venue_list:
        state["san_da_hoi"] = venue_list
    return state


def format_working_memory_prompt(memory: dict[str, Any]) -> str:
    """Format compact Structured Working Memory block for the system prompt."""
    if not memory:
        return ""
    lines = ["Bộ nhớ trạng thái phiên hiện tại (dữ kiện đã xác thực từ các lượt trước):"]
    if memory.get("ngan_sach"):
        lines.append(f"- Ngân sách khách đã nêu: {memory['ngan_sach']}")
    venues = memory.get("san_da_hoi") or []
    if venues:
        lines.append("- Các sân đã trao đổi theo thứ tự:")
        for v in venues:
            parts = [f"{v['stt']}. {v['ten']}"]
            if v.get("ma"):
                parts.append(f"({v['ma']})")
            meta_bits = []
            if v.get("gia"):
                meta_bits.append(f"giá {v['gia']}")
            if v.get("gio"):
                meta_bits.append(f"giờ {v['gio']}")
            if v.get("sdt"):
                meta_bits.append(f"SĐT {v['sdt']}")
            if meta_bits:
                parts.append("— " + ", ".join(meta_bits))
            lines.append("  " + " ".join(parts))
    return "\n".join(lines)


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def select_relevant_history(
    user_message: str,
    full_history: list[dict[str, Any]],
    fallback_recent: list[dict[str, Any]],
    *,
    recent_keep: int = 2,
    top_k_older: int = 2,
    min_sim: float = 0.72,
    embed_fn: Any | None = None,
) -> list[dict[str, Any]]:
    """Layer #3: Keep the latest ``recent_keep`` turns + top-K E5-relevant older turns."""
    turns = _pair_turns(full_history)
    if len(turns) <= recent_keep + 1:
        return list(fallback_recent)

    older_turns = turns[:-recent_keep]
    latest_turns = turns[-recent_keep:]

    if embed_fn is None:
        try:
            from functions.knowledge.models.embedding import get_embedder

            embed_fn = get_embedder().embed_query
        except Exception as exc:
            logger.debug("E5 history retrieval skipped (embedder unavailable): %s", exc)
            return list(fallback_recent)

    try:
        q_vec = embed_fn(user_message)
        scored: list[tuple[int, float]] = []
        for idx, (u_msg, a_msg) in enumerate(older_turns):
            u_text = str(u_msg.get("content") or "")[:240]
            a_text = str(a_msg.get("content") or "")[:240] if a_msg else ""
            turn_text = f"{u_text} | {a_text}".strip(" |")
            if not turn_text:
                continue
            t_vec = embed_fn(turn_text)
            sim = _cosine_sim(q_vec, t_vec)
            if sim >= min_sim:
                scored.append((idx, sim))
    except Exception as exc:
        logger.debug("E5 history retrieval failed; falling back to recent history: %s", exc)
        return list(fallback_recent)

    # Pick top-K relevant older turns and restore chronological order
    scored.sort(key=lambda pair: pair[1], reverse=True)
    chosen_indices = sorted(idx for idx, _ in scored[:top_k_older])

    selected_msgs: list[dict[str, Any]] = []
    for idx in chosen_indices:
        u_msg, a_msg = older_turns[idx]
        selected_msgs.append(u_msg)
        if a_msg is not None:
            selected_msgs.append(a_msg)
    for u_msg, a_msg in latest_turns:
        selected_msgs.append(u_msg)
        if a_msg is not None:
            selected_msgs.append(a_msg)
    return selected_msgs
