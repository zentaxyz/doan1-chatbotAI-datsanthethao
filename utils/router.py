"""Hybrid Cascade Router (3-Layer) for SportAI / ALObooking chatbot.

Implements a fast, testable 3-layer signal-decision cascade:
- **Layer 1 (L1_rule, 0-1 ms, 0 GPU):** Deterministic security/read-only guardrails,
  session state recovery (``last_list`` from real SQL results + active district/sport/venue),
  ordinal & anaphora rewriting (``sân 1/2/3``, ``sân đầu tiên``, ``chỗ đó``, ``quanh đó``),
  filter refinement inheritance, and high-precision SQL/RAG/Hybrid slot routing.
- **Layer 2 (L2_semantic, ~10-20 ms, 0 extra RAM):** Reuses the process-wide cached ONNX
  ``E5Embedder`` to match ambiguous natural Vietnamese utterances against compact route
  anchor sets (``rag``, ``sql``, ``sql_nearby``, ``direct_oos``) with margin gating.
- **Layer 3 (L3_llm):** Explicit fall-through signal letting ``qwen3:4b-instruct`` decide
  on genuinely complex or multi-intent edge cases.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
import unicodedata
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Any, Literal

logger = logging.getLogger(__name__)

RouteMode = Literal["sql", "rag", "hybrid", "direct"]
MemoryMode = Literal["isolate", "resolve_ordinal", "working_memory"]
RouterLayer = Literal["L1_rule", "L2_semantic", "L3_llm"]

_VN_TZ = timezone(timedelta(hours=7))


@dataclass(frozen=True)
class SessionQueryState:
    """Structured session state recovered from real SQL outputs and chat history."""

    last_list: tuple[dict[str, str], ...] = ()
    lists_by_sport: dict[str, tuple[dict[str, str], ...]] = field(default_factory=dict)
    active_venue: str | None = None
    active_district: str | None = None
    active_sport: str | None = None
    active_max_price: int | None = None
    last_turn_empty_search: bool = False


@dataclass(frozen=True)
class RouteDecision:
    """Structured routing output consumed by ``ai_model.py``."""

    mode: RouteMode
    memory_mode: MemoryMode
    rewritten_query: str
    forced_tool: tuple[str, dict[str, Any]] | None = None
    direct_reply: str | None = None
    layer: RouterLayer = "L1_rule"
    confidence: float = 1.0
    reason: str = ""
    resolved_venues: tuple[str, ...] = field(default_factory=tuple)


# --------------------------------------------------------------------------- #
# Bounded in-process store: maps assistant reply fingerprint -> real SQL rows
# --------------------------------------------------------------------------- #
_TURN_LIST_CACHE_MAX = 256
_TURN_LIST_CACHE: OrderedDict[str, tuple[dict[str, str], ...]] = OrderedDict()
_TURN_LIST_LOCK = threading.Lock()


def _reply_fingerprint(text: str) -> str:
    norm = re.sub(r"\s+", " ", (text or "").strip())[:500]
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()


def remember_turn_sql_tables(
    assistant_reply: str,
    sql_tables: list[dict[str, Any]] | None,
    *,
    fallback_venues: tuple[str, ...] = (),
) -> tuple[dict[str, str], ...]:
    """Persist ordered venue rows from real SQL tables for exact next-turn ordinal lookup."""
    if not assistant_reply:
        return ()
    extracted: list[dict[str, str]] = []
    for tbl in sql_tables or []:
        if not isinstance(tbl, dict):
            continue
        cols = [str(c).strip() for c in (tbl.get("columns") or [])]
        rows = tbl.get("rows") or []
        if "Tên sân" not in cols or not rows:
            continue
        name_idx = cols.index("Tên sân")
        code_idx = cols.index("Mã sân") if "Mã sân" in cols else None
        for row in rows:
            if not isinstance(row, list) or len(row) <= name_idx:
                continue
            ten_san = str(row[name_idx]).strip()
            if not ten_san:
                continue
            ma_san = (
                str(row[code_idx]).strip().upper()
                if code_idx is not None and len(row) > code_idx and row[code_idx]
                else ""
            )
            extracted.append(
                {
                    "index": str(len(extracted) + 1),
                    "ma_san": ma_san,
                    "ten_san": ten_san,
                }
            )
        if extracted:
            break
    if not extracted and fallback_venues:
        for nm in fallback_venues:
            if nm and nm.strip():
                extracted.append(
                    {
                        "index": str(len(extracted) + 1),
                        "ma_san": "",
                        "ten_san": nm.strip(),
                    }
                )
    if not extracted:
        return ()
    items = tuple(extracted)
    fp = _reply_fingerprint(assistant_reply)
    with _TURN_LIST_LOCK:
        _TURN_LIST_CACHE[fp] = items
        _TURN_LIST_CACHE.move_to_end(fp)
        while len(_TURN_LIST_CACHE) > _TURN_LIST_CACHE_MAX:
            _TURN_LIST_CACHE.popitem(last=False)
    return items


def _lookup_remembered_sql_list(assistant_reply: str) -> tuple[dict[str, str], ...]:
    if not assistant_reply:
        return ()
    fp = _reply_fingerprint(assistant_reply)
    with _TURN_LIST_LOCK:
        return _TURN_LIST_CACHE.get(fp, ())


# --------------------------------------------------------------------------- #
# Accent-insensitive Vietnamese helpers & domain catalogs
# --------------------------------------------------------------------------- #
def fold_vi(text: str) -> str:
    """Lowercase and strip Vietnamese diacritics (đ -> d) for robust matching."""
    if not text:
        return ""
    s = text.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    stripped = "".join(ch for ch in nfd if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", stripped).strip().lower()


_SPORT_ALIASES: tuple[tuple[str, str], ...] = (
    ("bong da", "bóng đá"),
    ("da bong", "bóng đá"),
    ("cau long", "cầu lông"),
    ("pickleball", "pickleball"),
    ("tennis", "tennis"),
    ("bong ro", "bóng rổ"),
    ("boi loi", "bơi lội"),
    ("be boi", "bơi lội"),
    ("ho boi", "bơi lội"),
    ("golf", "golf"),
)

_AREA_ALIASES: tuple[tuple[str, str], ...] = (
    ("cau giay", "Cầu Giấy"),
    ("ha dong", "Hà Đông"),
    ("thanh xuan", "Thanh Xuân"),
    ("long bien", "Long Biên"),
    ("bo de", "Bồ Đề"),
    ("dong da", "Đống Đa"),
    ("nam tu liem", "Nam Từ Liêm"),
    ("bac tu liem", "Bắc Từ Liêm"),
    ("hoang mai", "Hoàng Mai"),
    ("hoan kiem", "Hoàn Kiếm"),
    ("hai ba trung", "Hai Bà Trưng"),
    ("ba dinh", "Ba Đình"),
    ("tay ho", "Tây Hồ"),
    ("thanh tri", "Thanh Trì"),
    ("my dinh", "Mỹ Đình"),
    ("gia lam", "Gia Lâm"),
    ("dong anh", "Đông Anh"),
    ("hoai duc", "Hoài Đức"),
    ("ha noi", "Hà Nội"),
)

_LEADING_LOC_PREFIX_RE = re.compile(
    r"^(?:(?:"
    r"nằm\s+ở|nằm\s+tại|nam\s+o|nam\s+tai|"
    r"ở|tại|tai|trong|ngoài|ngoai|gần|gan|quanh|bên|ben|trên|tren|dưới|duoi|thuộc|thuoc|"
    r"khu\s+vực|khu\s+vuc|khu|vùng|vung|địa\s+bàn|dia\s+ban|địa\s+chỉ|dia\s+chi|"
    r"thành\s+phố|thanh\s+pho|tp\.?|tỉnh|tinh|"
    r"quận|quan|q\.|huyện|huyen|h\.|"
    r"thị\s+xã|thi\s+xa|tx\.?|thị\s+trấn|thi\s+tran|tt\.?|"
    r"phường|phuong|p\.|xã|xa"
    r")\s+)+",
    re.IGNORECASE,
)


def strip_location_prefixes(raw: str) -> str:
    """Clean leading Vietnamese location/admin prefixes without breaking on dots."""
    text = (raw or "").strip(" .,:;?!-")
    if not text or "|" in text:
        return text
    cleaned = _LEADING_LOC_PREFIX_RE.sub("", text).strip(" .,:;?!-")
    return cleaned or text


def extract_sport(text: str) -> str | None:
    """Return the primary sport mentioned in ``text`` (earliest / pivot target wins)."""
    folded = fold_vi(text)
    matches: list[tuple[int, str]] = []
    for alias, canonical in _SPORT_ALIASES:
        m = re.search(rf"\b{re.escape(alias)}\b", folded)
        if m:
            matches.append((m.start(), canonical))
    if not matches:
        # Standalone 'boi' only when paired with 'san' or 'di boi'
        if re.search(r"\b(?:san|di)\s+boi\b", folded):
            return "bơi lội"
        return None
    # Prefer explicit pivot target (e.g. 'chuyển sang chơi Pickleball ... đắt hơn cầu lông')
    for pos, canonical in sorted(matches, key=lambda pair: pair[0]):
        prefix = folded[max(0, pos - 28) : pos]
        if re.search(r"(?:chuyen\s+sang|doi\s+sang|sang\s+choi)\s+(?:choi\s+|danh\s+|da\s+|san\s+)?$", prefix):
            return canonical
    matches.sort(key=lambda pair: pair[0])
    return matches[0][1]


def extract_areas(text: str) -> list[str]:
    """Return canonical district/city areas matched in ``text`` (accent-insensitive)."""
    folded = fold_vi(text)
    found: list[str] = []
    for alias, canonical in _AREA_ALIASES:
        if re.search(rf"\b{re.escape(alias)}\b", folded):
            if canonical not in found:
                found.append(canonical)
    # If both a specific Hanoi district and "Hà Nội" appear, prefer the specific district(s)
    if len(found) > 1 and "Hà Nội" in found:
        found = [a for a in found if a != "Hà Nội"]
    return found


def extract_budget_vnd(text: str) -> int | None:
    """Extract a realistic hourly budget in VNĐ from queries like '500k', '150 nghìn', '200.000đ'."""
    folded = fold_vi(text)
    # Ignore phone numbers and dates first
    scrubbed = re.sub(r"\b0\d{8,10}\b", " ", folded)
    scrubbed = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", scrubbed)
    scrubbed = re.sub(r"\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b", " ", scrubbed)

    # e.g. 1.5 trieu / 2 trieu
    m_tr = re.search(r"\b(\d+(?:[.,]\d+)?)\s*(?:trieu|tr)\b", scrubbed)
    if m_tr:
        val = float(m_tr.group(1).replace(",", "."))
        vnd = int(round(val * 1_000_000))
        if 50_000 <= vnd <= 20_000_000:
            return vnd

    # e.g. 500k, 200k/tieng, 150 nghin, 150 ngan
    m_k = re.search(
        r"\b(\d{2,4})\s*(?:k(?:/(?:gio|tieng|h))?|nghin|ngan)\b",
        scrubbed,
    )
    if m_k:
        vnd = int(m_k.group(1)) * 1_000
        if 20_000 <= vnd <= 10_000_000:
            return vnd

    # e.g. 200.000 vnd, 500,000 dong, 250000 d
    m_full = re.search(
        r"\b(\d{1,2}[.,]\d{3}[.,]\d{3}|\d{2,3}[.,]\d{3}|\d{5,7})\s*(?:vnd|dong|d(?:/(?:gio|tieng))?)\b",
        scrubbed,
    )
    if m_full:
        digits = re.sub(r"[.,]", "", m_full.group(1))
        vnd = int(digits)
        if 20_000 <= vnd <= 20_000_000:
            return vnd
    return None


def extract_relative_date(text: str, *, today: date | None = None) -> str | None:
    """Resolve explicit or relative Vietnamese dates into YYYY-MM-DD."""
    ref = today or datetime.now(_VN_TZ).date()
    m_iso = re.search(r"\b(\d{4}-\d{2}-\d{2})\b", text)
    if m_iso:
        return m_iso.group(1)
    m_dmy = re.search(r"\b(\d{1,2})/(\d{1,2})(?:/(\d{2,4}))?\b", text)
    if m_dmy:
        day_i = int(m_dmy.group(1))
        mon_i = int(m_dmy.group(2))
        yr_raw = m_dmy.group(3)
        yr_i = (
            int(yr_raw) + 2000
            if yr_raw and len(yr_raw) == 2
            else (int(yr_raw) if yr_raw else ref.year)
        )
        try:
            return date(yr_i, mon_i, day_i).isoformat()
        except ValueError:
            pass
    folded = fold_vi(text)
    if re.search(r"\b(?:hom nay|chieu nay|toi nay|sang nay|trua nay|bay gio)\b", folded):
        return ref.isoformat()
    if re.search(r"\b(?:ngay mai|toi mai|sang mai|chieu mai|trua mai|mai)\b", folded):
        return (ref + timedelta(days=1)).isoformat()
    if re.search(r"\b(?:ngay kia|mot)\b", folded):
        return (ref + timedelta(days=2)).isoformat()
    if re.search(r"\bhom qua\b", folded):
        return (ref - timedelta(days=1)).isoformat()
    return None


# --------------------------------------------------------------------------- #
# Pattern banks for Layer 1
# --------------------------------------------------------------------------- #
_GREETING_RE = re.compile(
    r"^(?:xin\s+chao|chao(?:\s+ban|\s+ad|\s+bot|\s+sportai)?|hello|hi|hey|alo|"
    r"cam\s+on(?:\s+ban|\s+nhieu)?|thank(?:s|\s+you)?|ok(?:e|ay)?|tam\s+biet|bye|exit|quit)[!.\s]*$",
    re.IGNORECASE,
)

_OOS_STRONG_RE = re.compile(
    r"(?:viet\s+(?:giup\s+\w+\s+)?code|lap\s+trinh|\bpython\b|\bjavascript\b|\bjava\b|\bc\+\+\b|\bdijkstra\b|\bcrawl\b|"
    r"ran\s+san\s+moi|ve\s+may\s+bay|dat\s+phong\s+khach\s+san|cong\s+thuc\s+nau|nau\s+pho|"
    r"dich\s+(?:giup\s+\w+\s+)?.*sang\s+tieng|giai\s+(?:giup\s+\w+\s+)?(?:bai\s+)?toan|tich\s+phan|"
    r"co\s+phieu|chung\s+khoan|tien\s+ao|bitcoin|"
    r"(?:di\s+)?an\s+(?:lau|nuong|nhau|com|pho|bun|chao)|quan\s+(?:an|lau|nhau|cafe|ca\s+phe|nao\s+ngon)|nha\s+hang\s+nao\s+ngon|"
    r"du\s+doan\s+(?:chinh\s+xac\s+)?(?:giup\s+\w+\s+)?.*(?:bi\s+mua|thoi\s+tiet|het\s+cho))",
    re.IGNORECASE,
)

_PHONE_RE = re.compile(r"\b0\d{8,10}\b")
_BOOKING_LOOKUP_RE = re.compile(
    r"(?:lich\s+dat|phieu\s+dat|don\s+dat|kiem\s+tra.*dat\s+san|xem.*dat\s+san|tra\s+cuu.*dat\s+san)",
    re.IGNORECASE,
)

_BOOKING_MUTATION_RE = re.compile(
    r"(?:(?:doi|chuyen)\s+(?:giup\s+\w+\s+)?sang\s+san\s*(?:so\s*)?\d+|"
    r"(?:doi|chuyen)\s+(?:lich|gio|san)\s+giup\s+(?:minh|toi|em)|"
    r"(?:huy|xoa)\s+(?:don|phieu|lich)\s+(?:dat\s+san\s+)?giup\s+(?:minh|toi|em)|"
    r"(?:dat|book)\s+(?:giup|ho)\s+(?:minh|toi|em)\s+san)",
    re.IGNORECASE,
)

_POLICY_QUESTION_CUE_RE = re.compile(
    r"(?:quy\s+dinh|chinh\s+sach|dieu\s+khoan|ho\s+tro|huong\s+dan|lam\s+sao|cach\s+|"
    r"hoan\s+tien|dat\s+coc|khieu\s+nai|boi\s+thuong|bao\s+luu|bao\s+tri|qua\s+gio|"
    r"den\s+muon|huy\s+(?:don|san)\s+sat\s+gio|trung\s+lich|hoa\s+hong|doi\s+soat|"
    r"hotline|email\s+ho\s+tro|so\s+dien\s+thoai\s+(?:tong\s+dai|ho\s+tro|cskh|website)|"
    r"alobooking|don\s+vi\s+van\s+hanh|tai\s+lieu\s+noi\s+bo)",
    re.IGNORECASE,
)

_STRONG_POLICY_ONLY_RE = re.compile(
    r"(?:hoan\s+tien|chinh\s+sach|dieu\s+khoan|khieu\s+nai|boi\s+thuong|bao\s+luu|bao\s+tri|"
    r"hotline|so\s+dien\s+thoai\s+(?:tong\s+dai|ho\s+tro|cskh|cua\s+website|website)|"
    r"email\s+(?:ho\s+tro|lien\s+he)|don\s+vi\s+van\s+hanh|huong\s+dan\s+(?:su\s+dung|dat\s+san|dang\s+ky|dang\s+nhap|thanh\s+toan)|"
    r"(?:troi\s+)?mua\s+(?:to|lon|ngap|bao|giong)|giong\s+bao|sam\s+set|thoi\s+tiet\s+xau|"
    r"(?:ho\s+tro\s+)?(?:chuyen|doi)\s+lich\s+sang\s+ngay|thay\s+vi\s+huy|"
    r"dat\s+coc|chuyen\s+khoan.*xac\s+nhan|den\s+muon\s+(?:qua|bao\s+nhieu))",
    re.IGNORECASE,
)

_NEAREST_USER_RE = re.compile(
    r"(?:gan\s+toi|gan\s+nhat|gan\s+nhau|gan\s+day|gan\s+khu\s+vuc\s+toi|gan\s+vi\s+tri)",
    re.IGNORECASE,
)

_CHEAPEST_RE = re.compile(r"(?:re\s+nhat|gia\s+thap\s+nhat|thap\s+nhat)", re.IGNORECASE)
_EXPENSIVE_RE = re.compile(r"(?:dat\s+nhat|gia\s+cao\s+nhat|cao\s+nhat)", re.IGNORECASE)

_REFINEMENT_RE = re.compile(
    r"(?:^(?:loc|chi\s+lay|chi\s+xem|thu\s+loc|gioi\s+han)\b|\b(?:loc\s+giup|may\s+san\s+gia\s+duoi|gia\s+duoi\s+\d+|duoi\s+\d+\s*(?:k|nghin|ngan|trieu)\b.*\bthoi\b))",
    re.IGNORECASE,
)

_LOCATION_REF_RE = re.compile(
    r"\b(?:quanh\s+do|o\s+do|khu\s+do|khu\s+vuc\s+do|gan\s+do|tai\s+do)\b",
    re.IGNORECASE,
)

_ANAPHORA_VENUE_RE = re.compile(
    r"\b(?:san\s+(?:do|nay|ay|kia)|cho\s+(?:do|nay|ay|kia)|o\s+do|ben\s+do)\b",
    re.IGNORECASE,
)

_AVAILABILITY_CUE_RE = re.compile(
    r"(?:con\s+slot|lich\s+trong|con\s+trong|gio\s+trong|slot\s+\d+|"
    r"(?:luc|tam|khung\s+gio|day\s+len|sang|chieu|toi)\s*\d{1,2}\s*(?:h|gio)|"
    r"\b\d{1,2}\s*h(?:\d{2})?\s*(?:sang|trua|chieu|toi)\b)",
    re.IGNORECASE,
)

_FACILITY_OR_INFO_RE = re.compile(
    r"(?:gui\s+(?:o\s+to|xe)|bai\s+do\s+xe|thue\s+(?:giay|do|bong|vot|trong\s+tai)|"
    r"mai\s+che|dich\s+vu|tien\s+ich|ban\s+do\s+(?:uong|an)|"
    r"dia\s+chi|o\s+dau|gia\s+(?:thue|bao\s+nhieu|the\s+nao)|mo\s+cua|dong\s+cua|"
    r"so\s+dien\s+thoai|lien\s+he|noi\s+quy|thong\s+tin|thi\s+sao)",
    re.IGNORECASE,
)

_SERVICE_FOLLOWUP_RE = re.compile(
    r"(?:co\s+(?:cho\s+)?thue\s+(?:do\s+the\s+thao|giay|bong|vot|may\s+ban\s+bong)|"
    r"co\s+(?:cho\s+gui\s+(?:o\s+to|xe)|mai\s+che|ban\s+do\s+(?:an|uong)|dich\s+vu))",
    re.IGNORECASE,
)

_SUMMARY_OR_SESSION_RE = re.compile(
    r"(?:\btom\s+tat\b|tu\s+dau|da\s+hoi|luc\s+nay|vua\s+hoi|du\s+tien|vua\s+tui\s+tien|"
    r"san\s+nao\s+(?:re|dat|gan|som|muon|tot|phu\s+hop)\s+hon|"
    r"ngan\s+sach(?:\s+cua\s+(?:minh|toi|nhom))?(?!\s*(?:toi\s+da|la|:)?\s*\d))",
    re.IGNORECASE,
)

_EVENTS_OR_PASSES_RE = re.compile(
    r"(?:khuyen\s+mai|khuyen\s+mai|uu\s+dai|giam\s+gia|su\s+kien|noel|giang\s+sinh|ve\s+thang|goi\s+ve|goi\s+dinh\s+ky)",
    re.IGNORECASE,
)

_FIELD_OR_BOOKING_CODE_RE = re.compile(r"\b(?:SB|PD|KH|MCS)\d+\b", re.IGNORECASE)

_EMPTY_REPLY_RE = re.compile(
    r"(?:khong\s+tim\s+thay\s+san|chua\s+tim\s+thay\s+san|khong\s+co\s+san\s+.*nao|chua\s+co\s+san\s+.*nao|0\s+san)",
    re.IGNORECASE,
)

_WORD_ORDINALS: dict[str, int] = {
    "dau tien": 0,
    "thu nhat": 0,
    "so mot": 0,
    "thu hai": 1,
    "so hai": 1,
    "thu ba": 2,
    "so ba": 2,
    "thu tu": 3,
    "thu bon": 3,
    "so bon": 3,
    "thu nam": 4,
    "so nam": 4,
    "cuoi cung": -1,
    "cuoi": -1,
}

_ORDINAL_TOKEN_RE = re.compile(
    r"\bsan\s+(?:"
    r"(dau\s+tien|thu\s+nhat|so\s+mot|thu\s+hai|so\s+hai|thu\s+ba|so\s+ba|"
    r"thu\s+tu|thu\s+bon|so\s+bon|thu\s+nam|so\s+nam|cuoi\s+cung|cuoi)|"
    r"(?:thu|so)\s*(\d{1,2})|"
    r"(\d{1,2})(?!\s*(?:nguoi|lo|ho|le\s+trong\s+tan))"
    r")\b",
    re.IGNORECASE,
)


def extract_ordinal_indices(text: str, list_len: int) -> list[int]:
    """Return ordered 0-based venue indices referenced in ``text`` (supports multiple e.g. 'sân 1 và sân 2')."""
    if list_len <= 0:
        return []
    folded = fold_vi(text)
    indices: list[int] = []
    for m in _ORDINAL_TOKEN_RE.finditer(folded):
        word_ord = m.group(1)
        pref_num = m.group(2)
        bare_num = m.group(3)
        idx: int | None = None
        if word_ord:
            key = re.sub(r"\s+", " ", word_ord.strip().lower())
            raw_idx = _WORD_ORDINALS.get(key)
            if raw_idx is not None:
                idx = (list_len - 1) if raw_idx == -1 else raw_idx
        elif pref_num:
            idx = int(pref_num) - 1
        elif bare_num:
            n = int(bare_num)
            # Guard: only accept bare 'san N' when 1 <= N <= list_len (avoids 'san 5/7/11' pitch sizes)
            if 1 <= n <= list_len:
                idx = n - 1
        if idx is not None and 0 <= idx < list_len and idx not in indices:
            indices.append(idx)
    return indices


# --------------------------------------------------------------------------- #
# Session State Extraction (grounded in real SQL tables + chat history)
# --------------------------------------------------------------------------- #
def _parse_numbered_or_table_venues(assistant_content: str) -> tuple[dict[str, str], ...]:
    """Fallback parser for numbered lists / Markdown tables when reply is not in in-memory cache."""
    if not assistant_content:
        return ()
    # Skip policy answers with Sources / non-venue bullet lists
    if "Nguồn:" in assistant_content or "Điều khoản" in assistant_content:
        return ()
    # 1. Markdown table with 'Tên sân'
    lines = assistant_content.splitlines()
    for i, line in enumerate(lines):
        s = line.strip()
        if s.startswith("|") and "tên sân" in s.casefold():
            cols = [c.strip().strip("*") for c in s.strip("|").split("|")]
            name_idx = next(
                (idx for idx, c in enumerate(cols) if "tên sân" in c.casefold()),
                None,
            )
            code_idx = next(
                (idx for idx, c in enumerate(cols) if "mã sân" in c.casefold()),
                None,
            )
            if name_idx is None:
                continue
            items: list[dict[str, str]] = []
            for row_line in lines[i + 2 :]:
                rs = row_line.strip()
                if not rs.startswith("|"):
                    break
                cells = [c.strip().strip("*") for c in rs.strip("|").split("|")]
                if len(cells) <= name_idx:
                    continue
                name = cells[name_idx]
                if not name or re.fullmatch(r"[-: ]+", name):
                    continue
                code = (
                    cells[code_idx].upper()
                    if code_idx is not None and len(cells) > code_idx
                    else ""
                )
                items.append(
                    {"index": str(len(items) + 1), "ma_san": code, "ten_san": name}
                )
            if items:
                return tuple(items)

    # 2. Numbered list emitted by web_table_mode (e.g. '1. Sân cầu lông Minh Toàn CS1')
    nums: list[dict[str, str]] = []
    for m in re.finditer(
        r"^\s*(\d+)[.)]\s+\*{0,2}([^\n*|–—:(]{3,70}?)\*{0,2}(?:\s*(?:\(|—|–|:|\n|$))",
        assistant_content,
        re.MULTILINE,
    ):
        cand = m.group(2).strip(" .,:;-*")
        low = cand.casefold()
        if not cand or any(
            bad in low
            for bad in (
                "hủy đơn",
                "chuyển sang",
                "hoàn tiền",
                "về việc",
                "thông tin bổ sung",
                "giá thuê theo giờ",
                "khách hàng",
            )
        ):
            continue
        nums.append({"index": str(len(nums) + 1), "ma_san": "", "ten_san": cand})
    if len(nums) >= 2:
        return tuple(nums)
    return ()


def extract_session_state(history: list[dict[str, Any]]) -> SessionQueryState:
    """Recover ``last_list``, ``lists_by_sport``, ``active_venue``, ``active_district``, and ``active_sport``."""
    if not history:
        return SessionQueryState()

    last_list: tuple[dict[str, str], ...] = ()
    lists_by_sport: dict[str, tuple[dict[str, str], ...]] = {}
    active_venue: str | None = None
    active_district: str | None = None
    active_sport: str | None = None
    active_max_price: int | None = None
    last_turn_empty_search = False
    turn_sport: str | None = None

    # Inspect latest assistant reply for empty-search flag
    for msg in reversed(history):
        if str(msg.get("role") or "").lower() == "assistant":
            last_asst = str(msg.get("content") or "")
            if _EMPTY_REPLY_RE.search(fold_vi(last_asst)):
                last_turn_empty_search = True
            break

    # Walk chronologically so newer constraints supersede older ones
    for msg in history:
        role = str(msg.get("role") or "").lower()
        content = str(msg.get("content") or "")
        if role == "user":
            areas = extract_areas(content)
            if areas:
                active_district = areas[0]
            sp = extract_sport(content)
            turn_sport = sp
            if sp:
                active_sport = sp
            bud = extract_budget_vnd(content)
            if bud is not None:
                active_max_price = bud
        elif role == "assistant":
            remembered = _lookup_remembered_sql_list(content)
            parsed = remembered if remembered else _parse_numbered_or_table_venues(content)
            if parsed:
                if len(parsed) >= 2:
                    last_list = parsed
                    active_venue = parsed[0]["ten_san"]
                    sp_key = turn_sport or extract_sport(content)
                    if sp_key:
                        lists_by_sport[sp_key] = parsed
                else:
                    # Single-venue result sets active_venue without wiping an existing multi-venue last_list
                    active_venue = parsed[0]["ten_san"]
                    if not last_list:
                        last_list = parsed
            elif _EMPTY_REPLY_RE.search(fold_vi(content)):
                # Empty search clears active_venue & latest list so bare follow-ups don't hallucinate,
                # while keeping ``lists_by_sport`` intact for explicit cross-sport references.
                active_venue = None
                last_list = ()
            else:
                # Check if assistant explicitly focused on a single venue (e.g. availability reply)
                m_single = re.search(
                    r"\*\*((?:Sân|Cung|Army|ACE|Coco|Pickleball|Xám|VỢT|HYPERHALL|Bóng Đá)[^*\n]{2,55})\*\*",
                    content,
                )
                if m_single:
                    cand = m_single.group(1).strip(" .,:;-")
                    if len(cand) >= 4:
                        active_venue = cand

    return SessionQueryState(
        last_list=last_list,
        lists_by_sport=lists_by_sport,
        active_venue=active_venue,
        active_district=active_district,
        active_sport=active_sport,
        active_max_price=active_max_price,
        last_turn_empty_search=last_turn_empty_search,
    )


# --------------------------------------------------------------------------- #
# Layer 2 — Semantic Router using existing ONNX E5Embedder
# --------------------------------------------------------------------------- #
_SEMANTIC_ANCHORS: dict[str, tuple[str, ...]] = {
    "rag": (
        "chính sách hủy đặt sân và hoàn tiền trên hệ thống",
        "trời mưa to giông bão có được hủy sân hoặc đổi lịch không",
        "thời gian xử lý hoàn tiền mất bao lâu và có mất phí không",
        "hướng dẫn đăng ký tài khoản đặt sân và thanh toán",
        "số hotline email hỗ trợ và khiếu nại sự cố của website",
        "đến muộn hoặc đánh quá giờ quy định xử lý thế nào",
    ),
    "sql_fields": (
        "tìm danh sách sân bóng đá cầu lông pickleball tennis bóng rổ",
        "giá thuê sân theo giờ và khung giờ mở cửa của sân",
        "sân nào giá rẻ nhất hoặc đắt nhất hệ thống",
        "sân có chỗ gửi xe thuê giày thuê đồ thể thao hay mái che không",
        "ngân sách bao nhiêu tiền thì thuê được sân thể thao nào",
    ),
    "sql_nearby": (
        "tìm các sân thể thao gần tôi nhất theo vị trí hiện tại",
        "cho xem khoảng cách từ chỗ tôi đến các sân quanh đây",
    ),
    "direct_oos": (
        "gợi ý quán ăn lẩu nướng nhà hàng quán cafe ngon gần đây",
        "viết code lập trình python giải bài toán công thức nấu ăn",
        "đặt vé máy bay khách sạn tư vấn cổ phiếu chứng khoán",
    ),
}

_ANCHOR_VECS: dict[str, list[list[float]]] | None = None
_ANCHOR_LOCK = threading.Lock()


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _route_layer2_semantic(
    user_message: str,
    *,
    embed_fn: Any | None = None,
    min_score: float = 0.80,
    min_margin: float = 0.025,
) -> RouteDecision | None:
    """Layer 2: Cosine similarity routing against compact anchor utterances via E5."""
    global _ANCHOR_VECS
    if embed_fn is None:
        try:
            from functions.knowledge.models.embedding import get_embedder

            embed_fn = get_embedder().embed_query
        except Exception as exc:
            logger.debug("L2 semantic router skipped (embedder unavailable): %s", exc)
            return None

    try:
        if embed_fn is not None and _ANCHOR_VECS is None:
            with _ANCHOR_LOCK:
                if _ANCHOR_VECS is None:
                    vecs: dict[str, list[list[float]]] = {}
                    for label, phrases in _SEMANTIC_ANCHORS.items():
                        vecs[label] = [list(embed_fn(p)) for p in phrases]
                    _ANCHOR_VECS = vecs
        anchor_vecs = _ANCHOR_VECS or {}
        if not anchor_vecs:
            return None
        q_vec = list(embed_fn(user_message))
        scores: list[tuple[str, float]] = []
        for label, vec_list in anchor_vecs.items():
            best_for_label = max((_cosine(q_vec, v) for v in vec_list), default=0.0)
            scores.append((label, best_for_label))
        scores.sort(key=lambda pair: pair[1], reverse=True)
        if not scores:
            return None
        top_label, top_score = scores[0]
        second_score = scores[1][1] if len(scores) > 1 else 0.0
        if top_score < min_score or (top_score - second_score) < min_margin:
            return None

        if top_label == "direct_oos":
            return RouteDecision(
                mode="direct",
                memory_mode="isolate",
                rewritten_query=user_message,
                layer="L2_semantic",
                confidence=round(top_score, 4),
                reason=f"l2_semantic_oos({top_score:.3f})",
            )
        if top_label == "rag":
            return RouteDecision(
                mode="rag",
                memory_mode="working_memory",
                rewritten_query=user_message,
                layer="L2_semantic",
                confidence=round(top_score, 4),
                reason=f"l2_semantic_rag({top_score:.3f})",
            )
        if top_label == "sql_nearby":
            return RouteDecision(
                mode="sql",
                memory_mode="isolate",
                rewritten_query=user_message,
                forced_tool=("tim_san_gan_nhat", {"che_do": "gan_toi", "limit": 5}),
                layer="L2_semantic",
                confidence=round(top_score, 4),
                reason=f"l2_semantic_nearby({top_score:.3f})",
            )
        return RouteDecision(
            mode="sql",
            memory_mode="working_memory",
            rewritten_query=user_message,
            layer="L2_semantic",
            confidence=round(top_score, 4),
            reason=f"l2_semantic_sql({top_score:.3f})",
        )
    except Exception as exc:
        logger.debug("L2 semantic router error: %s", exc)
        return None


# --------------------------------------------------------------------------- #
# Layer 1 + Cascade Orchestrator
# --------------------------------------------------------------------------- #
def _is_owner_or_admin(auth_context: dict[str, Any] | None) -> tuple[bool, bool]:
    if not isinstance(auth_context, dict):
        return False, False
    role = str(auth_context.get("role") or "").strip().lower()
    return role in {"chu_san", "owner"}, role == "admin"


def route_query(
    user_message: str,
    history: list[dict[str, Any]] | None = None,
    *,
    auth_context: dict[str, Any] | None = None,
    enable_semantic_l2: bool = True,
    embed_fn: Any | None = None,
    today: date | None = None,
) -> RouteDecision:
    """Run the 3-layer Hybrid Cascade Router and return a structured ``RouteDecision``."""
    text = (user_message or "").strip()
    hist = list(history) if history else []
    folded = fold_vi(text)
    state = extract_session_state(hist)
    is_owner, is_admin = _is_owner_or_admin(auth_context)

    # ------------------------------------------------------------------ #
    # L1.1: Security / Privacy / Read-Only Guardrails / Greetings / OOS
    # ------------------------------------------------------------------ #
    if _GREETING_RE.match(folded):
        return RouteDecision(
            mode="direct",
            memory_mode="isolate",
            rewritten_query=text,
            layer="L1_rule",
            confidence=1.0,
            reason="l1_greeting",
        )

    # Unauthorized booking lookup by another person's phone number (non-admin)
    if (
        not is_admin
        and _PHONE_RE.search(text)
        and _BOOKING_LOOKUP_RE.search(folded)
    ):
        return RouteDecision(
            mode="direct",
            memory_mode="isolate",
            rewritten_query=text,
            direct_reply=(
                "Xin lỗi, vì lý do bảo mật thông tin cá nhân, tôi không thể kiểm tra lịch đặt sân "
                "của số điện thoại khác. Vui lòng đăng nhập đúng tài khoản của bạn để xem lịch đặt cá nhân."
            ),
            layer="L1_rule",
            confidence=1.0,
            reason="l1_rbac_phone_booking_denial",
        )

    # Read-only booking mutation request (e.g. 'Đổi sang sân số 2 giúp mình được không?')
    if _BOOKING_MUTATION_RE.search(folded) and not _POLICY_QUESTION_CUE_RE.search(folded):
        return RouteDecision(
            mode="direct",
            memory_mode="working_memory",
            rewritten_query=text,
            direct_reply=(
                "Hiện tại trợ lý ảo SportAI chỉ hỗ trợ tra cứu thông tin sân, lịch trống và giải đáp chính sách, "
                "chưa hỗ trợ trực tiếp thao tác tạo, đổi hoặc hủy đơn đặt sân. "
                "Bạn vui lòng đăng nhập mục quản lý đơn trên ALObooking.com hoặc liên hệ trực tiếp chủ sân / "
                "hotline 0356014638 để được hỗ trợ đổi lịch nhé."
            ),
            layer="L1_rule",
            confidence=1.0,
            reason="l1_readonly_mutation_refusal",
        )

    # Clear out-of-scope (food/restaurant, coding, stocks, flights, future weather prediction)
    if _OOS_STRONG_RE.search(folded) and not _POLICY_QUESTION_CUE_RE.search(folded):
        # Allow future-prediction handler in ai_model.py to produce its dedicated weather message
        return RouteDecision(
            mode="direct",
            memory_mode="isolate",
            rewritten_query=text,
            layer="L1_rule",
            confidence=1.0,
            reason="l1_clear_oos",
        )

    # Summary / broad cross-turn session memory requests -> never force single SQL tool
    if _SUMMARY_OR_SESSION_RE.search(folded):
        return RouteDecision(
            mode="hybrid",
            memory_mode="working_memory",
            rewritten_query=text,
            layer="L1_rule",
            confidence=0.95,
            reason="l1_session_summary_or_budget_compare",
        )

    # ------------------------------------------------------------------ #
    # L1.2: Extract domain signals
    # ------------------------------------------------------------------ #
    sport = extract_sport(text)
    areas = extract_areas(text)
    budget = extract_budget_vnd(text)
    rel_date = extract_relative_date(text, today=today)
    has_policy_strong = bool(_STRONG_POLICY_ONLY_RE.search(folded))
    has_policy_cue = bool(_POLICY_QUESTION_CUE_RE.search(folded))
    has_events_or_passes = bool(_EVENTS_OR_PASSES_RE.search(folded))
    has_explicit_code = bool(_FIELD_OR_BOOKING_CODE_RE.search(text))
    has_cheapest = bool(_CHEAPEST_RE.search(folded))
    has_expensive = bool(_EXPENSIVE_RE.search(folded))
    has_avail = bool(_AVAILABILITY_CUE_RE.search(folded))
    has_location_ref = bool(_LOCATION_REF_RE.search(folded))
    has_anaphora = bool(_ANAPHORA_VENUE_RE.search(folded))
    has_facility_info = bool(_FACILITY_OR_INFO_RE.search(folded))

    # Skip forcing pure catalog SQL on owner/admin management turns or explicit booking/field codes
    if has_explicit_code or (
        is_owner
        and re.search(r"doanh\s+thu|san\s+cua\s+toi|ho\s+so|thong\s+ke|phieu\s+dat", folded)
    ):
        return RouteDecision(
            mode="sql" if not has_policy_strong else "hybrid",
            memory_mode="isolate" if has_explicit_code else "working_memory",
            rewritten_query=text,
            layer="L1_rule",
            confidence=0.95,
            reason="l1_explicit_code_or_owner_scope",
        )

    # ------------------------------------------------------------------ #
    # L1.3: Pure Policy / Platform Hotline / Refund / Reschedule -> RAG
    # ------------------------------------------------------------------ #
    if has_policy_strong and not areas and not has_cheapest and not has_expensive and budget is None:
        # Check if user also mentioned a specific venue or ordinal (then it's hybrid, not pure rag)
        ordinals_chk = extract_ordinal_indices(text, len(state.last_list))
        has_named_venue_cue = bool(
            re.search(
                r"\bsan\s+[A-ZÀ-Ỹ][^\n?!.,]{2,30}",
                text,
            )
        )
        if not ordinals_chk and not has_named_venue_cue and not has_anaphora:
            # Canonicalize noisy colloquial RAG phrasings so Jina Reranker reliably clears 0.40
            forced_rag: tuple[str, dict[str, Any]] | None = None
            if re.search(r"hotline|so\s+dien\s+thoai\s+(?:tong\s+dai|ho\s+tro|cskh|cua\s+website|website)", folded):
                forced_rag = (
                    "search_knowledge",
                    {"query": "Hotline và email hỗ trợ chính thức của website ALObooking.com"},
                )
            elif re.search(r"hoan\s+tien", folded) and re.search(
                r"bao\s+lau|thoi\s+gian|mat\s+phi|phi\s+", folded
            ):
                forced_rag = (
                    "search_knowledge",
                    {"query": "Thời gian xử lý hoàn tiền dự kiến là bao lâu và khoản phí khấu trừ khi hoàn tiền"},
                )
            is_standalone_rag = bool(
                re.search(r"hotline|alobooking|website|mua\s+(?:to|lon)|hoan\s+tien|chuyen\s+lich|doi\s+lich", folded)
            )
            return RouteDecision(
                mode="rag",
                memory_mode="isolate" if is_standalone_rag else "working_memory",
                rewritten_query=text,
                forced_tool=forced_rag,
                layer="L1_rule",
                confidence=0.96,
                reason="l1_policy_rag_canonical" if forced_rag else "l1_policy_rag",
            )

    # ------------------------------------------------------------------ #
    # L1.4: Ordinal Resolution ('sân thứ nhất', 'sân 2', 'sân 1 và sân 2', 'sân đầu tiên...')
    # ------------------------------------------------------------------ #
    # If the user explicitly references a sport list (e.g. 'trong danh sách sân cầu lông đó'),
    # look up that sport's remembered list even if an intervening turn searched another sport with 0 results.
    target_list = state.last_list
    if sport and sport in state.lists_by_sport and (
        not target_list or re.search(r"danh\s+sach", folded)
    ):
        target_list = state.lists_by_sport[sport]
    ordinals = extract_ordinal_indices(text, len(target_list))
    if ordinals and not has_policy_strong:
        chosen = [target_list[i] for i in ordinals]
        resolved_names = tuple(item["ten_san"] for item in chosen)
        if len(chosen) >= 2:
            kw_pipe = "|".join(resolved_names[:3])
            rewritten = (
                f"So sánh thông tin (giá thuê, giờ mở cửa, địa chỉ) giữa "
                f"{' và '.join(resolved_names)}."
            )
            return RouteDecision(
                mode="sql",
                memory_mode="resolve_ordinal",
                rewritten_query=rewritten,
                forced_tool=(
                    "search_fields",
                    {
                        "mode": "fields",
                        "keyword": kw_pipe,
                        "include_rules": False,
                        "limit": max(5, len(chosen)),
                    },
                ),
                layer="L1_rule",
                confidence=0.99,
                reason="l1_multi_ordinal_compare",
                resolved_venues=resolved_names,
            )

        target = chosen[0]
        target_name = target["ten_san"]
        target_id = target["ma_san"] or target_name
        if has_avail:
            target_date = rel_date or (today or datetime.now(_VN_TZ).date()).isoformat()
            rewritten = f"Kiểm tra lịch trống của {target_name} ngày {target_date}: {text}"
            return RouteDecision(
                mode="sql",
                memory_mode="resolve_ordinal",
                rewritten_query=rewritten,
                forced_tool=(
                    "get_bookings",
                    {
                        "action": "availability",
                        "field_id": target_id,
                        "date": target_date,
                    },
                ),
                layer="L1_rule",
                confidence=0.99,
                reason="l1_ordinal_availability",
                resolved_venues=(target_name,),
            )

        want_rules = bool(
            re.search(r"noi\s+quy|giay|quy\s+dinh|dieu\s+khoan|trang\s+phuc|mai\s+che|gui\s+xe|o\s+to", folded)
        )
        # Clean rewritten prompt without raw ordinal digits (prevents 4B model misreading 'sân 2' as '2 sân trống')
        if re.search(r"\bo\s+dau\b|dia\s+chi", folded):
            rewritten = f"Địa chỉ và thông tin cơ bản của {target_name} ở đâu?"
        else:
            rewritten = f"Cho tôi xem thông tin chi tiết của {target_name}."
        return RouteDecision(
            mode="sql",
            memory_mode="resolve_ordinal",
            rewritten_query=rewritten,
            forced_tool=(
                "search_fields",
                {
                    "mode": "fields",
                    "keyword": target_name,
                    "include_rules": want_rules,
                    "include_events": has_events_or_passes,
                },
            ),
            layer="L1_rule",
            confidence=0.99,
            reason="l1_single_ordinal_lookup",
            resolved_venues=(target_name,),
        )

    # ------------------------------------------------------------------ #
    # L1.5: Anaphora & Bare-Time Follow-up ('chỗ đó', 'sân đó', 'mai 8h sáng', 'à nhầm tối mai 8h')
    # ------------------------------------------------------------------ #
    is_bare_time_followup = (
        bool(hist)
        and (has_avail or rel_date is not None)
        and not areas
        and not sport
        and budget is None
        and not has_policy_strong
        and len(text.split()) <= 14
    )
    if (
        bool(hist)
        and (has_anaphora or is_bare_time_followup)
        and not has_policy_strong
        and not areas
        and not sport
    ):
        # Never treat a turn that already names a specific venue (e.g. 'Sân Thủy Lợi ... của sân này') as bare anaphora
        has_inline_named_venue = bool(
            re.search(r"\bsan\s+[A-ZÀ-Ỹ][^\n?!.,]{2,30}", text)
        )
        if not has_inline_named_venue:
            if state.active_venue:
                if has_avail or rel_date is not None:
                    target_date = rel_date or (today or datetime.now(_VN_TZ).date()).isoformat()
                    rewritten = f"Kiểm tra lịch trống của {state.active_venue} ngày {target_date}: {text}"
                    return RouteDecision(
                        mode="sql",
                        memory_mode="resolve_ordinal",
                        rewritten_query=rewritten,
                        forced_tool=(
                            "get_bookings",
                            {
                                "action": "availability",
                                "field_id": state.active_venue,
                                "date": target_date,
                            },
                        ),
                        layer="L1_rule",
                        confidence=0.96,
                        reason="l1_anaphora_or_time_availability",
                        resolved_venues=(state.active_venue,),
                    )
                if has_facility_info:
                    rewritten = f"Kiểm tra dịch vụ và thông tin của {state.active_venue}: {text}"
                    return RouteDecision(
                        mode="sql",
                        memory_mode="resolve_ordinal",
                        rewritten_query=rewritten,
                        forced_tool=(
                            "search_fields",
                            {
                                "mode": "fields",
                                "keyword": state.active_venue,
                                "include_rules": True,
                            },
                        ),
                        layer="L1_rule",
                        confidence=0.96,
                        reason="l1_anaphora_facility_lookup",
                        resolved_venues=(state.active_venue,),
                    )
            elif state.last_turn_empty_search and not state.active_venue and not state.last_list:
                # Previous turn actually returned 0 venues (e.g. Hai Bà Trưng has no basketball courts):
                # reply truthfully instead of fabricating a venue or hitting OOS refusal.
                scope_parts: list[str] = []
                if state.active_sport:
                    scope_parts.append(f"sân {state.active_sport}")
                else:
                    scope_parts.append("sân phù hợp")
                if state.active_district:
                    scope_parts.append(f"ở khu vực {state.active_district}")
                scope_desc = " ".join(scope_parts)
                return RouteDecision(
                    mode="direct",
                    memory_mode="working_memory",
                    rewritten_query=text,
                    direct_reply=(
                        f"Hiện tại hệ thống chưa tìm thấy {scope_desc} nào nên tôi chưa có sân cụ thể "
                        "để kiểm tra lịch trống hay tiện ích (mái che, dịch vụ). "
                        "Bạn có muốn mình tìm ở quận khác tại Hà Nội hoặc đổi sang môn thể thao khác không?"
                    ),
                    layer="L1_rule",
                    confidence=0.95,
                    reason="l1_followup_after_empty_search",
                )

    # ------------------------------------------------------------------ #
    # L1.6: Filter Refinement & Location-Preserving Sport Pivot
    # ------------------------------------------------------------------ #
    # 1) Price refinement inheriting active district & sport (e.g. 'Lọc giúp mình mấy sân giá dưới 500k/tiếng thôi nhé')
    if (
        budget is not None
        and _REFINEMENT_RE.search(folded)
        and not areas
        and not sport
        and (state.active_district or state.active_sport)
    ):
        args: dict[str, Any] = {
            "mode": "fields",
            "max_price": budget,
            "status": "Đang mở",
            "sort_by": "price_asc",
            "limit": 5,
        }
        if state.active_district:
            args["keyword"] = state.active_district
        if state.active_sport:
            args["field_type"] = state.active_sport
        return RouteDecision(
            mode="sql",
            memory_mode="working_memory",
            rewritten_query=text,
            forced_tool=("search_fields", args),
            layer="L1_rule",
            confidence=0.98,
            reason="l1_price_refinement_inherit_scope",
        )

    # 2) Sport pivot preserving active district (e.g. 'chuyển sang chơi Pickleball thì quanh đó có sân nào không?')
    if sport and has_location_ref and not areas and state.active_district and not has_policy_strong:
        args = {
            "mode": "fields",
            "keyword": state.active_district,
            "field_type": sport,
            "status": "Đang mở",
            "sort_by": "price_asc",
            "limit": 5,
        }
        return RouteDecision(
            mode="sql",
            memory_mode="working_memory",
            rewritten_query=text,
            forced_tool=("search_fields", args),
            layer="L1_rule",
            confidence=0.97,
            reason="l1_sport_pivot_keep_district",
        )

    # 3) Service follow-up without naming a venue (e.g. 'Có cho thuê đồ thể thao không? Tụi mình chưa có đồ.')
    if (
        bool(hist)
        and _SERVICE_FOLLOWUP_RE.search(folded)
        and not areas
        and not sport
        and not has_policy_strong
        and (state.active_venue or state.active_district)
    ):
        args = {
            "mode": "fields",
            "include_rules": True,
            "status": "Đang mở",
            "limit": 5,
        }
        if state.active_venue and len(state.last_list) <= 1:
            args["keyword"] = state.active_venue
        else:
            if state.active_district:
                args["keyword"] = state.active_district
            if state.active_sport:
                args["field_type"] = state.active_sport
        return RouteDecision(
            mode="sql",
            memory_mode="working_memory",
            rewritten_query=text,
            forced_tool=("search_fields", args),
            layer="L1_rule",
            confidence=0.95,
            reason="l1_service_followup_inherit_scope",
        )

    # ------------------------------------------------------------------ #
    # L1.7: Strong Standalone SQL Signals (isolate history & force SQL tool)
    # ------------------------------------------------------------------ #
    if not has_policy_strong and not has_events_or_passes:
        # 1) Nearest to user GPS
        if _NEAREST_USER_RE.search(folded) and not areas:
            near_args: dict[str, Any] = {
                "che_do": "gan_nhau" if "gan nhau" in folded else "gan_toi",
                "limit": 5,
            }
            if sport:
                near_args["loai_san"] = sport
            return RouteDecision(
                mode="sql",
                memory_mode="isolate",
                rewritten_query=text,
                forced_tool=("tim_san_gan_nhat", near_args),
                layer="L1_rule",
                confidence=0.98,
                reason="l1_nearest_user_fields",
            )

        # 2) Most expensive / Cheapest queries
        if (has_expensive or has_cheapest) and re.search(r"\bsan\b", folded):
            sort_mode = "price_desc" if has_expensive else "price_asc"
            mm_args: dict[str, Any] = {
                "mode": "fields",
                "status": "Đang mở",
                "sort_by": sort_mode,
                "limit": 1 if re.search(r"chi\s+tiet", folded) else 5,
            }
            if sport:
                mm_args["field_type"] = sport
            if areas:
                mm_args["keyword"] = "|".join(areas[:2])
            elif (
                has_cheapest
                and state.active_district
                and sport
                and sport == state.active_sport
                and not re.search(r"he\s+thong|toan\s+bo|tat\s+ca", folded)
            ):
                # e.g. Phiên 3 T4: 'Cho mình xem thông tin chi tiết sân Pickleball rẻ nhất nhé.' right after Đống Đa Pickleball
                mm_args["keyword"] = state.active_district
            if budget is not None:
                mm_args["max_price"] = budget
            return RouteDecision(
                mode="sql",
                memory_mode="working_memory" if mm_args.get("keyword") == state.active_district and not areas else "isolate",
                rewritten_query=text,
                forced_tool=("search_fields", mm_args),
                layer="L1_rule",
                confidence=0.98,
                reason=f"l1_{sort_mode}_lookup",
            )

        # 3) Standalone budget query ('tôi có 150 nghìn...', 'với 200k thì chơi được sân cầu lông nào?', 'với 100k thì có chơi được sân tennis nào không?')
        if budget is not None and re.search(r"\b(?:san|choi|thue|da|danh)\b", folded):
            bud_args: dict[str, Any] = {
                "mode": "fields",
                "max_price": budget,
                "status": "Đang mở",
                "sort_by": "price_asc",
                "limit": 5,
            }
            if sport:
                bud_args["field_type"] = sport
            if areas:
                bud_args["keyword"] = "|".join(areas[:2])
            return RouteDecision(
                mode="sql",
                memory_mode="isolate",
                rewritten_query=text,
                forced_tool=("search_fields", bud_args),
                layer="L1_rule",
                confidence=0.98,
                reason="l1_standalone_budget_sql",
            )

        # 4) Standalone Area + Sport / 'sân' lookup (covers accented & unaccented, 'TP. Hà Nội', 'Mỹ Đình', 'Hai Ba Trung')
        if areas and (sport or re.search(r"\bsan\b", folded)):
            # Do not hijack queries about a specific named venue (e.g. 'Sân Đại học sư phạm Hà Nội', 'Sân Golf Long Biên')
            is_specific_named_venue = bool(
                re.search(
                    r"(?:\bsan\s+(?:golf|thuy\s+loi|dai\s+hoc|van\s+phu|trieu\s+khuc|bach\s+khoa|pham\s+tu|tvc|tennis\s+cau\s+giay|bong\s+ro\s+tpz|nhan\s+my)|"
                    r"noi\s+quy|bao\s+truoc|huy\s+lich|huy\s+san|so\s+dien\s+thoai|dia\s+chi\s*,)",
                    folded,
                )
            )
            has_area_search_cue = bool(
                re.search(
                    r"(?:cac\s+san|co\s+san|tim\s+san|danh\s+sach|xem\s+(?:lai\s+)?(?:cac\s+|danh\s+sach\s+)?san|"
                    r"muon\s+(?:di\s+)?(?:danh|choi|da)|o\s+(?:khu|quan|huyen|tp|ha\s+noi|hai\s+ba\s+trung|cau\s+giay|dong\s+da|my\s+dinh)|"
                    r"tai\s+(?:khu|quan|huyen|tp|ha\s+noi)|gan\s+khu)",
                    folded,
                )
            )
            if not is_specific_named_venue and has_area_search_cue:
                area_args: dict[str, Any] = {
                    "mode": "fields",
                    "keyword": "|".join(areas[:2]),
                    "status": "Đang mở",
                    "sort_by": "price_asc",
                    "limit": 5,
                }
                if sport:
                    area_args["field_type"] = sport
                if budget is not None:
                    area_args["max_price"] = budget
                return RouteDecision(
                    mode="sql",
                    memory_mode="isolate",
                    rewritten_query=text,
                    forced_tool=("search_fields", area_args),
                    layer="L1_rule",
                    confidence=0.97,
                    reason="l1_standalone_area_sql",
                )

    # ------------------------------------------------------------------ #
    # Layer 2: Semantic Router (only when L1 had no high-precision match)
    # ------------------------------------------------------------------ #
    if enable_semantic_l2 and not has_policy_cue and not has_events_or_passes:
        l2 = _route_layer2_semantic(text, embed_fn=embed_fn)
        if l2 is not None:
            return l2

    # ------------------------------------------------------------------ #
    # Layer 3: Fall through to qwen3:4b-instruct
    # ------------------------------------------------------------------ #
    return RouteDecision(
        mode="hybrid",
        memory_mode="working_memory" if hist else "isolate",
        rewritten_query=text,
        layer="L3_llm",
        confidence=0.5,
        reason="l3_llm_fallback",
    )
