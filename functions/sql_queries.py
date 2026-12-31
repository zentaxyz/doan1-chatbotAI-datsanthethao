"""Read-only SQL query functions for the AI SQL Tools layer.

Security & Performance Principles
---------------------------------
- Every query runs strictly through ``database.ai_readonly_connection()``
  (``mode=ro``, ``PRAGMA query_only = ON``, and ``set_authorizer`` blocking
  writes, table ``Admin``, and column ``MatKhau``).
- 100% parameterized queries (``?``) with escaped ``LIKE`` wildcards.
- Explicit column whitelists aligned 100% with the ``v_ai_*`` views in
  ``database/quanlydatsan.db``; never ``SELECT *`` on base tables.
- Index-friendly predicates: exact uppercase equality (``MaKhach = ?``,
  ``MaPhieu = ?``, ``MaSan = ?``, ``MaTrangThai = ?``, ``SoDienThoai = ?``)
  without wrapping indexed columns in functions so SQLite uses B-tree indexes.
- Batched secondary queries (``IN (?, ...)``) for optional ``include_rules``
  and ``include_events`` to avoid N+1 queries and save tokens for small LLMs.
"""

from __future__ import annotations

import logging
import math
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone, tzinfo
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from database import ai_readonly_connection

logger = logging.getLogger(__name__)

try:
    _VN_TZ: tzinfo = ZoneInfo("Asia/Ho_Chi_Minh")
except ZoneInfoNotFoundError:
    _VN_TZ = timezone(timedelta(hours=7))

DEFAULT_LIMIT = 5
MAX_LIMIT = 10
MAX_EVENTS_PER_FIELD = 5
DEFAULT_UPCOMING_DAYS = 7
MAX_UPCOMING_DAYS = 31

_SPORT_TYPE_ALIASES: dict[str, str] = {
    "badminton": "cầu lông",
    "football": "bóng đá",
    "soccer": "bóng đá",
    "basketball": "bóng rổ",
    "swimming": "bơi",
    "swim": "bơi",
    "pool": "bơi",
    "tennis": "tennis",
    "pickleball": "pickleball",
    "golf": "golf",
}


def normalize_field_type(value: str | None) -> str | None:
    """Normalize English/shorthand sport types into Vietnamese DB substrings."""
    cleaned = _clean_text(value)
    if not cleaned:
        return None
    mapped = _SPORT_TYPE_ALIASES.get(cleaned.casefold())
    if mapped:
        return mapped
    return cleaned

_FIELD_CODE_RE = re.compile(r"^[A-Za-z]{2,4}\d{1,4}$")
_STATUS_CODE_RE = re.compile(r"^TT\d{2}$", re.IGNORECASE)
_FULL_PHONE_RE = re.compile(r"^0\d{8,10}$")
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_MONTH_DAY_RE = re.compile(r"^(\d{2})-(\d{2})$")


def _clamp_limit(
    limit: int | None, default: int = DEFAULT_LIMIT, maximum: int = MAX_LIMIT
) -> int:
    if limit is None:
        return default
    return max(1, min(int(limit), maximum))


def _clean_text(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = str(value).strip()
    return cleaned if cleaned else None


def _normalize_status(value: str | None) -> str | None:
    """Normalize slash-joined status strings like ``'TT05/Đang mở'`` -> ``'Đang mở'``."""
    cleaned = _clean_text(value)
    if not cleaned:
        return None
    if "/" in cleaned:
        parts = [p.strip() for p in cleaned.split("/") if p.strip()]
        non_codes = [p for p in parts if not _STATUS_CODE_RE.match(p)]
        if non_codes:
            return non_codes[0]
        if parts:
            return parts[0]
    return cleaned


def _like_pattern(value: str) -> str:
    """Build a case-folded substring LIKE pattern with escaped wildcards."""
    escaped = (
        value.casefold().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    )
    return f"%{escaped}%"


def _compact_dict(row: dict[str, Any]) -> dict[str, Any]:
    """Strip surrounding whitespace on string values to keep JSON payloads concise."""
    out: dict[str, Any] = {}
    for key, val in row.items():
        if isinstance(val, str):
            val = val.strip()
        out[key] = val
    return out


def search_fields(
    keyword: str | None = None,
    field_type: str | None = None,
    max_price: float | None = None,
    status: str | None = None,
    include_rules: bool = False,
    include_events: bool = False,
    sort_by: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Search sports fields from ``v_ai_san`` with optional rules and events.

    By default, queries ONLY ``v_ai_san`` (field info + ``DanhSachDichVu`` +
    ``TomTatVeThang``) and skips ``v_ai_san_dieu_khoan`` and ``v_ai_san_su_kien``
    to minimize LLM token usage.
    """
    safe_limit = _clamp_limit(limit)
    kw = _clean_text(keyword)
    ftype = normalize_field_type(field_type)
    st = _normalize_status(status)

    conditions, params = _build_search_fields_where(
        kw=kw, ftype=ftype, max_price=max_price, st=st
    )
    where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    sort_norm = str(sort_by or "").strip().lower()
    if sort_norm == "price_asc":
        order_sql = "ORDER BY CASE WHEN GiaTheoGio IS NULL THEN 1 ELSE 0 END, GiaTheoGio ASC, MaSan ASC "
    elif sort_norm == "price_desc":
        order_sql = "ORDER BY CASE WHEN GiaTheoGio IS NULL THEN 1 ELSE 0 END, GiaTheoGio DESC, MaSan ASC "
    else:
        order_sql = "ORDER BY MaSan ASC "
    sql = (
        "SELECT MaSan, TenSan, TenLoaiSan, Diachi, GioBatDau, GioKetThuc, "
        "GiaTheoGio, SoLienHe, TenTrangThai, DanhSachDichVu, TomTatVeThang, "
        "COUNT(*) OVER() AS _TotalMatching "
        f"FROM v_ai_san{where_sql} "
        f"{order_sql}"
        "LIMIT ?"
    )
    params.append(safe_limit)

    with ai_readonly_connection(db_path) as conn:
        rows: list[Any] = []
        # Fast indexed SQLite FTS5 path when keyword is non-code text and san_search_fts exists
        has_field_code_part = bool(
            kw and any(_FIELD_CODE_RE.match(p.strip()) for p in kw.split("|") if p.strip())
        )
        if kw and not has_field_code_part:
            fts_expr = _build_fts5_match_expr(kw)
            if fts_expr:
                try:
                    fts_conditions, fts_params = _build_search_fields_where(
                        kw=None, ftype=ftype, max_price=max_price, st=st
                    )
                    fts_conditions.insert(
                        0,
                        "MaSan IN (SELECT MaSan FROM san_search_fts WHERE san_search_fts MATCH ?)",
                    )
                    fts_params.insert(0, fts_expr)
                    fts_where = f" WHERE {' AND '.join(fts_conditions)}"
                    fts_sql = (
                        "SELECT MaSan, TenSan, TenLoaiSan, Diachi, GioBatDau, GioKetThuc, "
                        "GiaTheoGio, SoLienHe, TenTrangThai, DanhSachDichVu, TomTatVeThang, "
                        "COUNT(*) OVER() AS _TotalMatching "
                        f"FROM v_ai_san{fts_where} "
                        f"{order_sql}"
                        "LIMIT ?"
                    )
                    fts_params.append(safe_limit)
                    rows = conn.execute(fts_sql, fts_params).fetchall()
                except sqlite3.OperationalError:
                    rows = []
        if not rows:
            rows = conn.execute(sql, params).fetchall()
        # Accent-insensitive LIKE fallback ONLY when both FTS5 and primary accented LIKE return 0 rows
        if not rows and kw:
            fb_conditions, fb_params = _build_search_fields_where(
                kw=kw, ftype=ftype, max_price=max_price, st=st, unaccent=True
            )
            fb_where = f" WHERE {' AND '.join(fb_conditions)}" if fb_conditions else ""
            fb_sql = (
                "SELECT MaSan, TenSan, TenLoaiSan, Diachi, GioBatDau, GioKetThuc, "
                "GiaTheoGio, SoLienHe, TenTrangThai, DanhSachDichVu, TomTatVeThang, "
                "COUNT(*) OVER() AS _TotalMatching "
                f"FROM v_ai_san{fb_where} "
                f"{order_sql}"
                "LIMIT ?"
            )
            fb_params.append(safe_limit)
            rows = conn.execute(fb_sql, fb_params).fetchall()
        fields = [_compact_dict(dict(r)) for r in rows]
        if not fields:
            return []

        field_ids = [f["MaSan"] for f in fields]
        placeholders = ", ".join("?" for _ in field_ids)

        if include_rules:
            rules_sql = (
                "SELECT MaSan, DieuKhoanSan "
                "FROM v_ai_san_dieu_khoan "
                f"WHERE MaSan IN ({placeholders})"
            )
            rules_map = {
                row["MaSan"]: row["DieuKhoanSan"].strip()
                if isinstance(row["DieuKhoanSan"], str)
                else row["DieuKhoanSan"]
                for row in conn.execute(rules_sql, field_ids).fetchall()
            }
            for item in fields:
                item["DieuKhoanSan"] = rules_map.get(item["MaSan"])

        if include_events:
            events_sql = (
                "SELECT MaSan, TenSuKien, NgayBatDau, NgayKetThuc, Noidung "
                "FROM v_ai_san_su_kien "
                f"WHERE MaSan IN ({placeholders}) OR MaSan IS NULL "
                "ORDER BY CASE WHEN MaSan IS NULL THEN 1 ELSE 0 END, NgayBatDau ASC"
            )
            per_field: dict[str, list[dict[str, Any]]] = {fid: [] for fid in field_ids}
            global_events: list[dict[str, Any]] = []
            for row in conn.execute(events_sql, field_ids).fetchall():
                ev = _compact_dict(
                    {
                        "TenSuKien": row["TenSuKien"],
                        "NgayBatDau": row["NgayBatDau"],
                        "NgayKetThuc": row["NgayKetThuc"],
                        "Noidung": row["Noidung"],
                        "PhamVi": "Toàn hệ thống"
                        if row["MaSan"] is None
                        else row["MaSan"],
                    }
                )
                if row["MaSan"] is None:
                    global_events.append(ev)
                elif row["MaSan"] in per_field:
                    per_field[row["MaSan"]].append(ev)

            for item in fields:
                combined = per_field[item["MaSan"]] + global_events
                item["SuKien"] = combined[:MAX_EVENTS_PER_FIELD]

    return fields


def _build_fts5_match_expr(kw: str) -> str | None:
    """Build a safe, injection-proof SQLite FTS5 phrase MATCH expression supporting ``A|B`` OR queries."""
    from database import _vi_unaccent

    parts = [p.strip() for p in kw.split("|") if p.strip()]
    if not parts:
        return None
    or_clauses: list[str] = []
    for part in parts:
        folded = _vi_unaccent(part) or ""
        # Keep only alphanumeric word tokens (strips quotes, operators, punctuation safely)
        tokens = re.findall(r"[a-z0-9]+", folded)
        if not tokens:
            continue
        # Phrase match inside SearchFolded so 'cau giay' matches 'Cầu Giấy', NOT 'cầu lông' + 'thuê giày'
        phrase = " ".join(tokens)
        or_clauses.append(f'SearchFolded:"{phrase}"*')
    if not or_clauses:
        return None
    return " OR ".join(or_clauses)


def _build_search_fields_where(
    *,
    kw: str | None = None,
    ftype: str | None = None,
    max_price: float | None = None,
    st: str | None = None,
    unaccent: bool = False,
) -> tuple[list[str], list[Any]]:
    conditions: list[str] = []
    params: list[Any] = []
    fn = "vi_unaccent" if unaccent else "vi_lower"

    if kw:
        parts = [p.strip() for p in kw.split("|") if p.strip()]
        if len(parts) > 1:
            group: list[str] = []
            for part in parts:
                if _FIELD_CODE_RE.match(part):
                    group.append("MaSan = ?")
                    params.append(part.upper())
                else:
                    pat = _like_pattern(part)
                    group.append(
                        f"({fn}(TenSan) LIKE ? ESCAPE '\\' "
                        f"OR {fn}(COALESCE(Diachi, '')) LIKE ? ESCAPE '\\' "
                        f"OR {fn}(COALESCE(TenLoaiSan, '')) LIKE ? ESCAPE '\\' "
                        f"OR {fn}(COALESCE(DanhSachDichVu, '')) LIKE ? ESCAPE '\\')"
                    )
                    params.extend([pat, pat, pat, pat])
            conditions.append("(" + " OR ".join(group) + ")")
        elif _FIELD_CODE_RE.match(kw):
            conditions.append("MaSan = ?")
            params.append(kw.upper())
        else:
            pat = _like_pattern(kw)
            conditions.append(
                f"({fn}(TenSan) LIKE ? ESCAPE '\\' "
                f"OR {fn}(COALESCE(Diachi, '')) LIKE ? ESCAPE '\\' "
                f"OR {fn}(COALESCE(TenLoaiSan, '')) LIKE ? ESCAPE '\\' "
                f"OR {fn}(COALESCE(DanhSachDichVu, '')) LIKE ? ESCAPE '\\')"
            )
            params.extend([pat, pat, pat, pat])

    if ftype:
        conditions.append("vi_lower(COALESCE(TenLoaiSan, '')) LIKE ? ESCAPE '\\'")
        params.append(_like_pattern(ftype))

    if max_price is not None:
        conditions.append("GiaTheoGio IS NOT NULL AND GiaTheoGio <= ?")
        params.append(max_price)

    if st:
        if _STATUS_CODE_RE.match(st):
            conditions.append("MaTrangThai = ?")
            params.append(st.upper())
        else:
            conditions.append("vi_lower(COALESCE(TenTrangThai, '')) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(st))

    return conditions, params


def search_customer(
    keyword: str | None = None,
    customer_id: str | None = None,
    phone: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Search customer profiles from ``v_ai_khach_hang`` (never accesses ``MatKhau``)."""
    safe_limit = _clamp_limit(limit)
    cid = _clean_text(customer_id)
    ph = _clean_text(phone)
    kw = _clean_text(keyword)

    conditions: list[str] = []
    params: list[Any] = []

    if cid:
        # Direct PK lookup on KhachHang(MaKhach)
        conditions.append("MaKhach = ?")
        params.append(cid.upper())

    if ph:
        digits = re.sub(r"[\s.-]+", "", ph)
        if _FULL_PHONE_RE.match(digits):
            # Direct index lookup on idx_khach_sdt(SoDienThoai)
            conditions.append("SoDienThoai = ?")
            params.append(digits)
        else:
            conditions.append("SoDienThoai LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(digits))

    if kw:
        pat = _like_pattern(kw)
        conditions.append(
            "(MaKhach = ? "
            "OR vi_lower(TenKhach) LIKE ? ESCAPE '\\' "
            "OR SoDienThoai LIKE ? ESCAPE '\\' "
            "OR vi_lower(COALESCE(Email, '')) LIKE ? ESCAPE '\\' "
            "OR vi_lower(COALESCE(Diachi, '')) LIKE ? ESCAPE '\\')"
        )
        params.extend([kw.upper(), pat, pat, pat, pat])

    where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = (
        "SELECT MaKhach, TenKhach, SoDienThoai, Email, GioiTinh, NgaySinh, Diachi "
        f"FROM v_ai_khach_hang{where_sql} "
        "ORDER BY MaKhach ASC "
        "LIMIT ?"
    )
    params.append(safe_limit)

    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_customer_bookings(
    customer_id: str,
    status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve a customer's booking history from ``v_ai_phieu_dat``, newest first."""
    cid = _clean_text(customer_id)
    if not cid:
        raise ValueError("customer_id is required")

    safe_limit = _clamp_limit(limit)
    st = _normalize_status(status)
    d_from = _clean_text(date_from)
    d_to = _clean_text(date_to)

    # Index-friendly equality on idx_phieu_makhach_ngay(MaKhach, NgaySuDung DESC)
    conditions = ["MaKhach = ?"]
    params: list[Any] = [cid.upper()]

    if st:
        if _STATUS_CODE_RE.match(st):
            conditions.append("MaTrangThai = ?")
            params.append(st.upper())
        else:
            conditions.append("vi_lower(COALESCE(TenTrangThai, '')) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(st))

    if d_from:
        conditions.append("NgaySuDung >= ?")
        params.append(d_from)

    if d_to:
        conditions.append("NgaySuDung <= ?")
        params.append(d_to)

    sql = (
        "SELECT MaPhieu, MaKhach, TenKhach, MaSan, TenSan, TenLoaiSan, "
        "NgayDat, NgaySuDung, ThoiGianBatDau, ThoiGianKetThuc, "
        "TongTien, MaTrangThai, TenTrangThai, XacNhanThanhToan, "
        "SoLanThanhToan, TongDaThanhToan "
        f"FROM v_ai_phieu_dat WHERE {' AND '.join(conditions)} "
        "ORDER BY NgaySuDung DESC, ThoiGianBatDau DESC, MaPhieu DESC "
        "LIMIT ?"
    )
    params.append(safe_limit)

    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_booking_details(
    booking_id: str,
    customer_id: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve one booking from ``v_ai_phieu_dat`` with its ``LichSuThanhToan`` entries.

    When ``customer_id`` is provided, ownership is enforced directly in SQL.
    """
    bid = _clean_text(booking_id)
    if not bid:
        raise ValueError("booking_id is required")

    cid = _clean_text(customer_id)
    # Direct PK seek on PhieuDatSan(MaPhieu)
    conditions = ["MaPhieu = ?"]
    params: list[Any] = [bid.upper()]

    if cid:
        conditions.append("MaKhach = ?")
        params.append(cid.upper())

    booking_sql = (
        "SELECT MaPhieu, MaKhach, TenKhach, MaSan, TenSan, TenLoaiSan, "
        "NgayDat, NgaySuDung, ThoiGianBatDau, ThoiGianKetThuc, "
        "TongTien, MaTrangThai, TenTrangThai, XacNhanThanhToan, "
        "SoLanThanhToan, TongDaThanhToan, LanThanhToanCuoi, PhuongThucGanNhat "
        f"FROM v_ai_phieu_dat WHERE {' AND '.join(conditions)} "
        "LIMIT 1"
    )
    payments_sql = (
        "SELECT l.MaThanhToan, l.ThoiGianThanhToan, l.PhuongThucThanhToan, "
        "l.SoTien, l.MaTrangThai, TRIM(tt.TenTrangThai) AS TenTrangThai "
        "FROM LichSuThanhToan l "
        "LEFT JOIN TrangThai tt ON tt.MaTrangThai = l.MaTrangThai "
        "WHERE l.MaPhieu = ? "
        "ORDER BY l.ThoiGianThanhToan DESC, l.MaThanhToan DESC"
    )

    with ai_readonly_connection(db_path) as conn:
        row = conn.execute(booking_sql, params).fetchone()
        if row is None:
            return None
        booking = _compact_dict(dict(row))
        payment_rows = conn.execute(payments_sql, (booking["MaPhieu"],)).fetchall()
        booking["LichSuThanhToan"] = [_compact_dict(dict(p)) for p in payment_rows]
    return booking


def get_booking_statistics(
    customer_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve booking counts by status and totals from ``v_ai_thong_ke_khach_hang``."""
    cid = _clean_text(customer_id)
    if not cid:
        raise ValueError("customer_id is required")

    sql = (
        "SELECT MaKhach, TenKhach, TongSoPhieu, SoPhieuChoDuyet, SoPhieuDaDat, "
        "SoPhieuDaHuy, SoPhieuDaThanhToan, TongTienHieuLuc, TongTienDaThanhToan "
        "FROM v_ai_thong_ke_khach_hang "
        "WHERE MaKhach = ? "
        "LIMIT 1"
    )
    with ai_readonly_connection(db_path) as conn:
        row = conn.execute(sql, (cid.upper(),)).fetchone()
    return _compact_dict(dict(row)) if row is not None else None


def list_field_types(db_path: str | Path | None = None) -> list[dict[str, Any]]:
    """List all sports field categories in the system (for 'hệ thống có những loại sân nào?')."""
    sql = (
        "SELECT l.MaLoaiSan, l.TenLoaiSan, COUNT(s.MaSan) AS SoLuongSan "
        "FROM LoaiSan l "
        "LEFT JOIN San s ON s.MaLoaiSan = l.MaLoaiSan "
        "GROUP BY l.MaLoaiSan, l.TenLoaiSan "
        "ORDER BY l.MaLoaiSan ASC"
    )
    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_field_monthly_passes(
    field_name: str,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve monthly passes from ``v_ai_ve_thang`` filtered by field name (or field code)."""
    target = _clean_text(field_name)
    if not target:
        raise ValueError("field_name is required")

    safe_limit = _clamp_limit(limit)
    parts = [p.strip() for p in target.split("|") if p.strip()]
    if len(parts) > 1:
        group: list[str] = []
        params: list[Any] = []
        for part in parts:
            if _FIELD_CODE_RE.match(part):
                group.append("MaSan = ?")
                params.append(part.upper())
            else:
                group.append("vi_lower(TenSan) LIKE ? ESCAPE '\\'")
                params.append(_like_pattern(part))
        where_sql = "WHERE " + " OR ".join(group)
        params.append(max(safe_limit, MAX_LIMIT))
    elif _FIELD_CODE_RE.match(target):
        where_sql = "WHERE MaSan = ?"
        params = [target.upper(), safe_limit]
    else:
        where_sql = "WHERE vi_lower(TenSan) LIKE ? ESCAPE '\\'"
        params = [_like_pattern(target), safe_limit]

    sql = (
        "SELECT MaVe, MaSan, TenSan, TenLoaiSan, TenVe, GiaVe, SoBuoi, KhungGio, GhiChu "
        f"FROM v_ai_ve_thang {where_sql} "
        "ORDER BY MaSan ASC, GiaVe ASC "
        "LIMIT ?"
    )
    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def _resolve_event_window(
    raw_start: str | None,
    raw_end: str | None,
    ref_day: date,
) -> tuple[date, date] | None:
    """Resolve ``YYYY-MM-DD`` or recurring ``MM-DD`` event dates relative to ``ref_day``."""
    start_str = _clean_text(raw_start)
    if not start_str:
        return None
    end_str = _clean_text(raw_end)

    m_iso = _ISO_DATE_RE.match(start_str)
    if m_iso:
        try:
            start_dt = date(
                int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3))
            )
        except ValueError:
            return None
        end_dt = start_dt
        if end_str:
            m_end = _ISO_DATE_RE.match(end_str)
            if m_end:
                try:
                    end_dt = date(
                        int(m_end.group(1)), int(m_end.group(2)), int(m_end.group(3))
                    )
                except ValueError:
                    end_dt = start_dt
        return start_dt, max(start_dt, end_dt)

    m_md = _MONTH_DAY_RE.match(start_str)
    if m_md:
        month, day = int(m_md.group(1)), int(m_md.group(2))
        for year in (ref_day.year, ref_day.year + 1):
            try:
                start_dt = date(year, month, day)
            except ValueError:
                continue
            end_dt = start_dt
            if end_str:
                m_end_md = _MONTH_DAY_RE.match(end_str)
                if m_end_md:
                    try:
                        end_dt = date(
                            year, int(m_end_md.group(1)), int(m_end_md.group(2))
                        )
                        if end_dt < start_dt:
                            end_dt = date(
                                year + 1, int(m_end_md.group(1)), int(m_end_md.group(2))
                            )
                    except ValueError:
                        end_dt = start_dt
            if end_dt >= ref_day:
                return start_dt, end_dt
    return None


def get_upcoming_events(
    field_keyword: str | None = None,
    field_type: str | None = None,
    days_ahead: int = DEFAULT_UPCOMING_DAYS,
    reference_date: str | date | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve upcoming events within ``days_ahead`` or an explicit ``date_from..date_to`` range."""
    safe_limit = _clamp_limit(limit)
    safe_days = max(1, min(int(days_ahead), MAX_UPCOMING_DAYS))
    if isinstance(reference_date, date):
        ref_day = reference_date
    elif isinstance(reference_date, str) and reference_date.strip():
        ref_day = datetime.strptime(reference_date.strip(), "%Y-%m-%d").date()
    else:
        ref_day = datetime.now(_VN_TZ).date()
    explicit_start = (
        datetime.strptime(date_from.strip(), "%Y-%m-%d").date()
        if isinstance(date_from, str) and date_from.strip()
        else None
    )
    explicit_end = (
        datetime.strptime(date_to.strip(), "%Y-%m-%d").date()
        if isinstance(date_to, str) and date_to.strip()
        else None
    )
    window_start = explicit_start or ref_day
    window_end = explicit_end or (ref_day + timedelta(days=safe_days))

    kw = _clean_text(field_keyword)
    ftype = normalize_field_type(field_type)
    params: list[Any] = []
    conditions: list[str] = []
    if kw:
        if _FIELD_CODE_RE.match(kw):
            conditions.append("(e.MaSan = ? OR e.MaSan IS NULL)")
            params.append(kw.upper())
        else:
            conditions.append(
                "(vi_lower(COALESCE(e.TenSan, '')) LIKE ? ESCAPE '\\' OR e.MaSan IS NULL)"
            )
            params.append(_like_pattern(kw))
    if ftype:
        conditions.append("vi_lower(COALESCE(s.TenLoaiSan, '')) LIKE ? ESCAPE '\\'")
        params.append(_like_pattern(ftype))

    where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = (
        "SELECT e.MaSan, e.TenSan, e.TenSuKien, e.NgayBatDau, e.NgayKetThuc, e.Noidung "
        "FROM v_ai_san_su_kien e "
        "LEFT JOIN v_ai_san s ON s.MaSan = e.MaSan"
        f"{where_sql}"
    )
    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()

    upcoming: list[tuple[date, dict[str, Any]]] = []
    for row in rows:
        resolved = _resolve_event_window(row["NgayBatDau"], row["NgayKetThuc"], ref_day)
        if resolved is None:
            continue
        start_dt, end_dt = resolved
        if end_dt < window_start or start_dt > window_end:
            continue
        days_until = max(0, (start_dt - ref_day).days)
        upcoming.append(
            (
                start_dt,
                _compact_dict(
                    {
                        "TenSuKien": row["TenSuKien"],
                        "NgayBatDau": start_dt.isoformat(),
                        "NgayKetThuc": end_dt.isoformat()
                        if end_dt != start_dt
                        else None,
                        "Noidung": row["Noidung"],
                        "PhamVi": "Toàn hệ thống"
                        if row["MaSan"] is None
                        else (row["TenSan"] or row["MaSan"]),
                        "ConLaiNgay": days_until,
                    }
                ),
            )
        )

    upcoming.sort(key=lambda item: (item[0], item[1]["TenSuKien"]))
    return [item[1] for item in upcoming[:safe_limit]]


def _parse_hhmm(value: str | None) -> int | None:
    """Convert ``HH:MM`` (or ``HH:MM:SS``) into minutes since midnight."""
    cleaned = _clean_text(value)
    if not cleaned:
        return None
    parts = cleaned.split(":")
    if len(parts) < 2:
        return None
    try:
        hours, minutes = int(parts[0]), int(parts[1])
    except ValueError:
        return None
    if not (0 <= hours <= 24 and 0 <= minutes < 60):
        return None
    return hours * 60 + minutes


def _fmt_hhmm(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _compute_free_slots(
    open_time: str | None,
    close_time: str | None,
    busy_slots: list[dict[str, Any]],
) -> list[str] | None:
    """Subtract busy ``(ThoiGianBatDau, ThoiGianKetThuc)`` from ``[open_time, close_time]``."""
    start_m = _parse_hhmm(open_time)
    end_m = _parse_hhmm(close_time)
    if start_m is None or end_m is None or end_m <= start_m:
        return None

    intervals: list[tuple[int, int]] = []
    for slot in busy_slots:
        s = _parse_hhmm(slot.get("ThoiGianBatDau"))
        e = _parse_hhmm(slot.get("ThoiGianKetThuc"))
        if s is None or e is None or e <= s:
            continue
        clipped_s = max(start_m, s)
        clipped_e = min(end_m, e)
        if clipped_e > clipped_s:
            intervals.append((clipped_s, clipped_e))

    intervals.sort()
    merged: list[tuple[int, int]] = []
    for s, e in intervals:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    free: list[str] = []
    cursor = start_m
    for s, e in merged:
        if s > cursor:
            free.append(f"{_fmt_hhmm(cursor)}-{_fmt_hhmm(s)}")
        cursor = max(cursor, e)
    if cursor < end_m:
        free.append(f"{_fmt_hhmm(cursor)}-{_fmt_hhmm(end_m)}")
    return free


def check_field_availability(
    field_id_or_name: str,
    usage_date: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Check busy and remaining free slots of a field on a given date via ``v_ai_lich_ban`` (zero PII)."""
    target = _clean_text(field_id_or_name)
    day = _clean_text(usage_date)
    if not target or not day:
        raise ValueError("field_id_or_name and usage_date are required")

    if _FIELD_CODE_RE.match(target):
        field_sql = (
            "SELECT MaSan, TenSan, TenLoaiSan, GioBatDau, GioKetThuc, MaTrangThai, TenTrangThai "
            "FROM v_ai_san WHERE MaSan = ? LIMIT 1"
        )
        field_params: tuple[Any, ...] = (target.upper(),)
    else:
        field_sql = (
            "SELECT MaSan, TenSan, TenLoaiSan, GioBatDau, GioKetThuc, MaTrangThai, TenTrangThai "
            "FROM v_ai_san WHERE vi_lower(TenSan) LIKE ? ESCAPE '\\' ORDER BY MaSan ASC LIMIT 1"
        )
        field_params = (_like_pattern(target),)

    slots_sql = (
        "SELECT ThoiGianBatDau, ThoiGianKetThuc, MaTrangThai, TenTrangThai "
        "FROM v_ai_lich_ban "
        "WHERE MaSan = ? AND NgaySuDung = ? "
        "ORDER BY ThoiGianBatDau ASC"
    )
    with ai_readonly_connection(db_path) as conn:
        field_row = conn.execute(field_sql, field_params).fetchone()
        if field_row is None:
            return None
        field = _compact_dict(dict(field_row))
        busy_rows = conn.execute(slots_sql, (field["MaSan"], day)).fetchall()

    busy_slots = [_compact_dict(dict(r)) for r in busy_rows]
    is_closed = str(field.get("MaTrangThai") or "").upper() == "TT06"

    if is_closed:
        free_slots: list[str] | None = []
        note = "Sân hiện đang đóng cửa, không nhận đặt lịch."
    else:
        free_slots = _compute_free_slots(
            field["GioBatDau"], field["GioKetThuc"], busy_slots
        )
        if free_slots is not None:
            if not free_slots:
                note = "Sân đã kín lịch trong toàn bộ khung giờ hoạt động ngày này."
            elif not busy_slots:
                note = "Sân còn trống toàn bộ khung giờ hoạt động trong ngày này."
            else:
                note = "Các khung giờ ngoài KhungGioDaDat vẫn còn trống (xem KhungGioConTrong)."
        else:
            if not busy_slots:
                note = "Chưa có khung giờ nào được đặt trong ngày này; sân còn trống trong giờ hoạt động."
            else:
                note = (
                    "Chỉ các khung giờ trong KhungGioDaDat là đã bận; "
                    "các khung giờ khác trong ngày vẫn còn trống (hệ thống chưa lưu giờ mở/đóng cửa cố định của sân này)."
                )

    result: dict[str, Any] = {
        "MaSan": field["MaSan"],
        "TenSan": field["TenSan"],
        "TenLoaiSan": field["TenLoaiSan"],
        "TenTrangThai": field["TenTrangThai"],
        "GioBatDau": field["GioBatDau"],
        "GioKetThuc": field["GioKetThuc"],
        "NgaySuDung": day,
        "KhungGioDaDat": busy_slots,
        "GhiChu": note,
    }
    if free_slots is not None:
        result["KhungGioConTrong"] = free_slots
    return result


def get_system_bookings(
    status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve system-wide bookings for admin (e.g., pending approvals ``TT01``)."""
    safe_limit = _clamp_limit(limit)
    st = _normalize_status(status)
    d_from = _clean_text(date_from)
    d_to = _clean_text(date_to)

    conditions: list[str] = []
    params: list[Any] = []
    if st:
        if _STATUS_CODE_RE.match(st):
            conditions.append("MaTrangThai = ?")
            params.append(st.upper())
        else:
            conditions.append("vi_lower(COALESCE(TenTrangThai, '')) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(st))
    if d_from:
        conditions.append("NgaySuDung >= ?")
        params.append(d_from)
    if d_to:
        conditions.append("NgaySuDung <= ?")
        params.append(d_to)

    where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = (
        "SELECT MaPhieu, MaKhach, TenKhach, MaSan, TenSan, TenLoaiSan, "
        "NgayDat, NgaySuDung, ThoiGianBatDau, ThoiGianKetThuc, "
        "TongTien, MaTrangThai, TenTrangThai, XacNhanThanhToan "
        f"FROM v_ai_phieu_dat{where_sql} "
        "ORDER BY NgaySuDung DESC, ThoiGianBatDau DESC, MaPhieu DESC "
        "LIMIT ?"
    )
    params.append(safe_limit)
    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_system_booking_statistics(
    date_from: str | None = None,
    date_to: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve system-wide booking & revenue summary for admin."""
    d_from = _clean_text(date_from)
    d_to = _clean_text(date_to)

    conditions: list[str] = []
    params: list[Any] = []
    if d_from:
        conditions.append("NgaySuDung >= ?")
        params.append(d_from)
    if d_to:
        conditions.append("NgaySuDung <= ?")
        params.append(d_to)

    where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = (
        "SELECT "
        "COUNT(MaPhieu) AS TongSoPhieu, "
        "COALESCE(SUM(CASE WHEN MaTrangThai = 'TT01' THEN 1 ELSE 0 END), 0) AS SoPhieuChoDuyet, "
        "COALESCE(SUM(CASE WHEN MaTrangThai = 'TT02' THEN 1 ELSE 0 END), 0) AS SoPhieuDaDat, "
        "COALESCE(SUM(CASE WHEN MaTrangThai = 'TT03' THEN 1 ELSE 0 END), 0) AS SoPhieuDaHuy, "
        "COALESCE(SUM(CASE WHEN XacNhanThanhToan = 1 THEN 1 ELSE 0 END), 0) AS SoPhieuDaThanhToan, "
        "COALESCE(SUM(CASE WHEN MaTrangThai != 'TT03' THEN TongTien ELSE 0 END), 0) AS TongTienHieuLuc, "
        "COALESCE(SUM(CASE WHEN XacNhanThanhToan = 1 THEN TongTien ELSE 0 END), 0) AS TongTienDaThanhToan "
        f"FROM v_ai_phieu_dat{where_sql}"
    )
    with ai_readonly_connection(db_path) as conn:
        row = conn.execute(sql, params).fetchone()
    return _compact_dict(dict(row))


# --------------------------------------------------------------------------- #
# Owner (ChuSan) Strictly-Scoped Read-Only Queries (Always WHERE MaChuSan = ?)
# --------------------------------------------------------------------------- #
def list_owners(
    keyword: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return safe list of field owners from ``v_ai_chu_san`` (for Admin queries only)."""
    safe_limit = _clamp_limit(limit)
    kw = _clean_text(keyword)
    conditions: list[str] = []
    params: list[Any] = []
    if kw:
        pat = _like_pattern(kw)
        conditions.append(
            "(MaChuSan = ? OR vi_lower(COALESCE(TenChuSan, '')) LIKE ? ESCAPE '\\' "
            "OR vi_lower(COALESCE(Email, '')) LIKE ? ESCAPE '\\' "
            "OR COALESCE(SoDienThoai, '') LIKE ? ESCAPE '\\' "
            "OR COALESCE(MST, '') LIKE ? ESCAPE '\\')"
        )
        params.extend([kw.upper(), pat, pat, pat, pat])
    where_sql = f" WHERE {' AND '.join(conditions)}" if conditions else ""
    sql = (
        "SELECT MaChuSan, TenChuSan, SoDienThoai, Email, MST, Quyen "
        f"FROM v_ai_chu_san{where_sql} "
        "ORDER BY MaChuSan ASC "
        "LIMIT ?"
    )
    params.append(safe_limit)
    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_owner_profile(
    owner_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return safe profile of the authenticated field owner from ``v_ai_chu_san``."""
    oid = _clean_text(owner_id)
    if not oid:
        return None
    sql = (
        "SELECT MaChuSan, TenChuSan, SoDienThoai, Email, MST, Quyen "
        "FROM v_ai_chu_san "
        "WHERE MaChuSan = ? "
        "LIMIT 1"
    )
    with ai_readonly_connection(db_path) as conn:
        row = conn.execute(sql, (oid.upper(),)).fetchone()
    return _compact_dict(dict(row)) if row is not None else None


def get_owner_fields(
    owner_id: str,
    keyword: str | None = None,
    field_type: str | None = None,
    status: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return sports fields owned strictly by ``owner_id`` from ``v_ai_san_chu_san``."""
    oid = _clean_text(owner_id)
    if not oid:
        return []

    lim = _clamp_limit(limit)
    kw = _clean_text(keyword)
    ftype = _clean_text(field_type)
    st = _normalize_status(status)

    conditions: list[str] = ["MaChuSan = ?"]
    params: list[Any] = [oid.upper()]

    if kw:
        if _FIELD_CODE_RE.match(kw):
            conditions.append("MaSan = ?")
            params.append(kw.upper())
        else:
            pat = _like_pattern(kw)
            conditions.append(
                "(vi_lower(TenSan) LIKE ? ESCAPE '\\' "
                "OR vi_lower(Diachi) LIKE ? ESCAPE '\\' "
                "OR vi_lower(DanhSachDichVu) LIKE ? ESCAPE '\\')"
            )
            params.extend([pat, pat, pat])

    if ftype:
        conditions.append("vi_lower(TenLoaiSan) LIKE ? ESCAPE '\\'")
        params.append(_like_pattern(ftype))

    if st:
        if _STATUS_CODE_RE.match(st):
            conditions.append("MaTrangThai = ?")
            params.append(st.upper())
        else:
            conditions.append("vi_lower(TenTrangThai) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(st))

    sql = (
        "SELECT MaSan, TenSan, MaChuSan, TenLoaiSan, Diachi, GioBatDau, GioKetThuc, "
        "GiaTheoGio, SoLienHe, TenTrangThai, DanhSachDichVu, TomTatVeThang "
        f"FROM v_ai_san_chu_san WHERE {' AND '.join(conditions)} "
        "ORDER BY MaSan ASC LIMIT ?"
    )
    params.append(lim)

    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_owner_bookings(
    owner_id: str,
    field_id: str | None = None,
    status: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return bookings belonging strictly to fields owned by ``owner_id``."""
    oid = _clean_text(owner_id)
    if not oid:
        return []

    lim = _clamp_limit(limit)
    fid = _clean_text(field_id)
    st = _normalize_status(status)
    d_from = _clean_text(date_from)
    d_to = _clean_text(date_to)

    conditions: list[str] = ["MaChuSan = ?"]
    params: list[Any] = [oid.upper()]

    if fid:
        if _FIELD_CODE_RE.match(fid):
            conditions.append("MaSan = ?")
            params.append(fid.upper())
        else:
            conditions.append("vi_lower(TenSan) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(fid))

    if st:
        if _STATUS_CODE_RE.match(st):
            conditions.append("MaTrangThai = ?")
            params.append(st.upper())
        else:
            conditions.append("vi_lower(TenTrangThai) LIKE ? ESCAPE '\\'")
            params.append(_like_pattern(st))

    if d_from:
        conditions.append("NgaySuDung >= ?")
        params.append(d_from)
    if d_to:
        conditions.append("NgaySuDung <= ?")
        params.append(d_to)

    sql = (
        "SELECT MaPhieu, MaChuSan, MaKhach, TenKhach, SoDienThoai, MaSan, TenSan, "
        "TenLoaiSan, NgayDat, NgaySuDung, ThoiGianBatDau, ThoiGianKetThuc, "
        "TongTien, TenTrangThai, XacNhanThanhToan, TongDaThanhToan "
        f"FROM v_ai_phieu_dat_chu_san WHERE {' AND '.join(conditions)} "
        "ORDER BY NgaySuDung DESC, ThoiGianBatDau DESC LIMIT ?"
    )
    params.append(lim)

    with ai_readonly_connection(db_path) as conn:
        rows = conn.execute(sql, params).fetchall()
    return [_compact_dict(dict(r)) for r in rows]


def get_owner_booking_detail(
    owner_id: str,
    booking_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return a single booking detail ONLY if its field belongs to ``owner_id``."""
    oid = _clean_text(owner_id)
    bid = _clean_text(booking_id)
    if not oid or not bid:
        return None

    booking_sql = (
        "SELECT MaPhieu, MaChuSan, MaKhach, TenKhach, SoDienThoai, MaSan, TenSan, "
        "TenLoaiSan, NgayDat, NgaySuDung, ThoiGianBatDau, ThoiGianKetThuc, "
        "TongTien, TenTrangThai, XacNhanThanhToan, SoLanThanhToan, TongDaThanhToan, "
        "LanThanhToanCuoi, PhuongThucGanNhat "
        "FROM v_ai_phieu_dat_chu_san "
        "WHERE MaPhieu = ? AND MaChuSan = ? LIMIT 1"
    )
    payments_sql = (
        "SELECT l.MaThanhToan, l.ThoiGianThanhToan, l.PhuongThucThanhToan, "
        "l.SoTien, t.TenTrangThai "
        "FROM LichSuThanhToan l "
        "LEFT JOIN TrangThai t ON t.MaTrangThai = l.MaTrangThai "
        "WHERE l.MaPhieu = ? "
        "ORDER BY l.ThoiGianThanhToan DESC"
    )
    with ai_readonly_connection(db_path) as conn:
        row = conn.execute(booking_sql, (bid.upper(), oid.upper())).fetchone()
        if row is None:
            return None
        result = _compact_dict(dict(row))
        pay_rows = conn.execute(payments_sql, (result["MaPhieu"],)).fetchall()
    result["LichSuThanhToan"] = [_compact_dict(dict(r)) for r in pay_rows]
    return result


def get_owner_revenue_statistics(
    owner_id: str,
    date_from: str | None = None,
    date_to: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return booking & revenue statistics scoped strictly to ``owner_id`` (``WHERE MaChuSan = ?``)."""
    oid = _clean_text(owner_id)
    if not oid:
        return None

    d_from = _clean_text(date_from)
    d_to = _clean_text(date_to)
    upper_oid = oid.upper()

    conditions: list[str] = ["MaChuSan = ?"]
    params: list[Any] = [upper_oid]
    if d_from:
        conditions.append("NgaySuDung >= ?")
        params.append(d_from)
    if d_to:
        conditions.append("NgaySuDung <= ?")
        params.append(d_to)

    field_count_sql = "SELECT COUNT(MaSan) AS SoLuongSan FROM v_ai_san_chu_san WHERE MaChuSan = ?"
    stats_sql = (
        "SELECT "
        "COUNT(MaPhieu) AS TongSoPhieu, "
        "COALESCE(SUM(CASE WHEN MaTrangThai = 'TT01' THEN 1 ELSE 0 END), 0) AS SoPhieuChoDuyet, "
        "COALESCE(SUM(CASE WHEN MaTrangThai = 'TT02' THEN 1 ELSE 0 END), 0) AS SoPhieuDaDat, "
        "COALESCE(SUM(CASE WHEN MaTrangThai = 'TT03' THEN 1 ELSE 0 END), 0) AS SoPhieuDaHuy, "
        "COALESCE(SUM(CASE WHEN XacNhanThanhToan = 1 THEN 1 ELSE 0 END), 0) AS SoPhieuDaThanhToan, "
        "COALESCE(SUM(CASE WHEN MaTrangThai != 'TT03' THEN TongTien ELSE 0 END), 0) AS TongTienHieuLuc, "
        "COALESCE(SUM(CASE WHEN XacNhanThanhToan = 1 THEN TongTien ELSE 0 END), 0) AS TongTienDaThanhToan "
        f"FROM v_ai_phieu_dat_chu_san WHERE {' AND '.join(conditions)}"
    )
    with ai_readonly_connection(db_path) as conn:
        owner_row = conn.execute(
            "SELECT MaChuSan, TenChuSan FROM v_ai_chu_san WHERE MaChuSan = ? LIMIT 1",
            (upper_oid,),
        ).fetchone()
        if owner_row is None:
            return None
        field_cnt = conn.execute(field_count_sql, (upper_oid,)).fetchone()
        stats_row = conn.execute(stats_sql, params).fetchone()

    result = _compact_dict(dict(stats_row))
    result["MaChuSan"] = str(owner_row["MaChuSan"])
    result["TenChuSan"] = str(owner_row["TenChuSan"])
    result["SoLuongSan"] = int(field_cnt["SoLuongSan"]) if field_cnt is not None else 0
    return result


# --------------------------------------------------------------------------- #
# Nearest Fields Search (Haversine Distance + Service + Availability Filter)
# --------------------------------------------------------------------------- #
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance (km, rounded to 2 decimals) between two WGS84 points."""
    r_km = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return round(r_km * c, 2)


def _parse_close_hhmm(value: str | None, open_minutes: int | None = None) -> int | None:
    """Parse closing time ``HH:MM``, treating midnight ``00:00`` as ``24:00`` (1440 min)."""
    parsed = _parse_hhmm(value)
    if parsed is None:
        return None
    if parsed == 0:
        return 24 * 60
    if open_minutes is not None and parsed <= open_minutes:
        return None
    return parsed


def find_nearest_fields(
    customer_id: str | None,
    dich_vu: str | None = None,
    loai_san: str | None = None,
    ngay: str | None = None,
    gio_bat_dau: str | None = None,
    gio_ket_thuc: str | None = None,
    che_do: str = "gan_toi",
    limit: int = DEFAULT_LIMIT,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Find nearest open fields to the customer ('gan_toi') or tightest cluster ('gan_nhau').

    Filters strictly by:
    - ``MaTrangThai = 'TT05'`` (open)
    - Optional ``dich_vu`` via ``San_DichVu`` + ``DichVu``
    - Optional ``loai_san`` via ``v_ai_san.TenLoaiSan``
    - Compatible operating hours (``GioBatDau`` .. ``GioKetThuc``, treating ``00:00`` as ``24:00``)
    - No overlapping active booking in ``v_ai_lich_ban`` on ``ngay`` for ``[gio_bat_dau, gio_ket_thuc]``.
    """
    mode = str(che_do or "gan_toi").strip().lower()
    if mode not in {"gan_toi", "gan_nhau"}:
        mode = "gan_toi"
    cid = _clean_text(customer_id)
    if not cid and mode != "gan_nhau":
        raise ValueError("Yêu cầu mã khách hàng đã đăng nhập để tìm sân gần nhất.")

    safe_limit = _clamp_limit(limit, default=DEFAULT_LIMIT, maximum=MAX_LIMIT)
    now_vn = datetime.now(_VN_TZ)
    target_date = _clean_text(ngay) or now_vn.date().isoformat()

    raw_start = _clean_text(gio_bat_dau)
    raw_end = _clean_text(gio_ket_thuc)

    if raw_start is None and raw_end is None:
        start_m = now_vn.hour * 60 + now_vn.minute
        end_m = min(24 * 60, start_m + 60)
        if end_m <= start_m:
            start_m = max(0, 23 * 60)
            end_m = 24 * 60
    elif raw_start is not None and raw_end is None:
        parsed_start = _parse_hhmm(raw_start)
        if parsed_start is None:
            raise ValueError("Tham số 'gio_bat_dau' phải có định dạng HH:MM hợp lệ.")
        start_m = parsed_start
        end_m = min(24 * 60, start_m + 60)
        if end_m <= start_m:
            raise ValueError("Khung giờ kết thúc phải sau giờ bắt đầu.")
    elif raw_start is None and raw_end is not None:
        parsed_end = _parse_close_hhmm(raw_end)
        if parsed_end is None:
            raise ValueError("Tham số 'gio_ket_thuc' phải có định dạng HH:MM hợp lệ.")
        end_m = parsed_end
        start_m = max(0, end_m - 60)
        if end_m <= start_m:
            raise ValueError("Khung giờ kết thúc phải sau giờ bắt đầu.")
    else:
        parsed_start = _parse_hhmm(raw_start)
        parsed_end = _parse_close_hhmm(raw_end, open_minutes=parsed_start)
        if parsed_start is None or parsed_end is None or parsed_end <= parsed_start:
            raise ValueError("Khung giờ bắt đầu/kết thúc (HH:MM) không hợp lệ.")
        start_m = parsed_start
        end_m = parsed_end

    dv_clean = _clean_text(dich_vu)
    ls_clean = normalize_field_type(loai_san)

    conditions: list[str] = [
        "s.MaTrangThai = 'TT05'",
        "s.ViDo IS NOT NULL",
        "s.KinhDo IS NOT NULL",
    ]
    params: list[Any] = []

    if ls_clean:
        conditions.append("vi_lower(COALESCE(s.TenLoaiSan, '')) LIKE ? ESCAPE '\\'")
        params.append(_like_pattern(ls_clean))

    if dv_clean:
        conditions.append(
            "EXISTS ("
            "SELECT 1 FROM San_DichVu sd "
            "JOIN DichVu dv ON dv.MaDV = sd.MaDV "
            "WHERE sd.MaSan = s.MaSan "
            "AND vi_lower(COALESCE(dv.TenDV, '')) LIKE ? ESCAPE '\\'"
            ")"
        )
        params.append(_like_pattern(dv_clean))

    fields_sql = (
        "SELECT s.MaSan, s.TenSan, s.TenLoaiSan, s.Diachi, s.ViDo, s.KinhDo, "
        "s.GioBatDau, s.GioKetThuc, s.GiaTheoGio, s.SoLienHe, s.TenTrangThai, "
        "s.DanhSachDichVu "
        f"FROM v_ai_san s WHERE {' AND '.join(conditions)}"
    )

    cust_lat: float | None = None
    cust_lon: float | None = None
    with ai_readonly_connection(db_path) as conn:
        if cid:
            cust_row = conn.execute(
                "SELECT MaKhach, TenKhach, Diachi, ViDo, KinhDo "
                "FROM v_ai_khach_hang WHERE MaKhach = ? LIMIT 1",
                (cid.upper(),),
            ).fetchone()
            if cust_row is None:
                raise ValueError("Không tìm thấy hồ sơ khách hàng đang đăng nhập.")
            if cust_row["ViDo"] is None or cust_row["KinhDo"] is None:
                raise ValueError("Tài khoản khách hàng hiện chưa có tọa độ địa chỉ để tính khoảng cách.")

            cust_lat = float(cust_row["ViDo"])
            cust_lon = float(cust_row["KinhDo"])

        candidate_rows = conn.execute(fields_sql, params).fetchall()
        if not candidate_rows:
            return []

        candidate_ids = [str(r["MaSan"]) for r in candidate_rows]
        placeholders = ", ".join("?" for _ in candidate_ids)
        busy_sql = (
            "SELECT MaSan, ThoiGianBatDau, ThoiGianKetThuc "
            "FROM v_ai_lich_ban "
            f"WHERE NgaySuDung = ? AND MaSan IN ({placeholders})"
        )
        busy_by_field: dict[str, list[tuple[int, int]]] = {fid: [] for fid in candidate_ids}
        for b_row in conn.execute(busy_sql, [target_date, *candidate_ids]).fetchall():
            b_start = _parse_hhmm(b_row["ThoiGianBatDau"])
            b_end = _parse_close_hhmm(b_row["ThoiGianKetThuc"], open_minutes=b_start)
            if b_start is not None and b_end is not None and b_end > b_start:
                busy_by_field[str(b_row["MaSan"])].append((b_start, b_end))

    window_label = f"{_fmt_hhmm(start_m)}-{_fmt_hhmm(end_m)}"
    eligible: list[dict[str, Any]] = []

    for row in candidate_rows:
        item = _compact_dict(dict(row))
        open_m = _parse_hhmm(item.get("GioBatDau"))
        close_m = _parse_close_hhmm(item.get("GioKetThuc"), open_minutes=open_m)
        if open_m is not None and close_m is not None:
            if start_m < open_m or end_m > close_m:
                continue

        # Exclude if any active booking overlaps [start_m, end_m)
        has_overlap = any(
            b_start < end_m and b_end > start_m
            for b_start, b_end in busy_by_field.get(item["MaSan"], ())
        )
        if has_overlap:
            continue
        eligible.append(item)

    if not eligible:
        return []

    if mode == "gan_nhau":
        # Find the tightest cluster of `safe_limit` fields using pairwise Haversine distance
        best_score: tuple[float, float, str] | None = None
        best_cluster: list[tuple[float, dict[str, Any]]] = []
        best_anchor_name = ""
        for anchor in eligible:
            a_lat, a_lon = float(anchor["ViDo"]), float(anchor["KinhDo"])
            dists = [
                (
                    haversine_km(a_lat, a_lon, float(f["ViDo"]), float(f["KinhDo"])),
                    f,
                )
                for f in eligible
            ]
            dists.sort(key=lambda pair: (pair[0], pair[1]["MaSan"]))
            group = dists[:safe_limit]
            max_d = group[-1][0]
            sum_d = sum(pair[0] for pair in group)
            score = (max_d, sum_d, anchor["MaSan"])
            if best_score is None or score < best_score:
                best_score = score
                best_cluster = group
                best_anchor_name = str(anchor["TenSan"])

        results: list[dict[str, Any]] = []
        for idx, (dist_km, item) in enumerate(best_cluster):
            if idx == 0:
                dist_label = "Sân tâm cụm (0 km)"
            elif dist_km == 0.0:
                dist_label = "Cùng khu vực (< 1 km)"
            else:
                dist_label = f"{dist_km:.2f} km từ sân tâm"
            row_out: dict[str, Any] = {
                "MaSan": item["MaSan"],
                "TenSan": item["TenSan"],
                "TenLoaiSan": item["TenLoaiSan"],
                "Diachi": item.get("Diachi") or item.get("DiaChi"),
                "GioBatDau": item["GioBatDau"],
                "GioKetThuc": item["GioKetThuc"],
                "GiaTheoGio": item["GiaTheoGio"],
                "SoLienHe": item["SoLienHe"],
                "DanhSachDichVu": item["DanhSachDichVu"],
                "KhoangCachKm": dist_km,
                "KhoangCach": dist_label,
                "SanTamCum": best_anchor_name,
                "NgayKiemTra": target_date,
                "KhungGioKiemTra": window_label,
            }
            if cust_lat is not None and cust_lon is not None:
                cust_dist_km = haversine_km(
                    cust_lat, cust_lon, float(item["ViDo"]), float(item["KinhDo"])
                )
                row_out["KhoangCachTuKhachKm"] = cust_dist_km
                row_out["KhoangCachTuKhach"] = (
                    "Cùng khu vực (< 1 km)"
                    if cust_dist_km == 0.0
                    else f"{cust_dist_km:.2f} km"
                )
            results.append(row_out)
        return results

    ranked: list[tuple[float, str, dict[str, Any]]] = []
    for item in eligible:
        dist_km = haversine_km(cust_lat, cust_lon, float(item["ViDo"]), float(item["KinhDo"]))
        dist_label = "Cùng khu vực (< 1 km)" if dist_km == 0.0 else f"{dist_km:.2f} km"
        ranked.append(
            (
                dist_km,
                item["MaSan"],
                {
                    "MaSan": item["MaSan"],
                    "TenSan": item["TenSan"],
                    "TenLoaiSan": item["TenLoaiSan"],
                    "Diachi": item.get("Diachi") or item.get("DiaChi"),
                    "GioBatDau": item["GioBatDau"],
                    "GioKetThuc": item["GioKetThuc"],
                    "GiaTheoGio": item["GiaTheoGio"],
                    "SoLienHe": item["SoLienHe"],
                    "DanhSachDichVu": item["DanhSachDichVu"],
                    "KhoangCachKm": dist_km,
                    "KhoangCach": dist_label,
                    "NgayKiemTra": target_date,
                    "KhungGioKiemTra": window_label,
                },
            )
        )

    ranked.sort(key=lambda entry: (entry[0], entry[1]))
    return [entry[2] for entry in ranked[:safe_limit]]
