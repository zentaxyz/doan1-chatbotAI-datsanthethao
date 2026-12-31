"""Format read-only SQL tool JSON outputs into clean GitHub Markdown & structured tables."""

from __future__ import annotations

import json
from typing import Any

from tabulate import tabulate


def _fmt_name_code(name: Any, code: Any) -> str | None:
    n = str(name or "").strip()
    c = str(code or "").strip()
    if n and c:
        return f"{n} ({c})"
    return n or c or None


def _escape_cell(value: Any) -> str:
    if value is None:
        return "—"
    text = str(value).replace("\r\n", " ").replace("\n", " ").replace("|", r"\|").strip()
    return text if text else "—"


def _fmt_money(value: Any) -> str:
    if value is None or value == "":
        return "—"
    try:
        amount = float(value)
    except (TypeError, ValueError):
        return _escape_cell(value)
    if amount.is_integer():
        return f"{int(amount):,}".replace(",", ".") + " đ"
    return f"{amount:,.0f}".replace(",", ".") + " đ"


def _fmt_time_range(start: Any, end: Any) -> str:
    s = str(start or "").strip()
    e = str(end or "").strip()
    if s and e:
        return f"{s} – {e}"
    return s or e or "—"


def _fmt_payment_flag(value: Any) -> str:
    if value in (1, True, "1"):
        return "Đã thanh toán"
    if value in (0, False, "0"):
        return "Chưa thanh toán"
    return _escape_cell(value)


def _build_table(
    title: str,
    columns: list[str],
    rows: list[list[str]],
    *,
    drop_empty_cols: bool = True,
) -> dict[str, Any] | None:
    if not columns or not rows:
        return None

    clean_cols = list(columns)
    clean_rows = [[_escape_cell(c) for c in row] for row in rows]

    if drop_empty_cols and len(clean_cols) > 2:
        keep_indices = [
            idx
            for idx in range(len(clean_cols))
            if any(row[idx] != "—" for row in clean_rows)
        ]
        if keep_indices:
            clean_cols = [clean_cols[i] for i in keep_indices]
            clean_rows = [[row[i] for i in keep_indices] for row in clean_rows]

    md = tabulate(clean_rows, headers=clean_cols, tablefmt="github")
    return {
        "title": title,
        "columns": clean_cols,
        "rows": clean_rows,
        "markdown": md,
    }


def _format_fields_table(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    columns = ["Mã sân", "Tên sân", "Loại sân", "Giờ hoạt động", "Giá/giờ", "Địa chỉ", "Trạng thái"]
    rows = [
        [
            item.get("MaSan"),
            item.get("TenSan"),
            item.get("TenLoaiSan"),
            _fmt_time_range(item.get("GioBatDau"), item.get("GioKetThuc")),
            _fmt_money(item.get("GiaTheoGio")),
            item.get("Diachi"),
            item.get("TenTrangThai"),
        ]
        for item in items
    ]
    return _build_table("Danh sách sân thể thao", columns, rows)


def _format_field_types_table(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    columns = ["Mã loại", "Loại sân", "Số lượng sân"]
    rows = [
        [item.get("MaLoaiSan"), item.get("TenLoaiSan"), item.get("SoLuongSan")]
        for item in items
    ]
    return _build_table("Danh mục loại sân", columns, rows, drop_empty_cols=False)


def _format_passes_table(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    columns = ["Mã vé", "Sân", "Tên vé", "Giá vé", "Số buổi", "Khung giờ", "Ghi chú"]
    rows = [
        [
            item.get("MaVe"),
            item.get("TenSan") or item.get("MaSan"),
            item.get("TenVe"),
            _fmt_money(item.get("GiaVe")),
            item.get("SoBuoi"),
            item.get("KhungGio"),
            item.get("GhiChu"),
        ]
        for item in items
    ]
    return _build_table("Bảng giá vé tháng", columns, rows)


def _format_events_table(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    columns = ["Mã sân", "Sân", "Tên sự kiện", "Bắt đầu", "Kết thúc", "Nội dung"]
    rows = [
        [
            item.get("MaSan"),
            item.get("TenSan") or item.get("PhamVi"),
            item.get("TenSuKien"),
            item.get("NgayBatDau"),
            item.get("NgayKetThuc"),
            item.get("Noidung"),
        ]
        for item in items
    ]
    return _build_table("Sự kiện sắp tới", columns, rows)


def _format_bookings_history(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    distinct_customers = {
        str(i.get("MaKhach") or "").strip() for i in items if i.get("MaKhach")
    }
    show_customer = len(distinct_customers) > 1
    columns = ["Mã phiếu"]
    if show_customer:
        columns.append("Khách hàng")
    columns.extend(["Sân", "Loại sân", "Ngày dùng", "Khung giờ", "Tổng tiền", "Trạng thái", "Thanh toán"])

    rows: list[list[Any]] = []
    for item in items:
        field_label = item.get("TenSan") or item.get("MaSan")
        if item.get("TenSan") and item.get("MaSan"):
            field_label = f"{item['TenSan']} ({item['MaSan']})"
        row: list[Any] = [item.get("MaPhieu")]
        if show_customer:
            cust_label = item.get("TenKhach") or item.get("MaKhach")
            if item.get("TenKhach") and item.get("MaKhach"):
                cust_label = f"{item['TenKhach']} ({item['MaKhach']})"
            row.append(cust_label)
        row.extend(
            [
                field_label,
                item.get("TenLoaiSan"),
                item.get("NgaySuDung"),
                _fmt_time_range(item.get("ThoiGianBatDau"), item.get("ThoiGianKetThuc")),
                _fmt_money(item.get("TongTien")),
                item.get("TenTrangThai"),
                _fmt_payment_flag(item.get("XacNhanThanhToan")),
            ]
        )
        rows.append(row)
    return _build_table("Danh sách phiếu đặt sân", columns, rows)


def _format_booking_detail(item: dict[str, Any]) -> list[dict[str, Any]]:
    tables: list[dict[str, Any]] = []
    field_map = [
        ("Mã phiếu", item.get("MaPhieu")),
        ("Khách hàng", _fmt_name_code(item.get("TenKhach"), item.get("MaKhach"))),
        ("Sân", _fmt_name_code(item.get("TenSan"), item.get("MaSan"))),
        ("Loại sân", item.get("TenLoaiSan")),
        ("Ngày đặt", item.get("NgayDat")),
        ("Ngày sử dụng", item.get("NgaySuDung")),
        ("Khung giờ", _fmt_time_range(item.get("ThoiGianBatDau"), item.get("ThoiGianKetThuc"))),
        ("Tổng tiền", _fmt_money(item.get("TongTien"))),
        ("Đã thanh toán", _fmt_money(item.get("TongDaThanhToan")) if item.get("TongDaThanhToan") is not None else None),
        ("Trạng thái", item.get("TenTrangThai")),
        ("Xác nhận thanh toán", _fmt_payment_flag(item.get("XacNhanThanhToan"))),
    ]
    rows = [[label, val] for label, val in field_map if val not in (None, "", "—")]
    detail_tbl = _build_table(
        f"Chi tiết phiếu {item.get('MaPhieu', '')}".strip(),
        ["Thông tin", "Chi tiết"],
        rows,
        drop_empty_cols=False,
    )
    if detail_tbl:
        tables.append(detail_tbl)

    payments = item.get("LichSuThanhToan")
    if isinstance(payments, list) and payments:
        pay_rows = [
            [
                p.get("MaThanhToan"),
                p.get("ThoiGianThanhToan"),
                p.get("PhuongThucThanhToan"),
                _fmt_money(p.get("SoTien")),
                p.get("TenTrangThai"),
            ]
            for p in payments
            if isinstance(p, dict)
        ]
        pay_tbl = _build_table(
            "Lịch sử thanh toán",
            ["Mã GD", "Thời gian", "Phương thức", "Số tiền", "Trạng thái"],
            pay_rows,
        )
        if pay_tbl:
            tables.append(pay_tbl)
    return tables


def _format_availability(item: dict[str, Any]) -> dict[str, Any] | None:
    busy = item.get("KhungGioDaDat")
    if not isinstance(busy, list) or not busy:
        return None
    title = f"Khung giờ đã đặt — {item.get('TenSan') or item.get('MaSan', '')} ({item.get('NgaySuDung', '')})"
    rows = [
        [
            _fmt_time_range(slot.get("ThoiGianBatDau"), slot.get("ThoiGianKetThuc")),
            slot.get("TenTrangThai") or slot.get("MaTrangThai"),
        ]
        for slot in busy
        if isinstance(slot, dict)
    ]
    return _build_table(title, ["Khung giờ bận", "Trạng thái"], rows, drop_empty_cols=False)


def _format_stats(item: dict[str, Any]) -> dict[str, Any] | None:
    stat_labels = [
        ("Chủ sân", _fmt_name_code(item.get("TenChuSan"), item.get("MaChuSan")) if item.get("MaChuSan") else None),
        ("Khách hàng", _fmt_name_code(item.get("TenKhach"), item.get("MaKhach")) if item.get("MaKhach") else None),
        ("Số lượng sân quản lý", item.get("SoLuongSan")),
        ("Tổng số phiếu", item.get("TongSoPhieu")),
        ("Phiếu chờ duyệt", item.get("SoPhieuChoDuyet")),
        ("Phiếu đã đặt", item.get("SoPhieuDaDat")),
        ("Phiếu đã hủy", item.get("SoPhieuDaHuy")),
        ("Phiếu đã thanh toán", item.get("SoPhieuDaThanhToan")),
        ("Tổng doanh thu / tiền hiệu lực", _fmt_money(item.get("TongTienHieuLuc")) if item.get("TongTienHieuLuc") is not None else None),
        ("Tổng tiền đã thanh toán", _fmt_money(item.get("TongTienDaThanhToan")) if item.get("TongTienDaThanhToan") is not None else None),
    ]
    rows = [[label, val] for label, val in stat_labels if val is not None]
    if item.get("MaChuSan"):
        title = f"Thống kê doanh thu chủ sân {item['MaChuSan']}"
    elif item.get("MaKhach"):
        title = "Thống kê đặt sân cá nhân"
    else:
        title = "Thống kê đặt sân toàn hệ thống"
    return _build_table(title, ["Chỉ tiêu", "Giá trị"], rows, drop_empty_cols=False)


def _format_owner_profile(data: Any) -> dict[str, Any] | None:
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
        if not items:
            return None
        columns = ["Mã chủ sân", "Họ tên", "Số điện thoại", "Email", "Mã số thuế (MST)", "Quyền"]
        rows = [
            [
                item.get("MaChuSan"),
                item.get("TenChuSan"),
                item.get("SoDienThoai"),
                item.get("Email"),
                item.get("MST"),
                item.get("Quyen"),
            ]
            for item in items
        ]
        return _build_table("Danh sách chủ sân", columns, rows)
    if not isinstance(data, dict) or not data:
        return None
    fields = [
        ("Mã chủ sân", data.get("MaChuSan")),
        ("Họ tên", data.get("TenChuSan")),
        ("Số điện thoại", data.get("SoDienThoai")),
        ("Email", data.get("Email")),
        ("Mã số thuế (MST)", data.get("MST")),
        ("Quyền", data.get("Quyen")),
    ]
    rows = [[label, val] for label, val in fields if val not in (None, "")]
    return _build_table("Hồ sơ chủ sân", ["Thông tin", "Chi tiết"], rows, drop_empty_cols=False)


def _format_customers_table(data: Any) -> dict[str, Any] | None:
    items = [data] if isinstance(data, dict) else (data if isinstance(data, list) else [])
    if not items:
        return None
    columns = ["Mã KH", "Họ tên", "Số điện thoại", "Email", "Giới tính", "Ngày sinh", "Địa chỉ"]
    rows = [
        [
            item.get("MaKhach"),
            item.get("TenKhach"),
            item.get("SoDienThoai"),
            item.get("Email"),
            item.get("GioiTinh"),
            item.get("NgaySinh"),
            item.get("Diachi"),
        ]
        for item in items
        if isinstance(item, dict)
    ]
    title = "Hồ sơ khách hàng" if len(rows) == 1 else "Danh sách khách hàng"
    return _build_table(title, columns, rows)


def _format_nearest_fields_table(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not items:
        return None
    columns = ["Tên sân", "Địa chỉ", "Giờ mở cửa", "Giá/giờ", "Khoảng cách"]
    rows = [
        [
            item.get("TenSan"),
            item.get("Diachi"),
            _fmt_time_range(item.get("GioBatDau"), item.get("GioKetThuc")),
            _fmt_money(item.get("GiaTheoGio")),
            item.get("KhoangCach"),
        ]
        for item in items
        if isinstance(item, dict)
    ]
    return _build_table("Sân thể thao gần bạn nhất", columns, rows, drop_empty_cols=False)


def format_sql_tool_tables(
    tool_name: str,
    tool_args: dict[str, Any] | None,
    raw_tool_output: str,
) -> list[dict[str, Any]]:
    """Parse a SQL tool JSON string and return formatted table dicts (with GitHub Markdown)."""
    if tool_name not in {
        "search_fields",
        "get_bookings",
        "search_customer",
        "get_owner_info",
        "tim_san_gan_nhat",
    }:
        return []
    try:
        payload = json.loads(raw_tool_output)
    except (TypeError, ValueError):
        return []

    if not isinstance(payload, dict) or not payload.get("ok"):
        return []

    data = payload.get("data")
    if not data:
        return []

    args = tool_args if isinstance(tool_args, dict) else {}

    if tool_name == "search_fields":
        mode = str(args.get("mode") or "fields").strip().lower()
        if not isinstance(data, list):
            return []
        if mode == "field_types":
            tbl = _format_field_types_table(data)
        elif mode == "passes":
            tbl = _format_passes_table(data)
        elif mode == "events":
            tbl = _format_events_table(data)
        else:
            # Skip table when user asked specifically for a single field's long-text rules
            if len(data) == 1 and args.get("include_rules"):
                return []
            tbl = _format_fields_table(data)
        return [tbl] if tbl else []

    if tool_name == "get_bookings":
        action = str(args.get("action") or "").strip().lower()
        if action == "history" and isinstance(data, list):
            tbl = _format_bookings_history(data)
            return [tbl] if tbl else []
        if action == "detail" and isinstance(data, dict):
            return _format_booking_detail(data)
        if action == "availability" and isinstance(data, dict):
            tbl = _format_availability(data)
            return [tbl] if tbl else []
        if action == "stats" and isinstance(data, dict):
            tbl = _format_stats(data)
            return [tbl] if tbl else []
        return []

    if tool_name == "search_customer":
        tbl = _format_customers_table(data)
        return [tbl] if tbl else []

    if tool_name == "tim_san_gan_nhat":
        if not isinstance(data, list):
            return []
        tbl = _format_nearest_fields_table(data)
        return [tbl] if tbl else []

    if tool_name == "get_owner_info":
        action = str(args.get("action") or "").strip().lower()
        if action == "profile" and isinstance(data, (dict, list)):
            tbl = _format_owner_profile(data)
            return [tbl] if tbl else []
        if action == "fields" and isinstance(data, list):
            tbl = _format_fields_table(data)
            if tbl:
                tbl["title"] = "Danh sách sân của chủ sân"
            return [tbl] if tbl else []
        if action == "bookings" and isinstance(data, list):
            tbl = _format_bookings_history(data)
            if tbl:
                tbl["title"] = "Lịch đặt sân thuộc quản lý chủ sân"
            return [tbl] if tbl else []
        if action == "detail" and isinstance(data, dict):
            return _format_booking_detail(data)
        if action == "stats" and isinstance(data, dict):
            tbl = _format_stats(data)
            return [tbl] if tbl else []
        return []

    return []
