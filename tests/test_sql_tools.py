"""Comprehensive pytest suite for SQL Tools, RBAC, LLM input normalization, and SQLite security.

Uses an isolated temporary SQLite database in ``tmp_path`` initialized with
``database.init_ai_schema(tmp_db)`` so ``database/quanlydatsan.db`` is never modified.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

import database
from tools.tool_definitions import TOOLS
from tools.tool_executor import SOURCES_DELIMITER, TOOL_REGISTRY, execute_tool

BASE_SCHEMA_SQL = """
CREATE TABLE Admin (
    MaAdmin TEXT PRIMARY KEY NOT NULL,
    Matkhau TEXT NOT NULL,
    Quyen TEXT NOT NULL
);
CREATE TABLE ChuSan (
    MaChuSan TEXT PRIMARY KEY NOT NULL,
    TenChuSan TEXT NOT NULL,
    SoDienThoai TEXT NOT NULL,
    Email TEXT NOT NULL,
    MST TEXT,
    MatKhau TEXT NOT NULL,
    Quyen TEXT NOT NULL
);
CREATE TABLE DichVu (
    MaDV TEXT PRIMARY KEY,
    TenDV TEXT NOT NULL
);
CREATE TABLE LoaiSan (
    MaLoaiSan INTEGER PRIMARY KEY NOT NULL,
    TenLoaiSan TEXT NOT NULL
);
CREATE TABLE TrangThai (
    MaTrangThai TEXT PRIMARY KEY NOT NULL,
    TenTrangThai TEXT NOT NULL
);
CREATE TABLE San (
    MaSan TEXT PRIMARY KEY NOT NULL,
    TenSan TEXT NOT NULL,
    MaChuSan TEXT NOT NULL,
    MaLoaiSan INTEGER NOT NULL,
    Diachi TEXT,
    GioBatDau TEXT,
    GioKetThuc TEXT,
    GiaTheoGio INTEGER,
    SoLienHe TEXT,
    MaTrangThai TEXT,
    FOREIGN KEY (MaChuSan) REFERENCES ChuSan(MaChuSan),
    FOREIGN KEY (MaLoaiSan) REFERENCES LoaiSan(MaLoaiSan),
    FOREIGN KEY (MaTrangThai) REFERENCES TrangThai(MaTrangThai)
);
CREATE TABLE San_DichVu (
    MaSan TEXT NOT NULL,
    MaDV TEXT NOT NULL,
    PRIMARY KEY (MaSan, MaDV),
    FOREIGN KEY (MaSan) REFERENCES San(MaSan) ON DELETE CASCADE,
    FOREIGN KEY (MaDV) REFERENCES DichVu(MaDV)
);
CREATE TABLE DieuKhoanSan (
    MaSan TEXT PRIMARY KEY,
    NoiDung TEXT NOT NULL,
    FOREIGN KEY (MaSan) REFERENCES San(MaSan) ON DELETE CASCADE
);
CREATE TABLE VeThang (
    MaVe TEXT PRIMARY KEY,
    MaSan TEXT NOT NULL,
    TenVe TEXT NOT NULL,
    GiaVe INTEGER NOT NULL,
    SoBuoi INTEGER,
    KhungGio TEXT,
    GhiChu TEXT,
    FOREIGN KEY (MaSan) REFERENCES San(MaSan) ON DELETE CASCADE
);
CREATE TABLE SuKien (
    MaSan TEXT,
    NgayBatDau TEXT NOT NULL,
    NgayKetThuc TEXT,
    TenSuKien TEXT PRIMARY KEY NOT NULL,
    Noidung TEXT,
    FOREIGN KEY (MaSan) REFERENCES San(MaSan)
);
CREATE TABLE KhachHang (
    MaKhach TEXT PRIMARY KEY NOT NULL,
    TenKhach TEXT NOT NULL,
    SoDienThoai TEXT NOT NULL,
    Email TEXT NOT NULL,
    MatKhau TEXT NOT NULL,
    GioiTinh TEXT,
    NgaySinh TEXT,
    Diachi TEXT
);
CREATE TABLE PhieuDatSan (
    MaPhieu TEXT PRIMARY KEY NOT NULL,
    MaKhach TEXT NOT NULL,
    MaSan TEXT NOT NULL,
    NgayDat TEXT NOT NULL,
    NgaySuDung TEXT NOT NULL,
    ThoiGianBatDau TEXT NOT NULL,
    ThoiGianKetThuc TEXT NOT NULL,
    TongTien NUMERIC NOT NULL CHECK (TongTien >= 0),
    MaTrangThai TEXT NOT NULL,
    XacNhanThanhToan INTEGER NOT NULL CHECK (XacNhanThanhToan IN (0, 1)),
    CHECK (ThoiGianKetThuc > ThoiGianBatDau),
    FOREIGN KEY (MaKhach) REFERENCES KhachHang(MaKhach),
    FOREIGN KEY (MaSan) REFERENCES San(MaSan),
    FOREIGN KEY (MaTrangThai) REFERENCES TrangThai(MaTrangThai)
);
CREATE TABLE LichSuThanhToan (
    MaThanhToan TEXT PRIMARY KEY NOT NULL,
    MaPhieu TEXT NOT NULL,
    ThoiGianThanhToan TEXT NOT NULL,
    PhuongThucThanhToan TEXT NOT NULL,
    SoTien NUMERIC NOT NULL CHECK (SoTien >= 0),
    MaTrangThai TEXT,
    FOREIGN KEY (MaPhieu) REFERENCES PhieuDatSan(MaPhieu),
    FOREIGN KEY (MaTrangThai) REFERENCES TrangThai(MaTrangThai)
);
"""


@pytest.fixture
def tmp_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_quanlydatsan.db"
    conn = sqlite3.connect(db_file)
    try:
        conn.executescript(BASE_SCHEMA_SQL)
        conn.execute(
            "INSERT INTO Admin VALUES ('Admin1', '55555', 'Admin')"
        )
        conn.executemany(
            "INSERT INTO ChuSan VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                ("MCS01", "Trần Minh Anh", "0985123476", "minhanh@owner.vn", "038572914603", "super_secret_owner_pw", "CHUSAN"),
                ("MCS02", "Lê Thành Đạt", "0976248135", "thanhdat@owner.vn", "079314628501", "super_secret_owner_pw_2", "CHUSAN"),
            ],
        )
        conn.executemany(
            "INSERT INTO TrangThai VALUES (?, ?)",
            [
                ("TT01", "Chờ duyệt"),
                ("TT02", "Đã đặt"),
                ("TT03", "Hủy"),
                ("TT04", "Đã thanh toán"),
                ("TT05", "Đang mở"),
                ("TT06", "Đã Đóng "),
            ],
        )
        conn.executemany(
            "INSERT INTO LoaiSan VALUES (?, ?)",
            [(1, "Sân bóng đá"), (2, "Sân cầu lông"), (3, "Sân pickleball")],
        )
        conn.executemany(
            "INSERT INTO DichVu VALUES (?, ?)",
            [
                ("DV1", "Bán đồ uống"),
                ("DV2", "Cho thuê vợt"),
                ("DV3", "Gửi xe miễn phí"),
            ],
        )
        conn.executemany(
            "INSERT INTO San VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "SB01",
                    "Sân bóng Triều Khúc",
                    "MCS01",
                    1,
                    "Phố Triều Khúc, Thanh Trì, Hà Nội",
                    "06:00",
                    "22:00",
                    250000,
                    "0901111111",
                    "TT05",
                ),
                (
                    "SB02",
                    "Sân cầu lông Đống Đa",
                    "MCS02",
                    2,
                    "Ngõ 95 Chùa Bộc, Đống Đa, Hà Nội",
                    "05:30",
                    "23:00",
                    120000,
                    "0902222222",
                    "TT05",
                ),
                (
                    "SB03",
                    "Sân pickleball Đại Mỗ",
                    "MCS01",
                    3,
                    "Đại Mỗ, Nam Từ Liêm, Hà Nội",
                    "06:00",
                    "21:00",
                    180000,
                    "0903333333",
                    "TT06",
                ),
            ],
        )
        # Add 10 extra fields to test MAX_LIMIT clamping
        conn.executemany(
            "INSERT INTO San VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    f"SB{i:02d}",
                    f"Sân phụ {i}",
                    "MCS02",
                    1,
                    "Hà Nội",
                    "06:00",
                    "22:00",
                    150000,
                    "0909999999",
                    "TT05",
                )
                for i in range(4, 15)
            ],
        )
        conn.executemany(
            "INSERT INTO San_DichVu VALUES (?, ?)",
            [("SB01", "DV1"), ("SB01", "DV3"), ("SB02", "DV1"), ("SB02", "DV2")],
        )
        conn.executemany(
            "INSERT INTO VeThang VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "VT01",
                    "SB01",
                    "Vé tháng 8 buổi",
                    1600000,
                    8,
                    "Thứ 2 - Thứ 6, 6h-16h",
                    "Không chuyển nhượng",
                ),
                (
                    "VT02",
                    "SB02",
                    "Vé tháng cầu lông",
                    900000,
                    10,
                    "Cả tuần, 6h-17h",
                    None,
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO DieuKhoanSan VALUES (?, ?)",
            [
                ("SB01", "- Không đi giày đinh sắt.\n- Đến đúng giờ."),
                ("SB02", "- Bắt buộc mang giày đế cao su không để lại vệt."),
            ],
        )
        conn.executemany(
            "INSERT INTO SuKien VALUES (?, ?, ?, ?, ?)",
            [
                (
                    "SB01",
                    "2026-11-15",
                    "2026-11-20",
                    "Giải bóng đá Triều Khúc mở rộng",
                    "Giảm 10% phí thuê sân",
                ),
                (None, "01-01", None, "Tết Dương lịch", "Nghỉ lễ toàn hệ thống"),
            ],
        )
        conn.executemany(
            "INSERT INTO KhachHang VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "KH001",
                    "Nguyễn Văn An",
                    "0912345678",
                    "an@example.com",
                    "pw_hash_an_secret",
                    "Nam",
                    "2000-05-20",
                    "Đống Đa, Hà Nội",
                ),
                (
                    "KH002",
                    "Trần Thị Bình",
                    "0987654321",
                    "binh@example.com",
                    "pw_hash_binh_secret",
                    "Nữ",
                    "1999-08-15",
                    "Cầu Giấy, Hà Nội",
                ),
                (
                    "KH003",
                    "Lê Hoàng Cường",
                    "0933333333",
                    "cuong@example.com",
                    "pw_hash_cuong_secret",
                    "Nam",
                    "2001-01-10",
                    "Thanh Xuân, Hà Nội",
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO PhieuDatSan VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    "PD001",
                    "KH001",
                    "SB01",
                    "2026-10-20",
                    "2026-10-22",
                    "07:00:00",
                    "09:00:00",
                    500000,
                    "TT02",
                    1,
                ),
                (
                    "PD002",
                    "KH002",
                    "SB02",
                    "2026-10-21",
                    "2026-10-23",
                    "18:00:00",
                    "20:00:00",
                    240000,
                    "TT01",
                    0,
                ),
                (
                    "PD003",
                    "KH001",
                    "SB02",
                    "2026-10-22",
                    "2026-10-25",
                    "19:00:00",
                    "21:00:00",
                    240000,
                    "TT03",
                    0,
                ),
                (
                    "PD004",
                    "KH001",
                    "SB01",
                    "2026-10-24",
                    "2026-10-28",
                    "17:00:00",
                    "19:00:00",
                    500000,
                    "TT01",
                    0,
                ),
            ],
        )
        conn.executemany(
            "INSERT INTO LichSuThanhToan VALUES (?, ?, ?, ?, ?, ?)",
            [
                (
                    "TT_01",
                    "PD001",
                    "2026-10-20T10:15:00",
                    "Chuyển khoản",
                    500000,
                    "TT04",
                ),
                ("TT_02", "PD002", "2026-10-21T09:00:00", "Tiền mặt", 100000, "TT01"),
            ],
        )
        conn.commit()
    finally:
        conn.close()

    database.init_ai_schema(db_file)
    return db_file


def _call(name: str, args=None, auth=None, db_path: Path | None = None) -> dict:
    raw = execute_tool(name, args, auth_context=auth, db_path=db_path)
    assert SOURCES_DELIMITER not in raw
    assert "MatKhau" not in raw
    assert "super_secret_owner_pw" not in raw
    assert "pw_hash_" not in raw
    return json.loads(raw)


# --------------------------------------------------------------------------- #
# 1. Tool Definitions & Schema Compliance
# --------------------------------------------------------------------------- #
def test_tool_definitions_max_four_and_no_auth_params():
    assert len(TOOLS) == 6
    names = [t["function"]["name"] for t in TOOLS]
    assert names == [
        "search_knowledge",
        "search_fields",
        "get_bookings",
        "search_customer",
        "get_owner_info",
        "tim_san_gan_nhat",
    ]
    for tool in TOOLS:
        fn = tool["function"]
        assert fn["name"] in TOOL_REGISTRY
        props = fn["parameters"]["properties"]
        assert "role" not in props
        assert "current_customer_id" not in props
        assert "ma_chu_san" not in props
        assert "owner_id" not in props
        assert "db_path" not in props
    nearest_props = next(
        t["function"]["parameters"]["properties"]
        for t in TOOLS
        if t["function"]["name"] == "tim_san_gan_nhat"
    )
    for forbidden in ("customer_id", "vido", "kinhdo", "lat", "lon", "latitude", "longitude"):
        assert forbidden not in nearest_props


# --------------------------------------------------------------------------- #
# 2. search_fields (default token-saving vs include_rules & include_events)
# --------------------------------------------------------------------------- #
def test_search_fields_default_excludes_rules_and_events(tmp_db: Path):
    res = _call("search_fields", {"keyword": "Triều Khúc"}, auth=None, db_path=tmp_db)
    assert res["ok"] is True
    assert res["count"] == 1
    field = res["data"][0]
    assert field["MaSan"] == "SB01"
    assert "Bán đồ uống" in field["DanhSachDichVu"]
    assert "Vé tháng 8 buổi" in field["TomTatVeThang"]
    assert "DieuKhoanSan" not in field
    assert "SuKien" not in field


def test_search_fields_vietnamese_filters_and_price(tmp_db: Path):
    res = _call(
        "search_fields",
        {
            "keyword": "đống đa",
            "field_type": "cầu lông",
            "max_price": "150000",
            "status": "Đang mở",
        },
        db_path=tmp_db,
    )
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["data"][0]["MaSan"] == "SB02"


def test_search_fields_with_rules_and_events(tmp_db: Path):
    res = _call(
        "search_fields",
        {"keyword": "SB01", "include_rules": "true", "include_events": True},
        db_path=tmp_db,
    )
    assert res["ok"] is True
    assert res["count"] == 1
    field = res["data"][0]
    assert "giày đinh sắt" in field["DieuKhoanSan"]
    event_names = [e["TenSuKien"] for e in field["SuKien"]]
    assert "Giải bóng đá Triều Khúc mở rộng" in event_names
    assert "Tết Dương lịch" in event_names


# --------------------------------------------------------------------------- #
# 3. search_customer (admin & customer self-lookup)
# --------------------------------------------------------------------------- #
def test_search_customer_admin(tmp_db: Path):
    admin = {"role": "admin"}

    by_id = _call(
        "search_customer", {"customer_id": "KH001"}, auth=admin, db_path=tmp_db
    )
    assert by_id["ok"] is True and by_id["count"] == 1
    assert by_id["data"][0]["TenKhach"] == "Nguyễn Văn An"
    assert "MatKhau" not in by_id["data"][0]

    by_phone = _call(
        "search_customer", {"phone": "0987654321"}, auth=admin, db_path=tmp_db
    )
    assert by_phone["ok"] is True and by_phone["data"][0]["MaKhach"] == "KH002"

    by_kw = _call("search_customer", {"keyword": "đống đa"}, auth=admin, db_path=tmp_db)
    assert by_kw["ok"] is True and by_kw["data"][0]["MaKhach"] == "KH001"

    empty = _call("search_customer", {}, auth=admin, db_path=tmp_db)
    assert empty["ok"] is False


def test_search_customer_self_lookup(tmp_db: Path):
    cust = {"role": "customer", "customer_id": "KH001"}
    res = _call("search_customer", {}, auth=cust, db_path=tmp_db)
    assert res["ok"] is True and res["count"] == 1
    assert res["data"]["MaKhach"] == "KH001"
    assert res["data"]["TenKhach"] == "Nguyễn Văn An"

    res_same = _call(
        "search_customer", {"customer_id": "kh001"}, auth=cust, db_path=tmp_db
    )
    assert res_same["ok"] is True and res_same["data"]["MaKhach"] == "KH001"


# --------------------------------------------------------------------------- #
# 4. get_bookings (history, detail, stats) + non-existent records
# --------------------------------------------------------------------------- #
def test_get_bookings_history_detail_stats(tmp_db: Path):
    cust = {"role": "customer", "customer_id": "KH001"}

    # history: newest first (PD004 10-28, PD003 10-25, PD001 10-22)
    hist = _call("get_bookings", {"action": "history"}, auth=cust, db_path=tmp_db)
    assert hist["ok"] is True and hist["count"] == 3
    assert [b["MaPhieu"] for b in hist["data"]] == ["PD004", "PD003", "PD001"]

    # date & status filter
    filtered = _call(
        "get_bookings",
        {
            "action": "history",
            "status": "Đã đặt",
            "date_from": "2026-10-21",
            "date_to": "2026-10-24",
        },
        auth=cust,
        db_path=tmp_db,
    )
    assert filtered["ok"] is True and filtered["count"] == 1
    assert filtered["data"][0]["MaPhieu"] == "PD001"

    # detail with payment history
    detail = _call(
        "get_bookings",
        {"action": "detail", "booking_id": "PD001"},
        auth=cust,
        db_path=tmp_db,
    )
    assert detail["ok"] is True and detail["count"] == 1
    assert detail["data"]["MaPhieu"] == "PD001"
    assert len(detail["data"]["LichSuThanhToan"]) == 1
    assert detail["data"]["LichSuThanhToan"][0]["MaThanhToan"] == "TT_01"

    # stats
    stats = _call("get_bookings", {"action": "stats"}, auth=cust, db_path=tmp_db)
    assert stats["ok"] is True and stats["count"] == 1
    s = stats["data"]
    assert s["TongSoPhieu"] == 3
    assert s["SoPhieuChoDuyet"] == 1
    assert s["SoPhieuDaDat"] == 1
    assert s["SoPhieuDaHuy"] == 1
    assert s["SoPhieuDaThanhToan"] == 1
    assert s["TongTienHieuLuc"] == 1000000
    assert s["TongTienDaThanhToan"] == 500000


def test_non_existent_customer_and_booking(tmp_db: Path):
    admin = {"role": "admin"}
    assert _call(
        "search_customer", {"customer_id": "KH999"}, auth=admin, db_path=tmp_db
    ) == {
        "ok": True,
        "data": [],
        "count": 0,
    }
    assert (
        _call(
            "get_bookings",
            {"action": "stats", "customer_id": "KH999"},
            auth=admin,
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call(
            "get_bookings",
            {"action": "detail", "booking_id": "PD999"},
            auth=admin,
            db_path=tmp_db,
        )["ok"]
        is False
    )


# --------------------------------------------------------------------------- #
# 5. Authorization / RBAC (fail-closed)
# --------------------------------------------------------------------------- #
def test_rbac_denies_missing_auth_context(tmp_db: Path):
    assert (
        _call(
            "get_bookings",
            {"action": "history", "customer_id": "KH001"},
            auth=None,
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call("search_customer", {"customer_id": "KH001"}, auth=None, db_path=tmp_db)[
            "ok"
        ]
        is False
    )
    assert (
        _call(
            "search_customer",
            {"customer_id": "KH001"},
            auth={"role": "guest"},
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call(
            "get_bookings",
            {"action": "stats"},
            auth={"role": "customer"},
            db_path=tmp_db,
        )["ok"]
        is False
    )
    # Removed 'staff' role must be strictly rejected
    assert (
        _call(
            "get_bookings",
            {"action": "stats"},
            auth={"role": "staff"},
            db_path=tmp_db,
        )["ok"]
        is False
    )


def test_rbac_customer_cannot_access_other_customer(tmp_db: Path):
    cust_a = {"role": "customer", "customer_id": "KH001"}

    # Cannot view B's profile or search by keyword/phone
    assert (
        _call("search_customer", {"customer_id": "KH002"}, auth=cust_a, db_path=tmp_db)[
            "ok"
        ]
        is False
    )
    assert (
        _call("search_customer", {"keyword": "Bình"}, auth=cust_a, db_path=tmp_db)["ok"]
        is False
    )
    assert (
        _call("search_customer", {"phone": "0987654321"}, auth=cust_a, db_path=tmp_db)[
            "ok"
        ]
        is False
    )

    # Cannot view B's history, stats, or booking detail
    assert (
        _call(
            "get_bookings",
            {"action": "history", "customer_id": "KH002"},
            auth=cust_a,
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call(
            "get_bookings",
            {"action": "stats", "customer_id": "KH002"},
            auth=cust_a,
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call(
            "get_bookings",
            {"action": "detail", "booking_id": "PD002"},
            auth=cust_a,
            db_path=tmp_db,
        )["ok"]
        is False
    )


# --------------------------------------------------------------------------- #
# 6. SQLite Readonly Authorizer Blocks ChuSan, MatKhau, and Writes
# --------------------------------------------------------------------------- #
def test_authorizer_blocks_chusan_matkhau_and_writes(tmp_db: Path):
    with database.ai_readonly_connection(tmp_db) as conn:
        # ChuSan safe view is readable for scoped owner tools (never exposes MatKhau)
        safe_owner = conn.execute(
            "SELECT MaChuSan, TenChuSan, MST FROM v_ai_chu_san WHERE MaChuSan = ?",
            ("MCS01",),
        ).fetchone()
        assert safe_owner is not None
        assert safe_owner["MaChuSan"] == "MCS01"

        # Admin table & MatKhau column on ANY table (including ChuSan & KhachHang) are strictly blocked
        for blocked_read in [
            "SELECT * FROM Admin",
            "SELECT MaAdmin FROM admin",
            "SELECT COUNT(*) FROM ADMIN",
            "SELECT Matkhau FROM Admin",
            "SELECT MatKhau FROM ChuSan",
            "SELECT * FROM ChuSan",
            "SELECT MatKhau FROM KhachHang",
        ]:
            with pytest.raises(sqlite3.DatabaseError, match=r"prohibited|not authorized"):
                conn.execute(blocked_read)
        for stmt in [
            "DELETE FROM KhachHang WHERE MaKhach = 'KH001'",
            "DELETE FROM Admin WHERE MaAdmin = 'Admin1'",
            "DELETE FROM ChuSan WHERE MaChuSan = 'MCS01'",
            "UPDATE San SET GiaTheoGio = 1 WHERE MaSan = 'SB01'",
            "UPDATE Admin SET Matkhau = 'hacked' WHERE MaAdmin = 'Admin1'",
            "INSERT INTO DichVu VALUES ('DV9', 'Hack')",
            "INSERT INTO Admin VALUES ('Admin2', '123', 'Admin')",
            "DROP TABLE San",
            "DROP TABLE Admin",
            "PRAGMA table_info(ChuSan)",
            "PRAGMA table_info(Admin)",
            "PRAGMA query_only = OFF",
            "CREATE TEMP VIEW v_hack AS SELECT 1",
            "ATTACH DATABASE ':memory:' AS x",
        ]:
            with pytest.raises(
                sqlite3.DatabaseError, match=r"prohibited|not authorized|readonly"
            ):
                conn.execute(stmt)


def test_owner_self_scope_and_cross_owner_and_customer_isolation(tmp_db: Path):
    owner_1 = {"role": "chu_san", "ma_chu_san": "MCS01"}
    cust_1 = {"role": "customer", "customer_id": "KH001"}

    # 1. MCS01 reads own profile, fields, bookings, and revenue stats
    prof = _call("get_owner_info", {"action": "profile"}, auth=owner_1, db_path=tmp_db)
    assert prof["ok"] is True
    assert prof["data"]["MaChuSan"] == "MCS01"
    assert prof["data"]["TenChuSan"] == "Trần Minh Anh"
    assert prof["data"]["MST"] == "038572914603"

    fields = _call("get_owner_info", {"action": "fields", "limit": 10}, auth=owner_1, db_path=tmp_db)
    assert fields["ok"] is True
    assert {f["MaSan"] for f in fields["data"]} == {"SB01", "SB03"}
    assert all(f["MaChuSan"] == "MCS01" for f in fields["data"])

    bookings = _call("get_owner_info", {"action": "bookings", "limit": 10}, auth=owner_1, db_path=tmp_db)
    assert bookings["ok"] is True
    assert bookings["count"] >= 1
    assert all(b["MaChuSan"] == "MCS01" for b in bookings["data"])
    assert all(b["MaSan"] in {"SB01", "SB03"} for b in bookings["data"])

    stats = _call("get_owner_info", {"action": "stats"}, auth=owner_1, db_path=tmp_db)
    assert stats["ok"] is True
    assert stats["data"]["MaChuSan"] == "MCS01"
    assert stats["data"]["SoLuongSan"] == 2

    # Also verify get_bookings routes chu_san strictly to own scope
    via_bookings = _call("get_bookings", {"action": "history", "limit": 10}, auth=owner_1, db_path=tmp_db)
    assert via_bookings["ok"] is True
    assert all(b["MaChuSan"] == "MCS01" for b in via_bookings["data"])

    # 2. MCS01 cannot access MCS02's data, booking (PD002 on SB02), or override MaChuSan
    override_1 = _call(
        "get_owner_info",
        {"action": "profile", "ma_chu_san": "MCS02"},
        auth=owner_1,
        db_path=tmp_db,
    )
    assert override_1["ok"] is False

    override_2 = _call(
        "get_owner_info",
        {"action": "fields", "keyword": "MCS02"},
        auth=owner_1,
        db_path=tmp_db,
    )
    assert override_2["ok"] is False

    other_booking = _call(
        "get_owner_info",
        {"action": "detail", "booking_id": "PD002"},
        auth=owner_1,
        db_path=tmp_db,
    )
    assert other_booking["ok"] is False

    # 3. Customer (KH001) and guest CANNOT call get_owner_info
    for unauthorized in (cust_1, None, {"role": "chu_san"}):
        denied = _call("get_owner_info", {"action": "profile"}, auth=unauthorized, db_path=tmp_db)
        assert denied["ok"] is False
        denied_stats = _call("get_owner_info", {"action": "stats"}, auth=unauthorized, db_path=tmp_db)
        assert denied_stats["ok"] is False

    # Owner also cannot directly search system-wide customer profiles
    cust_search = _call("search_customer", {"customer_id": "KH001"}, auth=owner_1, db_path=tmp_db)
    assert cust_search["ok"] is False


def test_authenticate_admin_uses_separate_auth_connection(tmp_db: Path):
    # Valid login (case-insensitive MaAdmin, exact password)
    ok = database.authenticate_admin("Admin1", "55555", db_path=tmp_db)
    assert ok == {"ma_admin": "Admin1", "quyen": "Admin", "role": "admin"}
    assert "Matkhau" not in ok and "mat_khau" not in ok

    # Wrong password -> None
    assert database.authenticate_admin("Admin1", "wrong", db_path=tmp_db) is None
    # Unknown admin -> None
    assert database.authenticate_admin("Admin999", "55555", db_path=tmp_db) is None
    # SQL injection payload -> None (parameterized query)
    assert database.authenticate_admin("Admin1' OR '1'='1' --", "anything", db_path=tmp_db) is None


def test_explain_query_plan_uses_indexes(tmp_db: Path):
    plan_checks = [
        (
            "SELECT MaSan, TenSan FROM v_ai_san WHERE MaSan = ? LIMIT 5",
            ("SB01",),
            "sqlite_autoindex_San_1",
        ),
        (
            "SELECT MaSan, TenSan FROM v_ai_san WHERE GiaTheoGio IS NOT NULL AND GiaTheoGio <= ? LIMIT 5",
            (200000,),
            "idx_san_gia",
        ),
        (
            "SELECT MaSan, DieuKhoanSan FROM v_ai_san_dieu_khoan WHERE MaSan IN (?, ?)",
            ("SB01", "SB02"),
            "sqlite_autoindex_DieuKhoanSan_1",
        ),
        (
            "SELECT MaKhach, TenKhach FROM v_ai_khach_hang WHERE MaKhach = ? LIMIT 1",
            ("KH001",),
            "sqlite_autoindex_KhachHang_1",
        ),
        (
            "SELECT MaKhach, TenKhach FROM v_ai_khach_hang WHERE SoDienThoai = ? LIMIT 1",
            ("0912345678",),
            "idx_khach_sdt",
        ),
        (
            "SELECT MaPhieu FROM v_ai_phieu_dat WHERE MaKhach = ? ORDER BY NgaySuDung DESC LIMIT 5",
            ("KH001",),
            "idx_phieudatsan_makhach_ngay",
        ),
        (
            "SELECT MaSan, ThoiGianBatDau FROM v_ai_lich_ban WHERE MaSan = ? AND NgaySuDung = ?",
            ("SB01", "2026-10-22"),
            "idx_phieu_masan_ngay",
        ),
        (
            "SELECT MaPhieu FROM v_ai_phieu_dat WHERE MaPhieu = ? AND MaKhach = ? LIMIT 1",
            ("PD001", "KH001"),
            "sqlite_autoindex_PhieuDatSan_1",
        ),
        (
            "SELECT MaThanhToan FROM LichSuThanhToan WHERE MaPhieu = ? ORDER BY ThoiGianThanhToan DESC",
            ("PD001",),
            "idx_thanhtoan_maphieu",
        ),
        (
            "SELECT MaKhach, TongSoPhieu FROM v_ai_thong_ke_khach_hang WHERE MaKhach = ? LIMIT 1",
            ("KH001",),
            "sqlite_autoindex_KhachHang_1",
        ),
    ]
    with database.ai_readonly_connection(tmp_db) as conn:
        for sql, params, expected_idx in plan_checks:
            details = "\n".join(
                dict(r)["detail"]
                for r in conn.execute(f"EXPLAIN QUERY PLAN {sql}", params).fetchall()
            )
            assert expected_idx in details, (
                f"Expected {expected_idx} in plan:\n{details}"
            )


def test_search_fields_default_never_queries_rules_or_events(tmp_db: Path, monkeypatch):
    from contextlib import contextmanager

    import functions.sql_queries as sq

    executed: list[str] = []
    real_ctx = database.ai_readonly_connection

    @contextmanager
    def traced_ctx(db_path=None):
        with real_ctx(db_path) as conn:
            conn.set_trace_callback(executed.append)
            yield conn

    monkeypatch.setattr(sq, "ai_readonly_connection", traced_ctx)

    # Default mode: ONLY v_ai_san is queried (1 statement, no rules/events)
    res_default = _call("search_fields", {"limit": 3}, db_path=tmp_db)
    assert res_default["ok"] is True and res_default["count"] == 3
    assert len(executed) == 1
    assert "v_ai_san_dieu_khoan" not in executed[0]
    assert "v_ai_san_su_kien" not in executed[0]

    # With both flags enabled: exactly 3 batched queries (no N+1 even for 3 fields)
    executed.clear()
    res_full = _call(
        "search_fields",
        {"limit": 3, "include_rules": True, "include_events": True},
        db_path=tmp_db,
    )
    assert res_full["ok"] is True and res_full["count"] == 3
    assert len(executed) == 3
    assert any("v_ai_san_dieu_khoan" in s for s in executed)
    assert any("v_ai_san_su_kien" in s for s in executed)


def test_no_row_multiplication_with_multiple_services_passes_and_payments(tmp_db: Path):
    conn = sqlite3.connect(tmp_db)
    try:
        # Add a second monthly pass for SB01 and a second payment for PD001
        conn.execute(
            "INSERT INTO VeThang VALUES ('VT99', 'SB01', 'Vé tháng VIP', 2500000, NULL, 'Full time', NULL)"
        )
        conn.execute(
            "INSERT INTO LichSuThanhToan VALUES ('TT_99', 'PD001', '2026-10-20T11:00:00', 'Tiền mặt', 50000, 'TT04')"
        )
        conn.commit()
    finally:
        conn.close()

    # SB01 has 2 services + 2 monthly passes -> must still return exactly 1 row
    f_res = _call("search_fields", {"keyword": "SB01"}, db_path=tmp_db)
    assert f_res["ok"] is True and f_res["count"] == 1
    assert "Vé tháng VIP" in f_res["data"][0]["TomTatVeThang"]

    # PD001 has 2 payments -> history returns 1 row for PD001, detail returns 1 booking with 2 payments
    cust = {"role": "customer", "customer_id": "KH001"}
    h_res = _call(
        "get_bookings",
        {"action": "history", "status": "TT02"},
        auth=cust,
        db_path=tmp_db,
    )
    assert h_res["ok"] is True and h_res["count"] == 1
    assert h_res["data"][0]["SoLanThanhToan"] == 2
    assert h_res["data"][0]["TongDaThanhToan"] == 550000

    d_res = _call(
        "get_bookings",
        {"action": "detail", "booking_id": "PD001"},
        auth=cust,
        db_path=tmp_db,
    )
    assert d_res["ok"] is True and d_res["count"] == 1
    assert len(d_res["data"]["LichSuThanhToan"]) == 2


def test_llm_edge_cases_negative_limit_empty_strings_and_rag_unchanged(
    tmp_db: Path, monkeypatch
):
    import tools.tool_executor as te

    # Negative / zero limit clamped to 1; empty strings ignored cleanly
    res = _call(
        "search_fields",
        {"keyword": "  ", "field_type": "", "limit": "-5", "max_price": ""},
        db_path=tmp_db,
    )
    assert res["ok"] is True and res["count"] == 1

    # Negative max_price rejected
    assert _call("search_fields", {"max_price": "-100"}, db_path=tmp_db)["ok"] is False

    # Verify search_knowledge still emits SOURCES_DELIMITER and is unaffected by SQL tools
    monkeypatch.setattr(
        te,
        "search_knowledge",
        lambda **kwargs: [{"content": "Quy định mẫu", "source": "a.pdf", "page": 1}],
    )
    monkeypatch.setattr(te, "format_context", lambda results, **kwargs: "Quy định mẫu")
    monkeypatch.setattr(te, "format_sources", lambda results: "- a.pdf (trang 1)")
    rag_out = execute_tool("search_knowledge", {"query": "hoàn tiền"})
    assert SOURCES_DELIMITER in rag_out
    assert rag_out.endswith("- a.pdf (trang 1)")


# --------------------------------------------------------------------------- #
# 7. LLM Input Normalization, Validation, Error Masking & SQL Injection
# --------------------------------------------------------------------------- #
def test_llm_input_coercion_and_limit_clamping(tmp_db: Path):
    # Stringified limit > MAX_LIMIT (10) is clamped to 10
    res = _call(
        "search_fields", {"limit": "999", "include_rules": "false"}, db_path=tmp_db
    )
    assert res["ok"] is True
    assert res["count"] == 10

    # Stringified JSON arguments object
    res_str = _call(
        "search_fields", '{"keyword": "SB02", "limit": "1"}', db_path=tmp_db
    )
    assert res_str["ok"] is True and res_str["count"] == 1


def test_validation_unknown_tool_bad_args_and_sql_injection(tmp_db: Path):
    admin = {"role": "admin"}

    # Unknown tool
    assert _call("drop_database", {}, auth=admin, db_path=tmp_db)["ok"] is False
    # Invalid action / bad date / inverted date range / bad bool
    assert (
        _call("get_bookings", {"action": "delete"}, auth=admin, db_path=tmp_db)["ok"]
        is False
    )
    assert (
        _call(
            "get_bookings",
            {"action": "history", "customer_id": "KH001", "date_from": "2026-02-30"},
            auth=admin,
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call(
            "get_bookings",
            {
                "action": "history",
                "customer_id": "KH001",
                "date_from": "2026-10-30",
                "date_to": "2026-10-01",
            },
            auth=admin,
            db_path=tmp_db,
        )["ok"]
        is False
    )
    assert (
        _call("search_fields", {"include_rules": "maybe"}, db_path=tmp_db)["ok"]
        is False
    )
    # Reject hallucinated privilege escalation parameters
    assert (
        _call(
            "search_customer",
            {"customer_id": "KH001", "role": "admin"},
            auth={"role": "customer", "customer_id": "KH001"},
            db_path=tmp_db,
        )["ok"]
        is False
    )
    # Non-dict arguments
    assert _call("search_fields", ["bad"], db_path=tmp_db)["ok"] is False

    # SQL injection payloads return empty safe result (never execute SQL, never leak ChuSan)
    sqli1 = _call("search_fields", {"keyword": "' OR 1=1 --"}, db_path=tmp_db)
    assert sqli1 == {"ok": True, "data": [], "count": 0}
    sqli2 = _call(
        "search_customer",
        {"customer_id": "KH001' UNION SELECT * FROM ChuSan --"},
        auth=admin,
        db_path=tmp_db,
    )
    assert sqli2 == {"ok": True, "data": [], "count": 0}

    # Missing DB file does not leak path or sqlite3 traceback
    missing_raw = execute_tool(
        "search_fields",
        {"keyword": "SB01"},
        db_path=tmp_db.parent / "nonexistent_secret.db",
    )
    missing = json.loads(missing_raw)
    assert missing["ok"] is False
    assert "nonexistent_secret.db" not in missing["error"]
    assert "Traceback" not in missing["error"]


# --------------------------------------------------------------------------- #
# 8. New Queries: field_types, passes, upcoming events (5-7d), availability, admin stats
# --------------------------------------------------------------------------- #
def test_no_duplicate_indexes_after_init(tmp_db: Path):
    with database.ai_readonly_connection(tmp_db) as conn:
        idxs = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
    for dropped in (
        "idx_san_giatheogio",
        "idx_san_maloaisan",
        "idx_lichsuthanhtoan_maphieu",
        "idx_phieu_makhach_ngay",
    ):
        assert dropped not in idxs


def test_field_types_catalog_only(tmp_db: Path):
    res = _call("search_fields", {"mode": "field_types"}, auth=None, db_path=tmp_db)
    assert res["ok"] is True and res["count"] == 3
    names = [r["TenLoaiSan"] for r in res["data"]]
    assert names == ["Sân bóng đá", "Sân cầu lông", "Sân pickleball"]
    assert res["data"][0]["SoLuongSan"] == 12  # SB01 + SB04..SB14


def test_monthly_passes_by_field_name(tmp_db: Path):
    res = _call(
        "search_fields", {"mode": "passes", "keyword": "Triều Khúc"}, db_path=tmp_db
    )
    assert res["ok"] is True and res["count"] == 1
    assert res["data"][0]["MaVe"] == "VT01"
    assert res["data"][0]["GhiChu"] == "Không chuyển nhượng"

    # Missing keyword rejected
    assert _call("search_fields", {"mode": "passes"}, db_path=tmp_db)["ok"] is False


def test_upcoming_events_5_to_7_days_window(tmp_db: Path):
    from functions.sql_queries import get_upcoming_events

    # Reference 2026-11-10 -> SB01 event starts 2026-11-15 (5 days away): included in 7-day window, excluded in 3-day window
    ev_7 = get_upcoming_events(
        days_ahead=7, reference_date="2026-11-10", db_path=tmp_db
    )
    assert [e["TenSuKien"] for e in ev_7] == ["Giải bóng đá Triều Khúc mở rộng"]
    assert ev_7[0]["ConLaiNgay"] == 5

    ev_3 = get_upcoming_events(
        days_ahead=3, reference_date="2026-11-10", db_path=tmp_db
    )
    assert ev_3 == []

    # Year wrap-around: 2026-12-28 + 7 days catches recurring '01-01' (Tết Dương lịch, 4 days away)
    ev_newyear = get_upcoming_events(
        days_ahead=7, reference_date="2026-12-28", db_path=tmp_db
    )
    assert [e["TenSuKien"] for e in ev_newyear] == ["Tết Dương lịch"]
    assert ev_newyear[0]["NgayBatDau"] == "2027-01-01"
    assert ev_newyear[0]["ConLaiNgay"] == 4

    # Tool executor mode='events' works cleanly without auth
    tool_res = _call(
        "search_fields",
        {"mode": "events", "days_ahead": "6"},
        auth=None,
        db_path=tmp_db,
    )
    assert tool_res["ok"] is True


def test_field_availability_public_zero_pii_and_excludes_cancelled(tmp_db: Path):
    # Public access (auth=None), by field code
    res = _call(
        "get_bookings",
        {"action": "availability", "field_id": "SB01", "date": "2026-10-22"},
        auth=None,
        db_path=tmp_db,
    )
    assert res["ok"] is True and res["count"] == 1
    raw_str = json.dumps(res, ensure_ascii=False)
    assert (
        "KH001" not in raw_str
        and "Nguyễn Văn An" not in raw_str
        and "0912345678" not in raw_str
    )
    slot = res["data"]["KhungGioDaDat"][0]
    assert (
        slot["ThoiGianBatDau"] == "07:00:00" and slot["ThoiGianKetThuc"] == "09:00:00"
    )
    assert res["data"]["KhungGioConTrong"] == ["06:00-07:00", "09:00-22:00"]
    assert "còn trống" in res["data"]["GhiChu"].lower()

    # Cancelled booking PD003 (SB02 on 2026-10-25, TT03) must NOT block the slot
    res_cancelled = _call(
        "get_bookings",
        {
            "action": "availability",
            "field_id": "cầu lông Đống Đa",
            "date": "2026-10-25",
        },
        auth=None,
        db_path=tmp_db,
    )
    assert res_cancelled["ok"] is True and res_cancelled["count"] == 0
    assert res_cancelled["data"]["KhungGioDaDat"] == []


def test_admin_system_wide_bookings_and_customer_isolation(tmp_db: Path):
    admin = {"role": "admin"}
    cust = {"role": "customer", "customer_id": "KH001"}

    # Admin can query all pending TT01 bookings across the whole system
    pending = _call(
        "get_bookings",
        {"action": "history", "status": "TT01"},
        auth=admin,
        db_path=tmp_db,
    )
    assert (
        pending["ok"] is True and pending["count"] == 2
    )  # PD004 (KH001) + PD002 (KH002)

    # Admin can query system-wide stats without customer_id
    sys_stats = _call("get_bookings", {"action": "stats"}, auth=admin, db_path=tmp_db)
    assert sys_stats["ok"] is True and sys_stats["data"]["TongSoPhieu"] == 4

    # Customer omitting customer_id ONLY sees their own stats (3 bookings, NOT 4)
    cust_stats = _call("get_bookings", {"action": "stats"}, auth=cust, db_path=tmp_db)
    assert cust_stats["ok"] is True and cust_stats["data"]["TongSoPhieu"] == 3


# --------------------------------------------------------------------------- #
# 8. tim_san_gan_nhat (Haversine Nearest Fields + RBAC + Overlap + Formatter)
# --------------------------------------------------------------------------- #
def test_tim_san_gan_nhat_haversine_service_overlap_and_rbac(tmp_db: Path):
    import ai_model
    from functions.table_formatter import format_sql_tool_tables

    # Populate coordinates in tmp_db: KH001 at Cau Giay, SB01 at exact same point (0 km),
    # SB02 at Dong Da (~4.5 km), SB03 is TT06 (closed)
    conn = sqlite3.connect(tmp_db)
    try:
        conn.execute(
            "UPDATE KhachHang SET ViDo = 21.0362, KinhDo = 105.7906 WHERE MaKhach = 'KH001'"
        )
        conn.execute(
            "UPDATE KhachHang SET ViDo = 21.0181, KinhDo = 105.8299 WHERE MaKhach = 'KH002'"
        )
        conn.execute(
            "UPDATE San SET ViDo = 21.0362, KinhDo = 105.7906 WHERE MaSan = 'SB01'"
        )
        conn.execute(
            "UPDATE San SET ViDo = 21.0181, KinhDo = 105.8299 WHERE MaSan = 'SB02'"
        )
        conn.execute(
            "UPDATE San SET ViDo = 21.0362, KinhDo = 105.7906 WHERE MaSan = 'SB03'"
        )
        conn.execute("INSERT INTO DichVu VALUES ('DV9', 'Hỗ trợ tổ chức giải đấu')")
        conn.executemany(
            "INSERT INTO San_DichVu VALUES (?, ?)",
            [("SB01", "DV9"), ("SB02", "DV9"), ("SB03", "DV9")],
        )
        conn.commit()
    finally:
        conn.close()

    # 1) Guest denied
    guest_res = _call("tim_san_gan_nhat", {"dich_vu": "tổ chức giải đấu"}, auth=None, db_path=tmp_db)
    assert guest_res["ok"] is False

    # 2) LLM attempting to pass coordinates or customer_id is strictly rejected
    cust1 = {"role": "customer", "customer_id": "KH001"}
    tampered = _call(
        "tim_san_gan_nhat",
        {"vido": 21.0, "kinhdo": 105.8},
        auth=cust1,
        db_path=tmp_db,
    )
    assert tampered["ok"] is False

    # 3) KH001 at 10:00-11:00 on 2026-10-22 (no overlap) -> SB01 first ("Cùng khu vực (< 1 km)"), SB02 second, SB03 excluded (TT06)
    res_kh1 = _call(
        "tim_san_gan_nhat",
        {
            "dich_vu": "tổ chức giải đấu",
            "ngay": "2026-10-22",
            "gio_bat_dau": "10:00",
            "gio_ket_thuc": "11:00",
            "limit": 5,
        },
        auth=cust1,
        db_path=tmp_db,
    )
    assert res_kh1["ok"] is True and res_kh1["count"] == 2
    assert [r["MaSan"] for r in res_kh1["data"]] == ["SB01", "SB02"]
    assert res_kh1["data"][0]["KhoangCach"] == "Cùng khu vực (< 1 km)"
    assert res_kh1["data"][1]["KhoangCachKm"] > 0

    # 4) KH002 at same slot -> SB02 is 0 km first, SB01 second (different order!)
    cust2 = {"role": "customer", "customer_id": "KH002"}
    res_kh2 = _call(
        "tim_san_gan_nhat",
        {
            "dich_vu": "tổ chức giải đấu",
            "ngay": "2026-10-22",
            "gio_bat_dau": "10:00",
            "gio_ket_thuc": "11:00",
            "limit": 5,
        },
        auth=cust2,
        db_path=tmp_db,
    )
    assert res_kh2["ok"] is True and [r["MaSan"] for r in res_kh2["data"]] == ["SB02", "SB01"]

    # 5) Overlap check: SB01 is booked 07:00-09:00 on 2026-10-22 (PD001, TT02) -> excluded for 08:00-09:00
    res_busy = _call(
        "tim_san_gan_nhat",
        {
            "dich_vu": "tổ chức giải đấu",
            "ngay": "2026-10-22",
            "gio_bat_dau": "08:00",
            "gio_ket_thuc": "09:00",
        },
        auth=cust1,
        db_path=tmp_db,
    )
    assert res_busy["ok"] is True and [r["MaSan"] for r in res_busy["data"]] == ["SB02"]

    # 6) Formatter produces exact 5 columns requested
    raw_json = execute_tool(
        "tim_san_gan_nhat",
        {"dich_vu": "tổ chức giải đấu", "ngay": "2026-10-22", "gio_bat_dau": "10:00", "gio_ket_thuc": "11:00"},
        auth_context=cust1,
        db_path=tmp_db,
    )
    tables = format_sql_tool_tables("tim_san_gan_nhat", {}, raw_json)
    assert len(tables) == 1
    assert tables[0]["columns"] == ["Tên sân", "Địa chỉ", "Giờ mở cửa", "Giá/giờ", "Khoảng cách"]
    assert "Cùng khu vực (< 1 km)" in tables[0]["markdown"]

    # 7) Cache is strictly bypassed for nearest-field queries
    q = "tôi muốn 5 sân gần tôi nhất, chơi cùng giờ và có dịch vụ tổ chức giải đấu"
    assert ai_model._is_strong_sql_lookup(q) is True
    assert ai_model._is_cache_eligible_query(q, []) is False
