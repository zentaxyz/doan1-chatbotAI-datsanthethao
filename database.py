from __future__ import annotations

import hmac
import sqlite3
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "Database" / "quanlydatsan.db"

_AI_ALLOWED_ACTIONS = frozenset(
    {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
    }
)
_AI_BLOCKED_TABLES = frozenset({"admin"})
_AI_BLOCKED_COLUMNS = frozenset({"matkhau"})


def _ai_readonly_authorizer(
    action: int,
    arg1: str | None,
    arg2: str | None,
    dbname: str | None,
    source: str | None,
) -> int:
    """Chặn tuyệt đối mọi thao tác ghi, bảng Admin và cột MatKhau (trên mọi bảng)."""
    if action == sqlite3.SQLITE_PRAGMA and (arg1 or "").lower() == "data_version":
        # Read-only pragma used internally by SQLite FTS5 virtual tables for index cache checks
        return sqlite3.SQLITE_OK
    if action not in _AI_ALLOWED_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_READ:
        if (arg1 or "").lower() in _AI_BLOCKED_TABLES:
            return sqlite3.SQLITE_DENY
        if (arg2 or "").lower() in _AI_BLOCKED_COLUMNS:
            return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


def connect_sqlite(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Kết nối SQLite tiêu chuẩn (đọc/ghi)."""
    target = Path(db_path) if db_path is not None else DB_PATH
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def _vi_lower(value: str | None) -> str | None:
    """Chuẩn hóa chữ thường hỗ trợ đầy đủ Unicode tiếng Việt cho tìm kiếm LIKE."""
    return value.casefold() if isinstance(value, str) else value


def _vi_unaccent(value: str | None) -> str | None:
    """Bỏ dấu tiếng Việt + chữ thường để fallback tìm kiếm không dấu (vd: 'golf long bien')."""
    if not isinstance(value, str):
        return value
    s = value.replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if not unicodedata.combining(ch)).casefold()


AI_SCHEMA_SQL = """
DROP INDEX IF EXISTS idx_san_giatheogio;
DROP INDEX IF EXISTS idx_san_maloaisan;
DROP INDEX IF EXISTS idx_lichsuthanhtoan_maphieu;
DROP INDEX IF EXISTS idx_phieu_makhach_ngay;

CREATE INDEX IF NOT EXISTS idx_khach_sdt                ON KhachHang(SoDienThoai);
CREATE INDEX IF NOT EXISTS idx_khach_ten                ON KhachHang(TenKhach);
CREATE INDEX IF NOT EXISTS idx_phieudatsan_makhach_ngay ON PhieuDatSan(MaKhach, NgaySuDung DESC, ThoiGianBatDau DESC);
CREATE INDEX IF NOT EXISTS idx_phieu_masan_ngay         ON PhieuDatSan(MaSan, NgaySuDung);
CREATE INDEX IF NOT EXISTS idx_phieu_trangthai          ON PhieuDatSan(MaTrangThai);
CREATE INDEX IF NOT EXISTS idx_san_gia                  ON San(GiaTheoGio);
CREATE INDEX IF NOT EXISTS idx_san_loai_trangthai       ON San(MaLoaiSan, MaTrangThai);
CREATE INDEX IF NOT EXISTS idx_san_machusan             ON San(MaChuSan);
CREATE INDEX IF NOT EXISTS idx_sandv_madv               ON San_DichVu(MaDV);
CREATE INDEX IF NOT EXISTS idx_sukien_masan             ON SuKien(MaSan, NgayBatDau);
CREATE INDEX IF NOT EXISTS idx_thanhtoan_maphieu        ON LichSuThanhToan(MaPhieu, ThoiGianThanhToan DESC);
CREATE INDEX IF NOT EXISTS idx_vethang_masan            ON VeThang(MaSan);

DROP VIEW IF EXISTS v_ai_san;
CREATE VIEW v_ai_san AS
SELECT
    s.MaSan,
    s.TenSan,
    s.MaLoaiSan,
    l.TenLoaiSan,
    s.Diachi AS Diachi,
    s.ViDo,
    s.KinhDo,
    s.GioBatDau,
    s.GioKetThuc,
    s.GiaTheoGio,
    s.SoLienHe,
    s.MaTrangThai,
    t.TenTrangThai,
    COALESCE(
        (SELECT GROUP_CONCAT(dv.TenDV, ', ')
         FROM San_DichVu sd
         JOIN DichVu dv ON dv.MaDV = sd.MaDV
         WHERE sd.MaSan = s.MaSan),
        ''
    ) AS DanhSachDichVu,
    COALESCE(
        (SELECT GROUP_CONCAT(
            v.TenVe || ' - ' || v.GiaVe || ' VND'
            || CASE WHEN v.SoBuoi IS NOT NULL THEN ' (' || v.SoBuoi || ' buổi)' ELSE '' END
            || CASE WHEN v.KhungGio IS NOT NULL AND TRIM(v.KhungGio) != '' THEN ' [' || v.KhungGio || ']' ELSE '' END,
            '; '
         )
         FROM VeThang v
         WHERE v.MaSan = s.MaSan),
        ''
    ) AS TomTatVeThang
FROM San s
LEFT JOIN LoaiSan l ON l.MaLoaiSan = s.MaLoaiSan
LEFT JOIN TrangThai t ON t.MaTrangThai = s.MaTrangThai;

CREATE VIEW IF NOT EXISTS v_ai_san_dieu_khoan AS
SELECT
    dk.MaSan,
    s.TenSan,
    dk.NoiDung AS DieuKhoanSan
FROM DieuKhoanSan dk
JOIN San s ON s.MaSan = dk.MaSan;

CREATE VIEW IF NOT EXISTS v_ai_san_su_kien AS
SELECT
    sk.MaSan,
    s.TenSan,
    sk.TenSuKien,
    sk.NgayBatDau,
    sk.NgayKetThuc,
    sk.Noidung
FROM SuKien sk
LEFT JOIN San s ON s.MaSan = sk.MaSan;

CREATE VIEW IF NOT EXISTS v_ai_ve_thang AS
SELECT
    v.MaVe,
    v.MaSan,
    s.TenSan,
    l.TenLoaiSan,
    v.TenVe,
    v.GiaVe,
    v.SoBuoi,
    v.KhungGio,
    v.GhiChu
FROM VeThang v
JOIN San s ON s.MaSan = v.MaSan
LEFT JOIN LoaiSan l ON l.MaLoaiSan = s.MaLoaiSan;

DROP VIEW IF EXISTS v_ai_khach_hang;
CREATE VIEW v_ai_khach_hang AS
SELECT
    MaKhach,
    TenKhach,
    SoDienThoai,
    Email,
    GioiTinh,
    NgaySinh,
    Diachi,
    ViDo,
    KinhDo
FROM KhachHang;

CREATE VIEW IF NOT EXISTS v_ai_phieu_dat AS
SELECT
    p.MaPhieu,
    p.MaKhach,
    kh.TenKhach,
    kh.SoDienThoai,
    p.MaSan,
    s.TenSan,
    l.TenLoaiSan,
    p.NgayDat,
    p.NgaySuDung,
    p.ThoiGianBatDau,
    p.ThoiGianKetThuc,
    p.TongTien,
    p.MaTrangThai,
    t.TenTrangThai,
    p.XacNhanThanhToan,
    COALESCE(tt.SoLanThanhToan, 0) AS SoLanThanhToan,
    COALESCE(tt.TongDaThanhToan, 0) AS TongDaThanhToan,
    tt.LanThanhToanCuoi,
    tt.PhuongThucGanNhat
FROM PhieuDatSan p
JOIN KhachHang kh ON kh.MaKhach = p.MaKhach
JOIN San s ON s.MaSan = p.MaSan
LEFT JOIN LoaiSan l ON l.MaLoaiSan = s.MaLoaiSan
LEFT JOIN TrangThai t ON t.MaTrangThai = p.MaTrangThai
LEFT JOIN (
    SELECT
        MaPhieu,
        COUNT(*) AS SoLanThanhToan,
        SUM(SoTien) AS TongDaThanhToan,
        MAX(ThoiGianThanhToan) AS LanThanhToanCuoi,
        (
            SELECT l2.PhuongThucThanhToan
            FROM LichSuThanhToan l2
            WHERE l2.MaPhieu = l1.MaPhieu
            ORDER BY l2.ThoiGianThanhToan DESC
            LIMIT 1
        ) AS PhuongThucGanNhat
    FROM LichSuThanhToan l1
    GROUP BY MaPhieu
) tt ON tt.MaPhieu = p.MaPhieu;

CREATE VIEW IF NOT EXISTS v_ai_thong_ke_khach_hang AS
SELECT
    kh.MaKhach,
    kh.TenKhach,
    COUNT(p.MaPhieu) AS TongSoPhieu,
    SUM(CASE WHEN p.MaTrangThai = 'TT01' THEN 1 ELSE 0 END) AS SoPhieuChoDuyet,
    SUM(CASE WHEN p.MaTrangThai = 'TT02' THEN 1 ELSE 0 END) AS SoPhieuDaDat,
    SUM(CASE WHEN p.MaTrangThai = 'TT03' THEN 1 ELSE 0 END) AS SoPhieuDaHuy,
    SUM(CASE WHEN p.XacNhanThanhToan = 1 THEN 1 ELSE 0 END) AS SoPhieuDaThanhToan,
    COALESCE(SUM(CASE WHEN p.MaTrangThai != 'TT03' THEN p.TongTien ELSE 0 END), 0) AS TongTienHieuLuc,
    COALESCE(SUM(CASE WHEN p.XacNhanThanhToan = 1 THEN p.TongTien ELSE 0 END), 0) AS TongTienDaThanhToan
FROM KhachHang kh
LEFT JOIN PhieuDatSan p ON p.MaKhach = kh.MaKhach
GROUP BY kh.MaKhach, kh.TenKhach;

CREATE VIEW IF NOT EXISTS v_ai_lich_ban AS
SELECT
    p.MaSan,
    s.TenSan,
    p.NgaySuDung,
    p.ThoiGianBatDau,
    p.ThoiGianKetThuc,
    p.MaTrangThai,
    TRIM(t.TenTrangThai) AS TenTrangThai
FROM PhieuDatSan p
JOIN San s ON s.MaSan = p.MaSan
LEFT JOIN TrangThai t ON t.MaTrangThai = p.MaTrangThai
WHERE p.MaTrangThai IN ('TT01', 'TT02');

CREATE VIEW IF NOT EXISTS v_ai_chu_san AS
SELECT
    MaChuSan,
    TenChuSan,
    SoDienThoai,
    Email,
    MST,
    Quyen
FROM ChuSan;

CREATE VIEW IF NOT EXISTS v_ai_san_chu_san AS
SELECT
    s.MaSan,
    s.TenSan,
    s.MaChuSan,
    s.MaLoaiSan,
    l.TenLoaiSan,
    s.DiaChi AS Diachi,
    s.GioBatDau,
    s.GioKetThuc,
    s.GiaTheoGio,
    s.SoLienHe,
    s.MaTrangThai,
    t.TenTrangThai,
    COALESCE(
        (SELECT GROUP_CONCAT(dv.TenDV, ', ')
         FROM San_DichVu sd
         JOIN DichVu dv ON dv.MaDV = sd.MaDV
         WHERE sd.MaSan = s.MaSan),
        ''
    ) AS DanhSachDichVu,
    COALESCE(
        (SELECT GROUP_CONCAT(
            v.TenVe || ' - ' || v.GiaVe || ' VND'
            || CASE WHEN v.SoBuoi IS NOT NULL THEN ' (' || v.SoBuoi || ' buổi)' ELSE '' END
            || CASE WHEN v.KhungGio IS NOT NULL AND TRIM(v.KhungGio) != '' THEN ' [' || v.KhungGio || ']' ELSE '' END,
            '; '
         )
         FROM VeThang v
         WHERE v.MaSan = s.MaSan),
        ''
    ) AS TomTatVeThang
FROM San s
LEFT JOIN LoaiSan l ON l.MaLoaiSan = s.MaLoaiSan
LEFT JOIN TrangThai t ON t.MaTrangThai = s.MaTrangThai;

CREATE VIEW IF NOT EXISTS v_ai_phieu_dat_chu_san AS
SELECT
    p.MaPhieu,
    s.MaChuSan,
    p.MaKhach,
    kh.TenKhach,
    kh.SoDienThoai,
    p.MaSan,
    s.TenSan,
    l.TenLoaiSan,
    p.NgayDat,
    p.NgaySuDung,
    p.ThoiGianBatDau,
    p.ThoiGianKetThuc,
    p.TongTien,
    p.MaTrangThai,
    t.TenTrangThai,
    p.XacNhanThanhToan,
    COALESCE(tt.SoLanThanhToan, 0) AS SoLanThanhToan,
    COALESCE(tt.TongDaThanhToan, 0) AS TongDaThanhToan,
    tt.LanThanhToanCuoi,
    tt.PhuongThucGanNhat
FROM PhieuDatSan p
JOIN San s ON s.MaSan = p.MaSan
JOIN KhachHang kh ON kh.MaKhach = p.MaKhach
LEFT JOIN LoaiSan l ON l.MaLoaiSan = s.MaLoaiSan
LEFT JOIN TrangThai t ON t.MaTrangThai = p.MaTrangThai
LEFT JOIN (
    SELECT
        MaPhieu,
        COUNT(*) AS SoLanThanhToan,
        SUM(SoTien) AS TongDaThanhToan,
        MAX(ThoiGianThanhToan) AS LanThanhToanCuoi,
        (
            SELECT l2.PhuongThucThanhToan
            FROM LichSuThanhToan l2
            WHERE l2.MaPhieu = l1.MaPhieu
            ORDER BY l2.ThoiGianThanhToan DESC
            LIMIT 1
        ) AS PhuongThucGanNhat
    FROM LichSuThanhToan l1
    GROUP BY MaPhieu
) tt ON tt.MaPhieu = p.MaPhieu;
"""


def _ensure_coordinate_columns(conn: sqlite3.Connection) -> None:
    """Idempotently add ViDo/KinhDo REAL columns to San and KhachHang if missing."""
    for table in ("San", "KhachHang"):
        existing_cols = {
            str(row["name"]).lower()
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if not existing_cols:
            continue
        if "vido" not in existing_cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN ViDo REAL")
        if "kinhdo" not in existing_cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN KinhDo REAL")


def _rebuild_san_search_fts(conn: sqlite3.Connection) -> None:
    """Create and populate SQLite FTS5 index ``san_search_fts`` from ``v_ai_san``."""
    conn.execute(
        "CREATE VIRTUAL TABLE IF NOT EXISTS san_search_fts USING fts5("
        "MaSan UNINDEXED, TenSan, Diachi, TenLoaiSan, DanhSachDichVu, SearchFolded, "
        "tokenize='unicode61 remove_diacritics 2')"
    )
    conn.execute("DELETE FROM san_search_fts")
    rows = conn.execute(
        "SELECT MaSan, TenSan, Diachi, TenLoaiSan, DanhSachDichVu FROM v_ai_san"
    ).fetchall()
    conn.executemany(
        "INSERT INTO san_search_fts (MaSan, TenSan, Diachi, TenLoaiSan, DanhSachDichVu, SearchFolded) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        [
            (
                r["MaSan"],
                r["TenSan"] or "",
                r["Diachi"] or "",
                r["TenLoaiSan"] or "",
                r["DanhSachDichVu"] or "",
                _vi_unaccent(
                    f"{r['TenSan'] or ''} {r['Diachi'] or ''} {r['TenLoaiSan'] or ''} {r['DanhSachDichVu'] or ''}"
                )
                or "",
            )
            for r in rows
        ],
    )


def init_ai_schema(db_path: str | Path | None = None) -> None:
    """Khởi tạo bộ index, 11 AI readonly views (v_ai_*) và bảng FTS5 san_search_fts một cách idempotent."""
    conn = connect_sqlite(db_path)
    try:
        _ensure_coordinate_columns(conn)
        conn.executescript(AI_SCHEMA_SQL)
        _rebuild_san_search_fts(conn)
        conn.commit()
    finally:
        conn.close()


def get_auth_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Kết nối SQLite chỉ đọc tách biệt hoàn toàn với AI, chỉ dùng cho xác thực bảng Admin."""
    target = Path(db_path) if db_path is not None else DB_PATH
    ro_uri = f"{target.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON")
    return conn


@contextmanager
def auth_connection(
    db_path: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    """Context manager riêng cho kết nối xác thực đăng nhập Admin."""
    conn = get_auth_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()


def authenticate_admin(
    ma_admin: str,
    mat_khau: str,
    db_path: str | Path | None = None,
) -> dict[str, str] | None:
    """Xác thực tài khoản quản trị từ bảng ``Admin`` bằng parameterized query (``?``)."""
    clean_id = (ma_admin or "").strip()
    if not clean_id or not mat_khau:
        return None

    with auth_connection(db_path) as conn:
        row = conn.execute(
            "SELECT MaAdmin, Matkhau, Quyen FROM Admin WHERE MaAdmin = ? COLLATE NOCASE LIMIT 1",
            (clean_id,),
        ).fetchone()

    if row is None:
        return None

    stored_password = str(row["Matkhau"] or "")
    if not hmac.compare_digest(stored_password, mat_khau):
        return None

    quyen = str(row["Quyen"] or "Admin").strip()
    return {
        "ma_admin": str(row["MaAdmin"]),
        "quyen": quyen,
        "role": "admin",
    }


def _normalize_phone_input(raw: str | None) -> str:
    digits = "".join(ch for ch in str(raw or "").strip() if ch.isdigit())
    if digits.startswith("84") and len(digits) == 11:
        return "0" + digits[2:]
    if len(digits) == 9 and not digits.startswith("0"):
        return "0" + digits
    return digits


def authenticate_customer(
    identifier: str,
    mat_khau: str,
    db_path: str | Path | None = None,
) -> dict[str, str] | None:
    """Xác thực khách hàng từ bảng ``KhachHang`` theo SĐT, Email hoặc MaKhach (parameterized ``?``)."""
    clean_id = (identifier or "").strip()
    if not clean_id or not mat_khau:
        return None
    raw_digits = "".join(ch for ch in clean_id if ch.isdigit())
    phone_digits = _normalize_phone_input(clean_id)

    with auth_connection(db_path) as conn:
        row = conn.execute(
            "SELECT MaKhach, TenKhach, SoDienThoai, Email, MatKhau "
            "FROM KhachHang "
            "WHERE MaKhach = ? COLLATE NOCASE "
            "   OR Email = ? COLLATE NOCASE "
            "   OR SoDienThoai = ? "
            "   OR (? != '' AND SoDienThoai = ?) "
            "   OR (? != '' AND SoDienThoai = ?) "
            "LIMIT 1",
            (clean_id, clean_id, clean_id, raw_digits, raw_digits, phone_digits, phone_digits),
        ).fetchone()

    if row is None:
        return None
    stored_pw = str(row["MatKhau"] or "")
    if not stored_pw or not hmac.compare_digest(stored_pw, mat_khau):
        return None
    return {
        "customer_id": str(row["MaKhach"]),
        "fullname": str(row["TenKhach"] or row["MaKhach"]).strip(),
        "role": "customer",
    }


def authenticate_owner(
    identifier: str,
    mat_khau: str,
    db_path: str | Path | None = None,
) -> dict[str, str] | None:
    """Xác thực chủ sân từ bảng ``ChuSan`` theo SĐT, Email hoặc MaChuSan (parameterized ``?``)."""
    clean_id = (identifier or "").strip()
    if not clean_id or not mat_khau:
        return None
    raw_digits = "".join(ch for ch in clean_id if ch.isdigit())
    phone_digits = _normalize_phone_input(clean_id)

    with auth_connection(db_path) as conn:
        cols = {
            str(r["name"]).lower(): str(r["name"])
            for r in conn.execute("PRAGMA table_info(ChuSan)").fetchall()
        }
        pw_col = cols.get("matkhau")
        pw_select = f", {pw_col} AS MatKhau" if pw_col else ""
        row = conn.execute(
            f"SELECT MaChuSan, TenChuSan, SoDienThoai, Email, MST{pw_select} "
            "FROM ChuSan "
            "WHERE MaChuSan = ? COLLATE NOCASE "
            "   OR Email = ? COLLATE NOCASE "
            "   OR SoDienThoai = ? "
            "   OR (? != '' AND SoDienThoai = ?) "
            "   OR (? != '' AND SoDienThoai = ?) "
            "LIMIT 1",
            (clean_id, clean_id, clean_id, raw_digits, raw_digits, phone_digits, phone_digits),
        ).fetchone()

    if row is None:
        return None

    stored_pw = str(row["MatKhau"] or "").strip() if pw_col else ""
    if stored_pw:
        if not hmac.compare_digest(stored_pw, mat_khau):
            return None
    else:
        # Tài khoản chủ sân cũ chưa có Matkhau: đối chiếu theo MST hoặc MaChuSan
        stored_mst = str(row["MST"] or "").strip()
        ma_cs = str(row["MaChuSan"] or "").strip()
        ok_mst = bool(stored_mst) and hmac.compare_digest(stored_mst, mat_khau.strip())
        ok_code = bool(ma_cs) and hmac.compare_digest(ma_cs.lower(), mat_khau.strip().lower())
        if not (ok_mst or ok_code):
            return None

    return {
        "ma_chu_san": str(row["MaChuSan"]),
        "fullname": str(row["TenChuSan"] or row["MaChuSan"]).strip(),
        "role": "chu_san",
    }


def register_customer(
    ten_khach: str,
    mat_khau: str,
    *,
    so_dien_thoai: str | None = None,
    email: str | None = None,
    gioi_tinh: str | None = None,
    ngay_sinh: str | None = None,
    diachi: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, str]:
    """Đăng ký khách hàng mới trực tiếp vào bảng ``KhachHang`` (parameterized ``?``)."""
    clean_name = (ten_khach or "").strip()
    clean_phone = _normalize_phone_input(so_dien_thoai)
    clean_email = (email or "").strip()
    clean_gender = (gioi_tinh or "").strip() or None
    clean_dob = (ngay_sinh or "").strip() or None
    clean_address = (diachi or "").strip() or "Hà Nội"

    if not clean_name:
        raise ValueError("Vui lòng nhập họ và tên.")
    if not clean_phone and not clean_email:
        raise ValueError("Vui lòng nhập số điện thoại hoặc email.")
    if not mat_khau or len(mat_khau) < 6:
        raise ValueError("Mật khẩu cần tối thiểu 6 ký tự.")

    conn = connect_sqlite(db_path)
    try:
        if clean_phone:
            dup_phone = conn.execute(
                "SELECT 1 FROM KhachHang WHERE SoDienThoai = ? LIMIT 1",
                (clean_phone,),
            ).fetchone()
            if dup_phone is not None:
                raise ValueError("Số điện thoại này đã được đăng ký.")

        if clean_email:
            dup_email = conn.execute(
                "SELECT 1 FROM KhachHang WHERE Email = ? COLLATE NOCASE LIMIT 1",
                (clean_email,),
            ).fetchone()
            if dup_email is not None:
                raise ValueError("Email này đã được đăng ký.")

        max_num = 0
        for row in conn.execute("SELECT MaKhach FROM KhachHang WHERE MaKhach LIKE 'KH%'").fetchall():
            suffix = str(row["MaKhach"])[2:]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
        new_id = f"KH{max_num + 1:03d}"

        cols = {
            str(r["name"]).lower()
            for r in conn.execute("PRAGMA table_info(KhachHang)").fetchall()
        }
        insert_cols = ["MaKhach", "TenKhach", "SoDienThoai", "Email", "MatKhau", "Diachi"]
        insert_vals: list[object] = [
            new_id,
            clean_name,
            clean_phone,
            clean_email,
            mat_khau,
            clean_address,
        ]
        if "gioitinh" in cols and clean_gender is not None:
            insert_cols.append("GioiTinh")
            insert_vals.append(clean_gender)
        if "ngaysinh" in cols and clean_dob is not None:
            insert_cols.append("NgaySinh")
            insert_vals.append(clean_dob)
        if "vido" in cols and "kinhdo" in cols:
            insert_cols.extend(["ViDo", "KinhDo"])
            insert_vals.extend([21.0285, 105.8542])

        placeholders = ", ".join("?" for _ in insert_cols)
        conn.execute(
            f"INSERT INTO KhachHang ({', '.join(insert_cols)}) VALUES ({placeholders})",
            tuple(insert_vals),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "customer_id": new_id,
        "fullname": clean_name,
        "role": "customer",
    }


def register_owner(
    ten_chu_san: str,
    mat_khau: str,
    *,
    so_dien_thoai: str | None = None,
    email: str | None = None,
    mst: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, str]:
    """Đăng ký chủ sân mới trực tiếp vào bảng ``ChuSan`` (parameterized ``?``)."""
    clean_name = (ten_chu_san or "").strip()
    clean_phone = _normalize_phone_input(so_dien_thoai)
    clean_email = (email or "").strip()
    clean_mst = "".join(ch for ch in str(mst or "").strip() if ch.isdigit())

    if not clean_name:
        raise ValueError("Vui lòng nhập tên chủ sân.")
    if not clean_phone:
        raise ValueError("Vui lòng nhập số điện thoại.")
    if not clean_email:
        raise ValueError("Vui lòng nhập email.")
    if not clean_mst:
        raise ValueError("Vui lòng nhập mã số thuế (MST).")
    if not mat_khau or len(mat_khau) < 6:
        raise ValueError("Mật khẩu cần tối thiểu 6 ký tự.")

    conn = connect_sqlite(db_path)
    try:
        dup_phone = conn.execute(
            "SELECT 1 FROM ChuSan WHERE SoDienThoai = ? LIMIT 1",
            (clean_phone,),
        ).fetchone()
        if dup_phone is not None:
            raise ValueError("Số điện thoại này đã được đăng ký.")

        dup_email = conn.execute(
            "SELECT 1 FROM ChuSan WHERE Email = ? COLLATE NOCASE LIMIT 1",
            (clean_email,),
        ).fetchone()
        if dup_email is not None:
            raise ValueError("Email này đã được đăng ký.")

        dup_mst = conn.execute(
            "SELECT 1 FROM ChuSan WHERE MST = ? LIMIT 1",
            (clean_mst,),
        ).fetchone()
        if dup_mst is not None:
            raise ValueError("Mã số thuế (MST) này đã được đăng ký.")

        max_num = 0
        for row in conn.execute("SELECT MaChuSan FROM ChuSan WHERE MaChuSan LIKE 'MCS%'").fetchall():
            suffix = str(row["MaChuSan"])[3:]
            if suffix.isdigit():
                max_num = max(max_num, int(suffix))
        new_id = f"MCS{max_num + 1:02d}"

        cols = {
            str(r["name"]).lower(): str(r["name"])
            for r in conn.execute("PRAGMA table_info(ChuSan)").fetchall()
        }
        pw_col = cols.get("matkhau")
        if not pw_col:
            conn.execute("ALTER TABLE ChuSan ADD COLUMN Matkhau TEXT")
            pw_col = "Matkhau"

        conn.execute(
            f"INSERT INTO ChuSan (MaChuSan, TenChuSan, SoDienThoai, Email, MST, Quyen, {pw_col}) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                new_id,
                clean_name,
                clean_phone,
                clean_email,
                clean_mst,
                "CHUSAN",
                mat_khau,
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "ma_chu_san": new_id,
        "fullname": clean_name,
        "role": "chu_san",
    }


def get_ai_readonly_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Kết nối SQLite chỉ đọc dành riêng cho AI SQL Tools (chặn Admin, cột MatKhau, ghi/xóa)."""
    target = Path(db_path) if db_path is not None else DB_PATH
    ro_uri = f"{target.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.create_function("vi_lower", 1, _vi_lower, deterministic=True)
    conn.create_function("vi_unaccent", 1, _vi_unaccent, deterministic=True)
    conn.execute("PRAGMA query_only = ON")
    conn.set_authorizer(_ai_readonly_authorizer)
    return conn


@contextmanager
def ai_readonly_connection(
    db_path: str | Path | None = None,
) -> Iterator[sqlite3.Connection]:
    """Context manager tự đóng kết nối chỉ đọc sau mỗi lần thực thi SQL Tool."""
    conn = get_ai_readonly_connection(db_path)
    try:
        yield conn
    finally:
        conn.close()
