from __future__ import annotations

import hmac
import sqlite3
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


def init_ai_schema(db_path: str | Path | None = None) -> None:
    """Khởi tạo bộ index và 11 AI readonly views (v_ai_*) một cách idempotent."""
    conn = connect_sqlite(db_path)
    try:
        _ensure_coordinate_columns(conn)
        conn.executescript(AI_SCHEMA_SQL)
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


def _normalize_admin_role(quyen: str | None) -> str:
    """Ánh xạ cột Quyen trong bảng Admin sang vai trò RBAC nội bộ."""
    cleaned = (quyen or "").strip().lower()
    if cleaned in {"staff", "nhanvien", "nhân viên"}:
        return "staff"
    return "admin"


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
        "role": _normalize_admin_role(quyen),
    }


def get_ai_readonly_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Kết nối SQLite chỉ đọc dành riêng cho AI SQL Tools (chặn Admin, cột MatKhau, ghi/xóa)."""
    target = Path(db_path) if db_path is not None else DB_PATH
    ro_uri = f"{target.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.create_function("vi_lower", 1, _vi_lower, deterministic=True)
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
