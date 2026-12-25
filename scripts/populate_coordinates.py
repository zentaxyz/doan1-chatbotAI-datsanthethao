"""Idempotent one-time script to populate (ViDo, KinhDo) for San and KhachHang.

Geocodes strictly at Ward/District level (never house numbers/alleys) using
geopy Nominatim (1s delay per live network request) with an in-memory cache
keyed by (Phường/Xã, Quận/Huyện, Tỉnh/TP) and a 2-tier deterministic fallback.
"""

from __future__ import annotations

import re
import sys
import time
from pathlib import Path

from geopy.exc import GeocoderServiceError, GeocoderTimedOut, GeocoderUnavailable
from geopy.geocoders import Nominatim

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from database import DB_PATH, connect_sqlite, init_ai_schema  # noqa: E402

# Default fallback center (Hoan Kiem, Ha Noi)
HANOI_CENTER: tuple[float, float] = (21.0285, 105.8542)

# Built-in fallback centroids for Hanoi districts & out-of-Hanoi cities (SB30, SB31)
DISTRICT_COORDS: dict[str, tuple[float, float]] = {
    "ba đình": (21.0338, 105.8142),
    "hoàn kiếm": (21.0285, 105.8542),
    "tây hồ": (21.0706, 105.8229),
    "long biên": (21.0381, 105.8935),
    "cầu giấy": (21.0362, 105.7906),
    "đống đa": (21.0181, 105.8299),
    "hai bà trưng": (21.0091, 105.8608),
    "hoàng mai": (20.9742, 105.8515),
    "thanh xuân": (20.9937, 105.8058),
    "hà đông": (20.9626, 105.7740),
    "nam từ liêm": (21.0148, 105.7547),
    "bắc từ liêm": (21.0695, 105.7568),
    "thanh trì": (20.9465, 105.8404),
    "đông anh": (21.1367, 105.8473),
    "gia lâm": (21.0226, 105.9412),
    "hoài đức": (21.0209, 105.7029),
    "sóc sơn": (21.2580, 105.8489),
    "thường tín": (20.8690, 105.8644),
    "thanh oai": (20.8545, 105.7720),
    "chương mỹ": (20.9228, 105.7055),
    "đan phượng": (21.0937, 105.6725),
    "mê linh": (21.1795, 105.7165),
    "sơn tây": (21.1391, 105.5055),
    "ba vì": (21.1997, 105.4240),
    "phúc thọ": (21.1066, 105.5529),
    "quốc oai": (20.9901, 105.6416),
    "thạch thất": (21.0294, 105.5656),
    "phú xuyên": (20.7351, 105.9135),
    "ứng hòa": (20.7158, 105.7740),
    "mỹ đức": (20.6929, 105.7224),
    "từ liêm": (21.0148, 105.7547),
    # Out-of-Hanoi cities (SB30: Hạ Long / Quảng Ninh, SB31: Quy Nhơn)
    "hạ long": (20.9599, 107.0425),
    "quảng ninh": (20.9599, 107.0425),
    "quy nhơn": (13.7829, 109.2197),
    "bình định": (13.7829, 109.2197),
}

# Known wards/areas in Hanoi that may appear without an explicit district in San.DiaChi / KhachHang.Diachi
WARD_TO_DISTRICT: dict[str, str] = {
    # Long Biên
    "long biên": "Long Biên",
    "bồ đề": "Long Biên",
    "việt hưng": "Long Biên",
    "thạch bàn": "Long Biên",
    "thượng thanh": "Long Biên",
    "phúc lợi": "Long Biên",
    "phúc đồng": "Long Biên",
    "sài đồng": "Long Biên",
    "ngọc lâm": "Long Biên",
    "ngọc thụy": "Long Biên",
    "đức giang": "Long Biên",
    "gia thụy": "Long Biên",
    "giang biên": "Long Biên",
    "cự khối": "Long Biên",
    # Thanh Trì
    "thanh trì": "Thanh Trì",
    "thanh liệt": "Thanh Trì",
    "tân triều": "Thanh Trì",
    "triều khúc": "Thanh Trì",
    "tả thanh oai": "Thanh Trì",
    "vĩnh quỳnh": "Thanh Trì",
    "ngũ hiệp": "Thanh Trì",
    "tứ hiệp": "Thanh Trì",
    "liên ninh": "Thanh Trì",
    "ngọc hồi": "Thanh Trì",
    "văn điển": "Thanh Trì",
    # Thanh Xuân
    "thanh xuân": "Thanh Xuân",
    "thanh xuân bắc": "Thanh Xuân",
    "thanh xuân nam": "Thanh Xuân",
    "thanh xuân trung": "Thanh Xuân",
    "phương liệt": "Thanh Xuân",
    "khương đình": "Thanh Xuân",
    "khương mai": "Thanh Xuân",
    "khương trung": "Thanh Xuân",
    "hạ đình": "Thanh Xuân",
    "nhân chính": "Thanh Xuân",
    "thượng đình": "Thanh Xuân",
    "kim giang": "Thanh Xuân",
    "nguyễn huy tưởng": "Thanh Xuân",
    "lê văn lương": "Thanh Xuân",
    # Cầu Giấy
    "cầu giấy": "Cầu Giấy",
    "yên hòa": "Cầu Giấy",
    "dịch vọng": "Cầu Giấy",
    "dịch vọng hậu": "Cầu Giấy",
    "trung hòa": "Cầu Giấy",
    "nghĩa đô": "Cầu Giấy",
    "nghĩa tân": "Cầu Giấy",
    "mai dịch": "Cầu Giấy",
    "quan hoa": "Cầu Giấy",
    "trần duy hưng": "Cầu Giấy",
    # Nam Từ Liêm
    "nam từ liêm": "Nam Từ Liêm",
    "từ liêm": "Nam Từ Liêm",
    "đại mỗ": "Nam Từ Liêm",
    "tây mỗ": "Nam Từ Liêm",
    "mễ trì": "Nam Từ Liêm",
    "mỹ đình": "Nam Từ Liêm",
    "mỹ đình 1": "Nam Từ Liêm",
    "mỹ đình 2": "Nam Từ Liêm",
    "lê đức thọ": "Nam Từ Liêm",
    "xuân phương": "Nam Từ Liêm",
    "phương canh": "Nam Từ Liêm",
    "cầu diễn": "Nam Từ Liêm",
    "phú đô": "Nam Từ Liêm",
    "trung văn": "Nam Từ Liêm",
    "lương thế vinh": "Nam Từ Liêm",
    # Bắc Từ Liêm
    "bắc từ liêm": "Bắc Từ Liêm",
    "phúc diễn": "Bắc Từ Liêm",
    "phú diễn": "Bắc Từ Liêm",
    "xuân đỉnh": "Bắc Từ Liêm",
    "xuân tảo": "Bắc Từ Liêm",
    "đông ngạc": "Bắc Từ Liêm",
    "cổ nhuế": "Bắc Từ Liêm",
    "cổ nhuế 1": "Bắc Từ Liêm",
    "cổ nhuế 2": "Bắc Từ Liêm",
    "tây tựu": "Bắc Từ Liêm",
    "thượng cát": "Bắc Từ Liêm",
    "liên mạc": "Bắc Từ Liêm",
    "thụy phương": "Bắc Từ Liêm",
    "minh khai": "Bắc Từ Liêm",
    "đức thắng": "Bắc Từ Liêm",
    # Tây Hồ
    "tây hồ": "Tây Hồ",
    "xuân la": "Tây Hồ",
    "bưởi": "Tây Hồ",
    "thụy khuê": "Tây Hồ",
    "yên phụ": "Tây Hồ",
    "tứ liên": "Tây Hồ",
    "nhật tân": "Tây Hồ",
    "quảng an": "Tây Hồ",
    "phú thượng": "Tây Hồ",
    # Hoàng Mai
    "hoàng mai": "Hoàng Mai",
    "vĩnh hưng": "Hoàng Mai",
    "tương mai": "Hoàng Mai",
    "định công": "Hoàng Mai",
    "yên sở": "Hoàng Mai",
    "giáp bát": "Hoàng Mai",
    "giáp nhị": "Hoàng Mai",
    "thịnh liệt": "Hoàng Mai",
    "đền lừ": "Hoàng Mai",
    "lĩnh nam": "Hoàng Mai",
    "hoàng liệt": "Hoàng Mai",
    "đại kim": "Hoàng Mai",
    "tân mai": "Hoàng Mai",
    "hoàng văn thụ": "Hoàng Mai",
    "mai động": "Hoàng Mai",
    "trần phú": "Hoàng Mai",
    # Hoàn Kiếm
    "hoàn kiếm": "Hoàn Kiếm",
    "cửa nam": "Hoàn Kiếm",
    "cửa đông": "Hoàn Kiếm",
    "hồng hà": "Hoàn Kiếm",
    "phúc tân": "Hoàn Kiếm",
    "chương dương": "Hoàn Kiếm",
    "đồng xuân": "Hoàn Kiếm",
    "hàng bạc": "Hoàn Kiếm",
    "hàng bài": "Hoàn Kiếm",
    "hàng bồ": "Hoàn Kiếm",
    "hàng bông": "Hoàn Kiếm",
    "hàng buồm": "Hoàn Kiếm",
    "hàng đào": "Hoàn Kiếm",
    "hàng gai": "Hoàn Kiếm",
    "hàng mã": "Hoàn Kiếm",
    "hàng trống": "Hoàn Kiếm",
    "lý thái tổ": "Hoàn Kiếm",
    "phan chu trinh": "Hoàn Kiếm",
    "tràng tiền": "Hoàn Kiếm",
    "trần hưng đạo": "Hoàn Kiếm",
    # Ba Đình
    "ba đình": "Ba Đình",
    "phúc xá": "Ba Đình",
    "ngọc hà": "Ba Đình",
    "giảng võ": "Ba Đình",
    "trúc bạch": "Ba Đình",
    "cống vị": "Ba Đình",
    "điện biên": "Ba Đình",
    "đội cấn": "Ba Đình",
    "kim mã": "Ba Đình",
    "liễu giai": "Ba Đình",
    "ngọc khánh": "Ba Đình",
    "nguyễn trung trực": "Ba Đình",
    "quán thánh": "Ba Đình",
    "thành công": "Ba Đình",
    "vĩnh phúc": "Ba Đình",
    # Đống Đa
    "đống đa": "Đống Đa",
    "láng": "Đống Đa",
    "ô chợ dừa": "Đống Đa",
    "văn miếu - quốc tử giám": "Đống Đa",
    "văn miếu": "Đống Đa",
    "quốc tử giám": "Đống Đa",
    "trung liệt": "Đống Đa",
    "láng hạ": "Đống Đa",
    "láng thượng": "Đống Đa",
    "kim liên": "Đống Đa",
    "ngã tư sở": "Đống Đa",
    "cát linh": "Đống Đa",
    "hàng bột": "Đống Đa",
    "khâm thiên": "Đống Đa",
    "khương thượng": "Đống Đa",
    "nam đồng": "Đống Đa",
    "phương liên": "Đống Đa",
    "phương mai": "Đống Đa",
    "quang trung": "Đống Đa",
    "thịnh quang": "Đống Đa",
    "thổ quan": "Đống Đa",
    "trung phụng": "Đống Đa",
    "trung tự": "Đống Đa",
    "văn chương": "Đống Đa",
    # Hai Bà Trưng
    "hai bà trưng": "Hai Bà Trưng",
    "vĩnh tuy": "Hai Bà Trưng",
    "bạch mai": "Hai Bà Trưng",
    "bạch đằng": "Hai Bà Trưng",
    "bách khoa": "Hai Bà Trưng",
    "thanh nhàn": "Hai Bà Trưng",
    "cầu dền": "Hai Bà Trưng",
    "đồng nhân": "Hai Bà Trưng",
    "đồng tâm": "Hai Bà Trưng",
    "lê đại hành": "Hai Bà Trưng",
    "nguyễn du": "Hai Bà Trưng",
    "phạm đình hổ": "Hai Bà Trưng",
    "phố huế": "Hai Bà Trưng",
    "quỳnh lôi": "Hai Bà Trưng",
    "quỳnh mai": "Hai Bà Trưng",
    "thanh lương": "Hai Bà Trưng",
    "trương định": "Hai Bà Trưng",
    # Hà Đông
    "hà đông": "Hà Đông",
    "phú la": "Hà Đông",
    "phú lương": "Hà Đông",
    "phú lãm": "Hà Đông",
    "la khê": "Hà Đông",
    "kiến hưng": "Hà Đông",
    "yên nghĩa": "Hà Đông",
    "văn quán": "Hà Đông",
    "vạn phúc": "Hà Đông",
    "dương nội": "Hà Đông",
    "mộ lao": "Hà Đông",
    "hà cầu": "Hà Đông",
    "nguyễn trãi": "Hà Đông",
    "phúc la": "Hà Đông",
    "yết kiêu": "Hà Đông",
    "đồng mai": "Hà Đông",
    "biên giang": "Hà Đông",
    # Huyện / Thị xã ngoại thành Hà Nội
    "đông anh": "Đông Anh",
    "gia lâm": "Gia Lâm",
    "trâu quỳ": "Gia Lâm",
    "yên viên": "Gia Lâm",
    "bát tràng": "Gia Lâm",
    "đa tốn": "Gia Lâm",
    "hoài đức": "Hoài Đức",
    "an khánh": "Hoài Đức",
    "an thượng": "Hoài Đức",
    "sóc sơn": "Sóc Sơn",
    "thường tín": "Thường Tín",
    "thanh oai": "Thanh Oai",
    "chương mỹ": "Chương Mỹ",
    "đan phượng": "Đan Phượng",
    "mê linh": "Mê Linh",
    "sơn tây": "Sơn Tây",
    "ba vì": "Ba Vì",
    "phúc thọ": "Phúc Thọ",
    "quốc oai": "Quốc Oai",
    "thạch thất": "Thạch Thất",
    "phú xuyên": "Phú Xuyên",
    "ứng hòa": "Ứng Hòa",
    "mỹ đức": "Mỹ Đức",
    # Ngoài Hà Nội
    "hải cảng": "Quy Nhơn",
    "hạ long": "Hạ Long",
}

_ADMIN_PREFIX_RE = re.compile(
    r"^(?:phường|xã|thị trấn|quận|huyện|thành phố|tp\.?|tỉnh)\s+",
    re.IGNORECASE,
)
_STREET_HOUSE_RE = re.compile(
    r"(?:^|\b)(?:số|ngõ|ngách|hẻm|tổ|lô|tầng|kđt|khu đô thị|khu vực|khuôn viên|"
    r"đối diện|gần|cuối|cổng|sân bóng|sân cầu lông|trường|đại học|chung cư|tòa nhà|"
    r"ký túc xá|nhà thi đấu|phố|đường|vành đai|ngã tư|xóm|thôn|khu)\b|\d",
    re.IGNORECASE,
)

_KNOWN_DISTRICTS_SORTED = sorted(DISTRICT_COORDS.keys(), key=len, reverse=True)
_KNOWN_WARDS_SORTED = sorted(WARD_TO_DISTRICT.keys(), key=len, reverse=True)


def _strip_admin_prefix(part: str) -> str:
    return _ADMIN_PREFIX_RE.sub("", part.strip()).strip()


def _detect_province(raw_lower: str) -> str:
    if "quy nhơn" in raw_lower or "bình định" in raw_lower:
        return "Bình Định"
    if "hạ long" in raw_lower or "quảng ninh" in raw_lower:
        return "Quảng Ninh"
    return "Hà Nội"


def _detect_district(parts_clean: list[str], raw_lower: str) -> str | None:
    # First check explicit parts from right to left (excluding province)
    for part in reversed(parts_clean):
        low = _strip_admin_prefix(part).casefold()
        if low in DISTRICT_COORDS and low not in {"hà nội"}:
            return _strip_admin_prefix(part)
    # Fallback: substring match against known districts
    for dist_key in _KNOWN_DISTRICTS_SORTED:
        if dist_key in raw_lower:
            return dist_key.title()
    # Infer district from known ward/area keyword
    for ward_key in _KNOWN_WARDS_SORTED:
        if ward_key in raw_lower:
            return WARD_TO_DISTRICT[ward_key]
    return None


def _detect_ward(parts: list[str], district: str | None, province: str) -> str | None:
    dist_low = (district or "").casefold()
    prov_low = province.casefold()

    # 1) Explicit "Phường ..." / "Xã ..." / "Thị trấn ..." segment
    # (allow ward names that match the new merged district name, e.g. "Phường Cầu Giấy")
    for part in parts:
        p = part.strip()
        if re.match(r"^(?:phường|xã|thị trấn)\s+", p, re.IGNORECASE):
            cleaned = _strip_admin_prefix(p)
            if cleaned and cleaned.casefold() != prov_low:
                return cleaned

    # 2) Clean segment matching known ward/area dictionary
    for part in reversed(parts):
        cleaned = _strip_admin_prefix(part)
        low = cleaned.casefold()
        if not low or low in {dist_low, prov_low, "hà nội", "tp hà nội", "việt nam"}:
            continue
        if low in WARD_TO_DISTRICT:
            return cleaned

    # 3) Non-street administrative token immediately preceding district/province
    for part in reversed(parts):
        cleaned = _strip_admin_prefix(part)
        low = cleaned.casefold()
        if not low or low in {dist_low, prov_low, "hà nội", "tp hà nội", "việt nam"}:
            continue
        if not _STREET_HOUSE_RE.search(part) and 2 <= len(cleaned) <= 30:
            return cleaned

    return None


def parse_address_components(
    raw_address: str | None,
) -> tuple[str | None, str | None, str]:
    """Extract normalized ``(ward, district, province)`` from a raw Vietnamese address."""
    if not raw_address or not str(raw_address).strip():
        return None, None, "Hà Nội"

    raw = str(raw_address).strip()
    raw_lower = raw.casefold()
    parts = [p.strip() for p in raw.split(",") if p.strip()]

    province = _detect_province(raw_lower)
    district = _detect_district(parts, raw_lower)
    ward = _detect_ward(parts, district, province)
    return ward, district, province


def _district_fallback_coords(
    district: str | None, province: str
) -> tuple[float, float]:
    if district:
        key = _strip_admin_prefix(district).casefold()
        if key in DISTRICT_COORDS:
            return DISTRICT_COORDS[key]
    prov_key = _strip_admin_prefix(province).casefold()
    if prov_key in DISTRICT_COORDS:
        return DISTRICT_COORDS[prov_key]
    return HANOI_CENTER


class WardDistrictGeocoder:
    """Nominatim geocoder with 1s rate limiting, in-memory cache, and 2-tier fallback."""

    def __init__(self, *, use_network: bool = True, delay_seconds: float = 1.0) -> None:
        self.use_network = use_network
        self.delay_seconds = delay_seconds
        self.geolocator = Nominatim(
            user_agent="alobooking-chatbot-rag-sql-router/1.0",
            timeout=5,
        )
        self.geo_cache: dict[
            tuple[str | None, str | None, str], tuple[float, float]
        ] = {}
        self._last_request_ts: float = 0.0
        self.network_calls: int = 0
        self.cache_hits: int = 0
        self.fallback_hits: int = 0

    def _nominatim_query(self, query: str) -> tuple[float, float] | None:
        if not self.use_network:
            return None
        elapsed = time.monotonic() - self._last_request_ts
        if self._last_request_ts > 0 and elapsed < self.delay_seconds:
            time.sleep(self.delay_seconds - elapsed)
        self._last_request_ts = time.monotonic()
        self.network_calls += 1
        try:
            loc = self.geolocator.geocode(query, country_codes="vn")
            if loc is not None:
                return round(float(loc.latitude), 6), round(float(loc.longitude), 6)
        except (
            GeocoderTimedOut,
            GeocoderUnavailable,
            GeocoderServiceError,
            Exception,
        ) as exc:
            print(f"  [WARN] Nominatim failed for {query!r}: {exc}")
        return None

    def resolve(self, raw_address: str | None) -> tuple[float, float]:
        ward, district, province = parse_address_components(raw_address)
        cache_key = (
            ward.casefold() if ward else None,
            district.casefold() if district else None,
            province.casefold(),
        )
        if cache_key in self.geo_cache:
            self.cache_hits += 1
            return self.geo_cache[cache_key]

        coords: tuple[float, float] | None = None

        # Tier 1: Ward + District + Province (never house number/alley)
        if ward:
            parts = [ward]
            if district and district.casefold() != ward.casefold():
                parts.append(district)
            parts.append(province)
            parts.append("Vietnam")
            coords = self._nominatim_query(", ".join(parts))

        # Tier 2: District + Province (dictionary first for speed/offline reliability, else Nominatim)
        if coords is None:
            if district:
                dict_key = _strip_admin_prefix(district).casefold()
                if dict_key in DISTRICT_COORDS:
                    coords = DISTRICT_COORDS[dict_key]
                    self.fallback_hits += 1
                else:
                    coords = self._nominatim_query(f"{district}, {province}, Vietnam")
            if coords is None:
                coords = _district_fallback_coords(district, province)
                self.fallback_hits += 1

        self.geo_cache[cache_key] = coords
        return coords


def ensure_columns(conn) -> None:
    for table in ("San", "KhachHang"):
        cols = {
            str(row["name"]).lower()
            for row in conn.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if "vido" not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN ViDo REAL")
            print(f"[MIGRATE] Added column ViDo REAL to {table}")
        if "kinhdo" not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN KinhDo REAL")
            print(f"[MIGRATE] Added column KinhDo REAL to {table}")
    conn.commit()


def populate_database(
    db_path: Path = DB_PATH, *, use_network: bool = True
) -> dict[str, int]:
    conn = connect_sqlite(db_path)
    geocoder = WardDistrictGeocoder(use_network=use_network, delay_seconds=1.0)
    try:
        ensure_columns(conn)

        san_rows = conn.execute(
            "SELECT MaSan, DiaChi FROM San ORDER BY MaSan"
        ).fetchall()
        for row in san_rows:
            lat, lon = geocoder.resolve(row["DiaChi"])
            conn.execute(
                "UPDATE San SET ViDo = ?, KinhDo = ? WHERE MaSan = ?",
                (lat, lon, row["MaSan"]),
            )

        kh_rows = conn.execute(
            "SELECT MaKhach, Diachi FROM KhachHang ORDER BY MaKhach"
        ).fetchall()
        for row in kh_rows:
            lat, lon = geocoder.resolve(row["Diachi"])
            conn.execute(
                "UPDATE KhachHang SET ViDo = ?, KinhDo = ? WHERE MaKhach = ?",
                (lat, lon, row["MaKhach"]),
            )

        conn.commit()

        san_total = conn.execute("SELECT COUNT(*) FROM San").fetchone()[0]
        san_done = conn.execute(
            "SELECT COUNT(*) FROM San WHERE ViDo IS NOT NULL AND KinhDo IS NOT NULL"
        ).fetchone()[0]
        kh_total = conn.execute("SELECT COUNT(*) FROM KhachHang").fetchone()[0]
        kh_done = conn.execute(
            "SELECT COUNT(*) FROM KhachHang WHERE ViDo IS NOT NULL AND KinhDo IS NOT NULL"
        ).fetchone()[0]
    finally:
        conn.close()

    # Refresh v_ai_san and v_ai_khach_hang views to expose ViDo, KinhDo
    init_ai_schema(db_path)

    stats = {
        "san_total": int(san_total),
        "san_populated": int(san_done),
        "khach_hang_total": int(kh_total),
        "khach_hang_populated": int(kh_done),
        "unique_geo_keys": len(geocoder.geo_cache),
        "network_calls": geocoder.network_calls,
        "cache_hits": geocoder.cache_hits,
        "fallback_hits": geocoder.fallback_hits,
    }
    print("\n=== POPULATE COORDINATES SUMMARY ===")
    print(f"San        : {stats['san_populated']}/{stats['san_total']} populated")
    print(
        f"KhachHang  : {stats['khach_hang_populated']}/{stats['khach_hang_total']} populated"
    )
    print(
        f"Geo cache  : {stats['unique_geo_keys']} unique (ward, district, province) keys | "
        f"Nominatim calls={stats['network_calls']} | cache_hits={stats['cache_hits']} | "
        f"fallback_hits={stats['fallback_hits']}"
    )
    return stats


if __name__ == "__main__":
    populate_database(DB_PATH, use_network=True)
