from __future__ import annotations

from typing import Any

SEARCH_KNOWLEDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": (
            "Tra cứu chính sách, điều khoản, quy định, hướng dẫn sử dụng ALObooking.com "
            "(đặt cọc, thanh toán, hủy/đổi lịch, hoàn tiền, đến muộn, thời tiết, bảo mật, "
            "khiếu nại, đối soát, tài liệu nội bộ). Viết `query` độc lập nếu hỏi nối tiếp."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Câu hỏi tra cứu độc lập bằng tiếng Việt CÓ DẤU đầy đủ, ngắn gọn.",
                },
                "audience": {
                    "type": "string",
                    "enum": ["khach_hang", "chu_san", "chung"],
                    "description": "Tùy chọn: nhóm đối tượng tài liệu.",
                },
            },
            "required": ["query"],
        },
    },
}

SEARCH_FIELDS_TOOL = {
    "type": "function",
    "function": {
        "name": "search_fields",
        "description": (
            "Tra cứu sân thực tế: tìm sân/nội quy riêng (`mode='fields'`), loại sân (`field_types`), "
            "vé tháng (`passes`), sự kiện sắp tới (`events`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["fields", "field_types", "passes", "events"],
                    "description": "Mặc định 'fields'.",
                },
                "keyword": {
                    "type": "string",
                    "description": "Tên/mã sân (vd SB01), địa chỉ hoặc dịch vụ.",
                },
                "field_type": {
                    "type": "string",
                    "description": "Loại sân có dấu (bóng đá, cầu lông, pickleball, tennis).",
                },
                "max_price": {
                    "type": "integer",
                    "description": "Giá tối đa/giờ (VNĐ).",
                },
                "status": {
                    "type": "string",
                    "description": "Trạng thái (Đang mở, Đã đóng, TT05, TT06).",
                },
                "include_rules": {
                    "type": "boolean",
                    "description": "Chỉ đặt true khi hỏi nội quy riêng của sân.",
                },
                "include_events": {
                    "type": "boolean",
                    "description": "Chỉ đặt true khi hỏi sự kiện của sân.",
                },
                "days_ahead": {
                    "type": "integer",
                    "description": "Số ngày tới cho mode='events' (mặc định 7, tối đa 31).",
                },
                "date_from": {
                    "type": "string",
                    "description": "Ngày bắt đầu (YYYY-MM-DD) cho mode='events'.",
                },
                "date_to": {
                    "type": "string",
                    "description": "Ngày kết thúc (YYYY-MM-DD) cho mode='events'.",
                },
                "sort_by": {
                    "type": "string",
                    "enum": ["price_asc", "price_desc"],
                    "description": "Sắp xếp kết quả ('price_asc' rẻ nhất, 'price_desc' đắt nhất).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số kết quả tối đa (mặc định 5, tối đa 10).",
                },
            },
        },
    },
}

GET_BOOKINGS_TOOL = {
    "type": "function",
    "function": {
        "name": "get_bookings",
        "description": (
            "Tra cứu đặt sân: lịch trống (`availability`), lịch sử (`history`), "
            "chi tiết 1 phiếu (`detail`), hoặc thống kê (`stats`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["history", "detail", "stats", "availability"],
                    "description": "Chế độ tra cứu.",
                },
                "field_id": {
                    "type": "string",
                    "description": "Mã/tên sân (cho availability).",
                },
                "date": {
                    "type": "string",
                    "description": "Ngày YYYY-MM-DD (cho availability).",
                },
                "customer_id": {
                    "type": "string",
                    "description": "Mã KH (vd KH001). Khách hàng bỏ trống; admin bỏ trống xem toàn hệ thống.",
                },
                "booking_id": {
                    "type": "string",
                    "description": "Mã phiếu (vd PD001, cho detail).",
                },
                "status": {
                    "type": "string",
                    "description": "Trạng thái phiếu (TT01, TT02, Đã đặt, Hủy...).",
                },
                "date_from": {"type": "string", "description": "Từ ngày YYYY-MM-DD."},
                "date_to": {"type": "string", "description": "Đến ngày YYYY-MM-DD."},
                "limit": {
                    "type": "integer",
                    "description": "Số phiếu tối đa (mặc định 5).",
                },
            },
            "required": ["action"],
        },
    },
}

SEARCH_CUSTOMER_TOOL = {
    "type": "function",
    "function": {
        "name": "search_customer",
        "description": (
            "Tra cứu hồ sơ khách hàng. Nếu khách hàng xem hồ sơ của chính mình, BỎ TRỐNG mọi tham số."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Tên, email, địa chỉ hoặc mã KH.",
                },
                "customer_id": {
                    "type": "string",
                    "description": "Mã KH chính xác (vd KH001).",
                },
                "phone": {"type": "string", "description": "Số điện thoại."},
                "limit": {
                    "type": "integer",
                    "description": "Số kết quả tối đa (mặc định 5).",
                },
            },
        },
    },
}

GET_OWNER_INFO_TOOL = {
    "type": "function",
    "function": {
        "name": "get_owner_info",
        "description": (
            "Tra cứu dữ liệu CHỦ SÂN: hồ sơ/danh sách (`profile`), sân (`fields`), "
            "lịch đặt (`bookings`), chi tiết phiếu (`detail`), doanh thu (`stats`). "
            "Chủ sân bỏ trống `ma_chu_san`; Admin có thể truyền `ma_chu_san` (vd MCS01) hoặc bỏ trống `profile` để xem danh sách chủ sân."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["profile", "fields", "bookings", "detail", "stats"],
                    "description": "Chế độ tra cứu chủ sân.",
                },
                "ma_chu_san": {
                    "type": "string",
                    "description": "Mã chủ sân (CHỈ Admin được truyền, vd MCS01; Chủ sân bỏ trống).",
                },
                "keyword": {"type": "string", "description": "Lọc tên chủ sân, tên/địa chỉ sân."},
                "field_id": {"type": "string", "description": "Lọc theo mã/tên sân."},
                "booking_id": {
                    "type": "string",
                    "description": "Mã phiếu (cho detail).",
                },
                "status": {"type": "string", "description": "Trạng thái sân/phiếu."},
                "date_from": {"type": "string", "description": "Từ ngày YYYY-MM-DD."},
                "date_to": {"type": "string", "description": "Đến ngày YYYY-MM-DD."},
                "limit": {
                    "type": "integer",
                    "description": "Số kết quả tối đa (mặc định 5).",
                },
            },
            "required": ["action"],
        },
    },
}

TIM_SAN_GAN_NHAT_TOOL = {
    "type": "function",
    "function": {
        "name": "tim_san_gan_nhat",
        "description": (
            "Tìm sân đang mở GẦN VỊ TRÍ khách hàng đang đăng nhập nhất (lọc dịch vụ, loại sân, khung giờ trống). "
            "Nếu hỏi 'chơi cùng giờ' không nêu giờ cụ thể, bỏ trống gio_bat_dau/gio_ket_thuc."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dich_vu": {
                    "type": "string",
                    "description": "Dịch vụ cần có (vd: tổ chức giải đấu, thuê giày).",
                },
                "loai_san": {
                    "type": "string",
                    "description": "Loại sân có dấu (bóng đá, cầu lông, pickleball...).",
                },
                "ngay": {
                    "type": "string",
                    "description": "Ngày YYYY-MM-DD (mặc định hôm nay).",
                },
                "gio_bat_dau": {
                    "type": "string",
                    "description": "Giờ bắt đầu HH:MM (bỏ trống = hiện tại).",
                },
                "gio_ket_thuc": {
                    "type": "string",
                    "description": "Giờ kết thúc HH:MM (bỏ trống = +1h).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số sân gần nhất (mặc định 5, tối đa 10).",
                },
                "che_do": {
                    "type": "string",
                    "enum": ["gan_toi", "gan_nhau"],
                    "description": "Mặc định 'gan_toi' (gần vị trí khách); dùng 'gan_nhau' khi hỏi cụm sân nằm sát nhau nhất.",
                },
            },
        },
    },
}

TOOLS = [
    SEARCH_KNOWLEDGE_TOOL,
    SEARCH_FIELDS_TOOL,
    GET_BOOKINGS_TOOL,
    SEARCH_CUSTOMER_TOOL,
    GET_OWNER_INFO_TOOL,
    TIM_SAN_GAN_NHAT_TOOL,
]


def get_tools_for_route(
    route_hint: str,
    auth_context: dict[str, Any] | None = None,
    *,
    include_nearest: bool = False,
    include_customer: bool = True,
) -> list[dict[str, Any]]:
    """Return minimal tool schemas scoped strictly by route, RBAC role, and query intent."""
    if route_hint == "direct":
        return []
    if route_hint == "rag":
        return [SEARCH_KNOWLEDGE_TOOL]

    role = (
        str(auth_context.get("role") or "").strip().lower()
        if isinstance(auth_context, dict)
        else ""
    )
    if role in {"chu_san", "owner"}:
        sql_tools = [GET_OWNER_INFO_TOOL, SEARCH_FIELDS_TOOL]
    elif role == "admin":
        sql_tools = [
            SEARCH_FIELDS_TOOL,
            GET_BOOKINGS_TOOL,
            SEARCH_CUSTOMER_TOOL,
            GET_OWNER_INFO_TOOL,
        ]
        if include_nearest:
            sql_tools.append(TIM_SAN_GAN_NHAT_TOOL)
    elif role == "customer":
        sql_tools = [SEARCH_FIELDS_TOOL, GET_BOOKINGS_TOOL]
        if include_customer:
            sql_tools.append(SEARCH_CUSTOMER_TOOL)
        if include_nearest:
            sql_tools.append(TIM_SAN_GAN_NHAT_TOOL)
    else:
        # Guest: public catalog & availability only
        sql_tools = [SEARCH_FIELDS_TOOL, GET_BOOKINGS_TOOL]

    if route_hint == "hybrid":
        return [SEARCH_KNOWLEDGE_TOOL, *sql_tools]
    return sql_tools
