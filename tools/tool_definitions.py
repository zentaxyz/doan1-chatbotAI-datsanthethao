SEARCH_KNOWLEDGE_TOOL = {
    "type": "function",
    "function": {
        "name": "search_knowledge",
        "description": (
            "Tra cứu điều khoản, chính sách, quy định CHUNG của nền tảng ALObooking.com "
            "(đặt sân, thanh toán, đặt cọc, hủy/đổi lịch, hoàn tiền, đến muộn, thời tiết, "
            "tài khoản, bảo mật, khiếu nại, vai trò website, phí dịch vụ, đối soát). "
            "KHÔNG dùng cho nội quy riêng của 1 sân cụ thể (vd SB01) hay dữ liệu sân/phiếu đặt/khách hàng "
            "(hãy dùng `search_fields` với `include_rules=true` cho nội quy riêng sân). "
            "QUAN TRỌNG: Nếu người dùng hỏi nối tiếp, PHẢI tự viết lại `query` thành câu độc lập."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Câu hỏi tra cứu độc lập, đầy đủ ngữ cảnh (không dùng đại từ mơ hồ như "
                        "'vậy', 'trường hợp đó', 'còn bên kia thì sao')."
                    ),
                },
                "audience": {
                    "type": "string",
                    "enum": ["khach_hang", "chu_san", "chung"],
                    "description": "Tùy chọn: chỉ lọc theo nhóm tài liệu nếu câu hỏi nêu rõ đối tượng.",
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
            "Tra cứu dữ liệu thực tế các sân thể thao trong hệ thống: tìm/liệt kê danh sách sân (`mode='fields'`, mặc định), "
            "xem nội quy riêng của 1 sân cụ thể (`mode='fields'`, `include_rules=true`), "
            "xem danh mục các loại sân (`mode='field_types'`), vé tháng theo tên sân (`mode='passes'`), "
            "hoặc sự kiện sắp tới 5–7 ngày (`mode='events'`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["fields", "field_types", "passes", "events"],
                    "description": (
                        "Mặc định 'fields' để tìm/liệt kê sân cụ thể (kể cả lọc theo loại sân như bóng đá, cầu lông) hoặc xem nội quy riêng của sân. "
                        "Chỉ dùng 'field_types' khi hỏi hệ thống có những loại sân nào; 'passes' khi hỏi vé tháng theo tên sân; 'events' khi hỏi sự kiện sắp tới."
                    ),
                },
                "keyword": {
                    "type": "string",
                    "description": "Tên sân (bắt buộc khi mode='passes'), mã sân (vd SB01), khu vực/địa chỉ hoặc dịch vụ.",
                },
                "field_type": {
                    "type": "string",
                    "description": "Loại sân có dấu tiếng Việt (vd: 'bóng đá', 'cầu lông', 'pickleball', 'tennis'). Dùng cùng mode='fields'.",
                },
                "max_price": {
                    "type": "integer",
                    "description": "Giá thuê tối đa theo giờ (VNĐ).",
                },
                "status": {
                    "type": "string",
                    "description": "Trạng thái sân (vd: 'Đang mở', 'Đã đóng', 'TT05', 'TT06').",
                },
                "include_rules": {
                    "type": "boolean",
                    "description": "Mặc định false. Chỉ đặt true khi khách hỏi nội quy/điều khoản riêng của sân.",
                },
                "include_events": {
                    "type": "boolean",
                    "description": "Mặc định false. Chỉ đặt true khi khách hỏi sự kiện gắn với sân.",
                },
                "days_ahead": {
                    "type": "integer",
                    "description": "Số ngày tới khi mode='events' (mặc định 7, khoảng 5–7 ngày).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số bản ghi tối đa trả về (mặc định 5, tối đa 10).",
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
            "Tra cứu đặt sân: kiểm tra khung giờ đã đặt/lịch trống của 1 sân theo ngày (`availability`), "
            "lịch sử đặt sân (`history`), chi tiết 1 phiếu kèm thanh toán (`detail`), hoặc thống kê (`stats`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["history", "detail", "stats", "availability"],
                    "description": "Chế độ: availability (lịch trống sân), history (lịch sử), detail (chi tiết 1 phiếu), stats (thống kê).",
                },
                "field_id": {
                    "type": "string",
                    "description": "Mã sân hoặc tên sân (vd SB01, Triều Khúc), bắt buộc khi action='availability'.",
                },
                "date": {
                    "type": "string",
                    "description": "Ngày cần kiểm tra lịch trống (YYYY-MM-DD), bắt buộc khi action='availability'.",
                },
                "customer_id": {
                    "type": "string",
                    "description": "Mã khách hàng (vd KH001). Khách hàng đăng nhập bỏ trống; staff/admin bỏ trống để xem toàn hệ thống.",
                },
                "booking_id": {
                    "type": "string",
                    "description": "Mã phiếu đặt sân (vd PD001), bắt buộc khi action='detail'.",
                },
                "status": {
                    "type": "string",
                    "description": "Lọc trạng thái phiếu (vd: Đã đặt, Chờ duyệt, Hủy, TT01, TT02).",
                },
                "date_from": {
                    "type": "string",
                    "description": "Ngày sử dụng từ (YYYY-MM-DD).",
                },
                "date_to": {
                    "type": "string",
                    "description": "Ngày sử dụng đến (YYYY-MM-DD).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số phiếu tối đa khi action='history' (mặc định 5, tối đa 10).",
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
            "Tra cứu hồ sơ khách hàng thực tế trong hệ thống theo mã khách, tên hoặc số điện thoại. "
            "Nếu khách hàng đang đăng nhập muốn xem hồ sơ của chính mình, BỎ TRỐNG tất cả tham số (không điền keyword)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Từ khóa tên, email, địa chỉ hoặc mã khách.",
                },
                "customer_id": {
                    "type": "string",
                    "description": "Mã khách hàng chính xác (vd: KH001).",
                },
                "phone": {
                    "type": "string",
                    "description": "Số điện thoại khách hàng.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số khách tối đa trả về (mặc định 5, tối đa 10).",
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
            "Công cụ nội bộ dành riêng cho CHỦ SÂN đã đăng nhập để tra cứu dữ liệu thuộc phạm vi quản lý của chính mình: "
            "thông tin hồ sơ cá nhân chủ sân (`action='profile'`), danh sách sân thuộc quản lý (`action='fields'`), "
            "lịch đặt sân của các sân mình sở hữu (`action='bookings'`), chi tiết 1 phiếu đặt thuộc sân của mình (`action='detail'`), "
            "hoặc thống kê doanh thu/số phiếu (`action='stats'`). "
            "Mã chủ sân luôn do hệ thống xác thực tự áp đặt, không cần truyền mã chủ sân."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["profile", "fields", "bookings", "detail", "stats"],
                    "description": (
                        "Chế độ: profile (hồ sơ chủ sân), fields (danh sách sân của chủ sân), "
                        "bookings (phiếu đặt sân của các sân mình sở hữu), detail (chi tiết 1 phiếu), "
                        "stats (thống kê số phiếu và doanh thu)."
                    ),
                },
                "keyword": {
                    "type": "string",
                    "description": "Từ khóa lọc tên sân/địa chỉ khi action='fields'.",
                },
                "field_id": {
                    "type": "string",
                    "description": "Mã sân hoặc tên sân để lọc khi action='bookings'.",
                },
                "booking_id": {
                    "type": "string",
                    "description": "Mã phiếu đặt sân (vd PD007), bắt buộc khi action='detail'.",
                },
                "status": {
                    "type": "string",
                    "description": "Lọc theo trạng thái sân hoặc trạng thái phiếu.",
                },
                "date_from": {
                    "type": "string",
                    "description": "Ngày sử dụng từ (YYYY-MM-DD).",
                },
                "date_to": {
                    "type": "string",
                    "description": "Ngày sử dụng đến (YYYY-MM-DD).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số bản ghi tối đa trả về (mặc định 5, tối đa 10).",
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
            "Tìm các sân thể thao đang mở GẦN VỊ TRÍ CỦA KHÁCH HÀNG ĐANG ĐĂNG NHẬP nhất "
            "(tính khoảng cách thực tế theo tọa độ địa chỉ tài khoản, KHÔNG tự bịa tọa độ). "
            "Hỗ trợ lọc theo dịch vụ (vd: 'tổ chức giải đấu', 'thuê giày'), loại sân (vd: 'bóng đá', 'cầu lông', 'pickleball'), "
            "ngày và khung giờ trống. Nếu khách hỏi 'chơi cùng giờ' mà không nêu giờ cụ thể, bỏ trống gio_bat_dau/gio_ket_thuc "
            "để hệ thống tự kiểm tra từ giờ hiện tại đến +1 giờ."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dich_vu": {
                    "type": "string",
                    "description": "Tên dịch vụ cần có tại sân (vd: 'tổ chức giải đấu', 'thuê giày', 'thuê trọng tài').",
                },
                "loai_san": {
                    "type": "string",
                    "description": "Loại sân có dấu tiếng Việt (vd: 'bóng đá', 'cầu lông', 'pickleball', 'tennis').",
                },
                "ngay": {
                    "type": "string",
                    "description": "Ngày cần chơi (YYYY-MM-DD). Bỏ trống để mặc định hôm nay.",
                },
                "gio_bat_dau": {
                    "type": "string",
                    "description": "Giờ bắt đầu chơi (HH:MM). Bỏ trống để mặc định giờ hiện tại.",
                },
                "gio_ket_thuc": {
                    "type": "string",
                    "description": "Giờ kết thúc chơi (HH:MM). Bỏ trống để mặc định +1 giờ từ giờ bắt đầu.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Số sân gần nhất cần trả về (mặc định 5, tối đa 10).",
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
