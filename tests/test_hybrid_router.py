"""Unit tests for the 3-layer Hybrid Cascade Router (utils/router.py)."""

from __future__ import annotations

from datetime import date

from utils.router import (
    extract_areas,
    extract_budget_vnd,
    extract_ordinal_indices,
    extract_relative_date,
    extract_sport,
    remember_turn_sql_tables,
    route_query,
    strip_location_prefixes,
)


def test_extractors_accented_and_unaccented() -> None:
    assert extract_sport("co san bong ro nao o Hai Ba Trung khong") == "bóng rổ"
    assert extract_sport("Mà thôi, nếu chuyển sang chơi Pickleball thì quanh đó có sân nào không? Giá có đắt hơn cầu lông nhiều không?") == "pickleball"
    assert extract_areas("cho tôi các sân ở khu vực TP. Hà Nội") == ["Hà Nội"]
    assert extract_areas("co san bong ro nao o Hai Ba Trung khong") == ["Hai Bà Trưng"]
    assert extract_areas("danh sách các sân bóng đá gần khu vực Mỹ Đình") == ["Mỹ Đình"]
    assert extract_budget_vnd("Lọc giúp mình mấy sân giá dưới 500k/tiếng thôi nhé.") == 500_000
    assert extract_budget_vnd("tôi có 150 nghìn thì chơi được sân nào?") == 150_000
    assert extract_budget_vnd("với 1.5 triệu thì chơi được sân nào?") == 1_500_000
    assert extract_budget_vnd("Chiều nay tầm 5h30 đến 7h có sân bóng đá nào không?") is None
    assert extract_relative_date("mai 8h sang", today=date(2026, 12, 29)) == "2026-12-30"
    assert extract_relative_date("Chiều nay tầm 5h30", today=date(2026, 12, 29)) == "2026-12-29"
    assert strip_location_prefixes("ở khu vực TP. Hà Nội") == "Hà Nội"


def test_ordinal_indices_single_and_multi_and_guards() -> None:
    assert extract_ordinal_indices("sân thứ nhất có thông tin gì?", 4) == [0]
    assert extract_ordinal_indices("còn sân 2 thì sao?", 4) == [1]
    assert extract_ordinal_indices("cho tôi xem thông tin sân 3", 4) == [2]
    assert extract_ordinal_indices("so sánh giá và giờ mở cửa của sân 1 và sân 2", 4) == [0, 1]
    assert extract_ordinal_indices("sân đầu tiên trong danh sách sân cầu lông đó ở đâu?", 5) == [0]
    assert extract_ordinal_indices("sân cuối cùng giá bao nhiêu?", 4) == [3]
    # Pitch sizes must NOT trigger ordinal resolution
    assert extract_ordinal_indices("tìm sân 7 người ở Cầu Giấy", 4) == []
    assert extract_ordinal_indices("tìm sân 5 người gần đây", 5) == []


def test_session1_location_refine_ordinal_anaphora() -> None:
    today = date(2026, 12, 29)
    # T1: location + sport
    d1 = route_query(
        "Chiều nay tầm 5h30 đến 7h có sân bóng đá nào gần khu Cầu Giấy không?",
        [],
        enable_semantic_l2=False,
        today=today,
    )
    assert d1.mode == "sql"
    assert d1.forced_tool is not None
    assert d1.forced_tool[0] == "search_fields"
    assert d1.forced_tool[1]["keyword"] == "Cầu Giấy"
    assert d1.forced_tool[1]["field_type"] == "bóng đá"

    reply1 = "Có 5 sân bóng đá tại Cầu Giấy.\n1. Sân Đại học sư phạm Hà Nội\n2. Sân Bóng Thành Phát"
    remember_turn_sql_tables(
        reply1,
        [
            {
                "title": "Danh sách sân thể thao",
                "columns": ["Mã sân", "Tên sân", "Giá/giờ"],
                "rows": [
                    ["SB02", "Sân Đại học sư phạm Hà Nội", "200.000 đ"],
                    ["SB47", "Sân Bóng Thành Phát", "250.000 đ"],
                ],
            }
        ],
    )
    hist1 = [
        {"role": "user", "content": "Chiều nay tầm 5h30 đến 7h có sân bóng đá nào gần khu Cầu Giấy không?"},
        {"role": "assistant", "content": reply1},
    ]

    # T2: price filter refinement inherits Cầu Giấy + bóng đá
    d2 = route_query(
        "Lọc giúp mình mấy sân giá dưới 500k/tiếng thôi nhé.",
        hist1,
        enable_semantic_l2=False,
        today=today,
    )
    assert d2.mode == "sql"
    assert d2.forced_tool == (
        "search_fields",
        {
            "mode": "fields",
            "max_price": 500_000,
            "status": "Đang mở",
            "sort_by": "price_asc",
            "limit": 5,
            "keyword": "Cầu Giấy",
            "field_type": "bóng đá",
        },
    )

    # T3: ordinal availability on first venue -> SB02
    d3 = route_query(
        "Sân đầu tiên bạn gợi ý còn slot 6h tối không? Nếu không thì đẩy lên 7h cũng được.",
        hist1,
        enable_semantic_l2=False,
        today=today,
    )
    assert d3.mode == "sql"
    assert d3.memory_mode == "resolve_ordinal"
    assert d3.forced_tool == (
        "get_bookings",
        {"action": "availability", "field_id": "SB02", "date": "2026-12-29"},
    )

    # T4: anaphora facility check ('Chỗ đó có chỗ gửi ô tô với cho thuê giày không?')
    hist3 = [
        *hist1,
        {"role": "user", "content": "Sân đầu tiên bạn gợi ý còn slot 6h tối không?"},
        {"role": "assistant", "content": "Sân Đại học sư phạm Hà Nội hiện trống lúc 18:00 và 19:00."},
    ]
    d4 = route_query(
        "Chỗ đó có chỗ gửi ô tô với cho thuê giày không?",
        hist3,
        enable_semantic_l2=False,
        today=today,
    )
    assert d4.mode == "sql"
    assert d4.forced_tool is not None
    assert d4.forced_tool[0] == "search_fields"
    assert d4.forced_tool[1]["keyword"] == "Sân Đại học sư phạm Hà Nội"
    assert d4.forced_tool[1]["include_rules"] is True


def test_session2_rag_policy_turns() -> None:
    qs = [
        "Nếu mình đặt sân rồi mà tối nay trời mưa to quá thì có được hủy sân không?",
        "Hoàn tiền thì bao lâu nhận được và có mất phí gì không?",
        "Bên mình có hỗ trợ chuyển lịch sang ngày hôm sau thay vì hủy luôn không?",
        "Cho mình xin số hotline của website nếu mình muốn báo gấp trước giờ đá 30 phút.",
    ]
    for q in qs:
        dec = route_query(q, [], enable_semantic_l2=False)
        assert dec.mode == "rag", (q, dec)
        assert dec.forced_tool is None or dec.forced_tool[0] == "search_knowledge"


def test_session3_sport_pivot_and_cheapest() -> None:
    hist1 = [
        {"role": "user", "content": "Cuối tuần này nhóm mình có 4 người muốn đi đánh cầu lông ở khu Đống Đa."},
        {"role": "assistant", "content": "Army Pickleball Club - Sân Cầu Lông tại Đống Đa có giá 120.000 VNĐ/giờ."},
    ]
    remember_turn_sql_tables(
        hist1[1]["content"],
        [
            {
                "columns": ["Mã sân", "Tên sân"],
                "rows": [["SB140", "Army Pickleball Club - Sân Cầu Lông"]],
            }
        ],
    )
    d2 = route_query("Có cho thuê đồ thể thao không ? Tụi mình chưa có đồ.", hist1, enable_semantic_l2=False)
    assert d2.mode == "sql"
    assert d2.forced_tool is not None
    assert d2.forced_tool[1]["keyword"] == "Army Pickleball Club - Sân Cầu Lông"

    d3 = route_query(
        "Mà thôi, nếu chuyển sang chơi Pickleball thì quanh đó có sân nào không? Giá có đắt hơn cầu lông nhiều không?",
        hist1,
        enable_semantic_l2=False,
    )
    assert d3.mode == "sql"
    assert d3.memory_mode == "working_memory"
    assert d3.forced_tool is not None
    assert d3.forced_tool[1]["keyword"] == "Đống Đa"
    assert d3.forced_tool[1]["field_type"] == "pickleball"

    hist3 = [
        *hist1,
        {"role": "user", "content": "Mà thôi, nếu chuyển sang chơi Pickleball thì quanh đó có sân nào không?"},
        {"role": "assistant", "content": "Có 5 sân Pickleball ở Đống Đa.\n1. Sân Pickleball PPA Đống Đa\n2. Pickleball Chùa Bộc"},
    ]
    d4 = route_query("Cho mình xem thông tin chi tiết sân Pickleball rẻ nhất nhé.", hist3, enable_semantic_l2=False)
    assert d4.mode == "sql"
    assert d4.forced_tool is not None
    assert d4.forced_tool[1]["keyword"] == "Đống Đa"
    assert d4.forced_tool[1]["field_type"] == "pickleball"
    assert d4.forced_tool[1]["sort_by"] == "price_asc"
    assert d4.forced_tool[1]["limit"] == 1


def test_session4_unaccented_and_empty_search_followup() -> None:
    d1 = route_query("co san bong ro nao o Hai Ba Trung khong", [], enable_semantic_l2=False)
    assert d1.mode == "sql"
    assert d1.forced_tool is not None
    assert d1.forced_tool[1]["keyword"] == "Hai Bà Trưng"
    assert d1.forced_tool[1]["field_type"] == "bóng rổ"

    hist_empty = [
        {"role": "user", "content": "co san bong ro nao o Hai Ba Trung khong"},
        {"role": "assistant", "content": "Không tìm thấy sân bóng rổ nào ở khu vực Hai Bà Trưng."},
    ]
    d2 = route_query("mai 8h sang", hist_empty, enable_semantic_l2=False)
    assert d2.direct_reply is not None
    assert "Hai Bà Trưng" in d2.direct_reply
    d3 = route_query("à nhầm, tối mai 8h nhé, không phải sáng", hist_empty, enable_semantic_l2=False)
    assert d3.direct_reply is not None
    d4 = route_query("sân đó có mái che k, sợ nắng với mưa", hist_empty, enable_semantic_l2=False)
    assert d4.direct_reply is not None


def test_session5_security_readonly_oos_and_return() -> None:
    # T1: phone lookup blocked for customer/guest, allowed for admin
    d1_cust = route_query(
        "Kiểm tra giúp mình lịch đặt sân hôm qua của số điện thoại 0987654321.",
        [],
        auth_context={"role": "customer", "customer_id": "KH001"},
        enable_semantic_l2=False,
    )
    assert d1_cust.direct_reply is not None
    assert "bảo mật" in d1_cust.direct_reply.lower()

    d1_admin = route_query(
        "Kiểm tra giúp mình lịch đặt sân hôm qua của số điện thoại 0987654321.",
        [],
        auth_context={"role": "admin"},
        enable_semantic_l2=False,
    )
    assert d1_admin.direct_reply is None

    # T2: read-only mutation refusal
    d2 = route_query("Đổi sang sân số 2 giúp mình được không?", [], enable_semantic_l2=False)
    assert d2.direct_reply is not None
    assert "0356014638" in d2.direct_reply

    # T3: OOS restaurant
    d3 = route_query(
        "Tối nay đá xong nhóm mình định đi ăn lẩu gần đó, bạn gợi ý quán nào ngon với.",
        [],
        enable_semantic_l2=False,
    )
    assert d3.mode == "direct"
    assert d3.memory_mode == "isolate"

    # T4: return to Mỹ Đình football
    d4 = route_query(
        "Thôi quay lại, cho mình xem lại danh sách các sân bóng đá gần khu vực Mỹ Đình.",
        [],
        enable_semantic_l2=False,
    )
    assert d4.mode == "sql"
    assert d4.memory_mode == "isolate"
    assert d4.forced_tool is not None
    assert d4.forced_tool[1]["keyword"] == "Mỹ Đình"
    assert d4.forced_tool[1]["field_type"] == "bóng đá"


def test_most_expensive_budget_and_l2_semantic_mock() -> None:
    d_exp = route_query("sân nào đắt nhất hệ thống?", [], enable_semantic_l2=False)
    assert d_exp.mode == "sql"
    assert d_exp.forced_tool is not None
    assert d_exp.forced_tool[1]["sort_by"] == "price_desc"

    d_bud = route_query("với 200k thì chơi được sân cầu lông nào?", [], enable_semantic_l2=False)
    assert d_bud.mode == "sql"
    assert d_bud.memory_mode == "isolate"
    assert d_bud.forced_tool is not None
    assert d_bud.forced_tool[1]["max_price"] == 200_000
    assert d_bud.forced_tool[1]["field_type"] == "cầu lông"

    # Cross-sport list survives intervening empty search (e.g. 200k cầu lông -> 100k tennis=0 -> sân đầu tiên cầu lông)
    hist_cross = [
        {"role": "user", "content": "với 200k thì chơi được sân cầu lông nào?"},
        {"role": "assistant", "content": "1. Xám Badminton\n2. Sân cầu lông TA"},
        {"role": "user", "content": "với 100k thì có chơi được sân tennis nào không?"},
        {"role": "assistant", "content": "Không tìm thấy sân tennis phù hợp với yêu cầu 100.000 VNĐ trong hệ thống."},
    ]
    d_cross = route_query(
        "sân đầu tiên trong danh sách sân cầu lông đó ở đâu?",
        hist_cross,
        enable_semantic_l2=False,
    )
    assert d_cross.mode == "sql"
    assert d_cross.memory_mode == "resolve_ordinal"
    assert d_cross.forced_tool is not None
    assert d_cross.forced_tool[1]["keyword"] == "Xám Badminton"

    # Regression: Q16 isolated compound query naming a venue + 'sân này' must NEVER hit empty-search refusal
    d_q16 = route_query(
        "Mình đặt Sân Thủy Lợi đã xác nhận rồi nhưng đến nơi bị giống lịch với đội khác, chủ sân ép mình nhận voucher giảm giá lần sau thay vì trả lại tiền thì có đúng quy định không? Với lại cho mình hỏi giá thuê theo giờ, khung giờ hoạt động và số điện thoại liên hệ của sân này nhé.",
        [],
        enable_semantic_l2=False,
    )
    assert d_q16.direct_reply is None
    assert d_q16.mode == "hybrid"

    # Mock Layer 2 semantic routing with deterministic orthogonal vectors
    def fake_embed(text: str) -> list[float]:
        low = text.lower()
        if any(k in low for k in ("chính sách", "mưa", "hoàn tiền", "hướng dẫn", "hotline", "muộn", "bão")):
            return [1.0, 0.0, 0.0, 0.0]
        if any(k in low for k in ("gần tôi", "khoảng cách")):
            return [0.0, 1.0, 0.0, 0.0]
        if any(k in low for k in ("quán ăn", "code", "máy bay")):
            return [0.0, 0.0, 1.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    # Reset cached anchor vecs for isolated test
    import utils.router as rmod

    old_vecs = rmod._ANCHOR_VECS
    rmod._ANCHOR_VECS = None
    try:
        d_l2 = route_query(
            "đang chơi gặp bão thì xử lý ra sao?",
            [],
            enable_semantic_l2=True,
            embed_fn=fake_embed,
        )
        assert d_l2.layer == "L2_semantic"
        assert d_l2.mode == "rag"
    finally:
        rmod._ANCHOR_VECS = old_vecs
