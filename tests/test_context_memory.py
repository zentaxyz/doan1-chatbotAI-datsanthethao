"""Unit tests for the 3-layer Anti-Context-Pollution memory engine."""

from __future__ import annotations

from utils.context_memory import (
    extract_working_memory,
    format_working_memory_prompt,
    select_relevant_history,
    should_isolate_topic,
)


def test_layer1_topic_shift_isolation() -> None:
    # Standalone new topic -> isolate
    assert (
        should_isolate_topic(
            "Cho tôi xem các sân tennis ở khu vực Cầu Giấy",
            is_self_contained=True,
        )
        is True
    )
    # Summary or historical reference -> DO NOT isolate
    assert (
        should_isolate_topic(
            "Tóm tắt giúp mình tất cả thông tin chính đã hỏi từ đầu đến giờ",
            is_self_contained=True,
        )
        is False
    )
    assert (
        should_isolate_topic(
            "Quay lại sân đầu tiên mình hỏi lúc nãy, địa chỉ là gì?",
            is_self_contained=True,
        )
        is False
    )
    # Follow-up -> DO NOT isolate
    assert (
        should_isolate_topic("Thế còn Sân Văn Phú thì sao?", is_self_contained=False)
        is False
    )
    # Implicit budget check & short comparison -> DO NOT isolate
    assert (
        should_isolate_topic("Sân Văn Phú có đủ tiền không?", is_self_contained=True)
        is False
    )
    assert (
        should_isolate_topic("Sân nào rẻ hơn?", is_self_contained=True)
        is False
    )


def test_layer2_structured_working_memory() -> None:
    history = [
        {
            "role": "user",
            "content": "Nhóm mình có ngân sách tối đa 250.000 đồng/giờ, muốn hỏi Sân Đại học sư phạm Hà Nội",
        },
        {
            "role": "assistant",
            "content": "Sân Đại học sư phạm Hà Nội (SB02) có giá 200.000 đồng/giờ, mở cửa 5:00 - 00:00, SĐT 0856860456.",
        },
        {"role": "user", "content": "Thế còn Sân Văn Phú thì sao?"},
        {
            "role": "assistant",
            "content": "Sân Văn Phú (SB07) có giá 300.000 đồng/giờ, mở cửa 8:00 - 23:45.",
        },
    ]
    mem = extract_working_memory(history)
    assert "250.000" in mem["ngan_sach"]
    assert len(mem["san_da_hoi"]) == 2
    assert mem["san_da_hoi"][0]["gia"] == "200.000 đồng/giờ"
    assert mem["san_da_hoi"][0]["sdt"] == "0856860456"
    rendered = format_working_memory_prompt(mem)
    assert "250.000" in rendered
    assert "Sân Văn Phú" in rendered


def test_layer3_relevant_history_retrieval_preserves_order() -> None:
    # Build 6 turns: turn 0 is about Golf Long Bien, turns 1-3 are filler, turns 4-5 are latest
    history = [
        {"role": "user", "content": "Hỏi Sân Golf Long Biên"},
        {"role": "assistant", "content": "Sân Golf Long Biên hủy trước 48 giờ"},
        {"role": "user", "content": "Chính sách hoàn tiền"},
        {"role": "assistant", "content": "Hoàn tiền từ 3 đến 7 ngày làm việc"},
        {"role": "user", "content": "Tìm sân cầu lông Cầu Giấy"},
        {"role": "assistant", "content": "Có 2 sân cầu lông Cầu Giấy"},
        {"role": "user", "content": "Hotline ALObooking"},
        {"role": "assistant", "content": "Hotline 0356014638"},
        {"role": "user", "content": "Tìm sân tennis Hà Đông"},
        {"role": "assistant", "content": "Có 3 sân tennis Hà Đông"},
        {"role": "user", "content": "Sân tennis gần tôi"},
        {"role": "assistant", "content": "Mường Thanh Xala cách 2.25km"},
    ]

    # Controlled embed_fn so "Golf Long Biên" has similarity 1.0 with turn 0 and 0.0 with others
    def _fake_embed(text: str) -> list[float]:
        return [1.0, 0.0] if "golf" in text.lower() else [0.0, 1.0]

    selected = select_relevant_history(
        "Quay lại điều kiện hủy của Sân Golf Long Biên lúc nãy",
        history,
        history[-6:],
        recent_keep=2,
        top_k_older=1,
        min_sim=0.72,
        embed_fn=_fake_embed,
    )
    # Must include turn 0 (Golf Long Bien) + latest 2 turns (turns 4 & 5) = 6 messages in chronological order
    assert len(selected) == 6
    assert "Golf Long Biên" in selected[0]["content"]
    assert "tennis Hà Đông" in selected[2]["content"]
    assert "tennis gần tôi" in selected[4]["content"]
