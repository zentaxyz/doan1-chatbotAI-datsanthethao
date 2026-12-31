"""Fast, deterministic unit tests for the RAG + SQL Router in ``ai_model.py``.

Mocks ``ollama.chat`` so tests run offline in < 1s without GPU or Ollama service.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pytest

import ai_model
from tools.tool_executor import SOURCES_DELIMITER


@pytest.fixture(autouse=True)
def _disable_hybrid_cache(monkeypatch):
    """Keep pure router unit tests offline and isolated from live Redis."""
    monkeypatch.setattr(ai_model, "get_hybrid_cache", lambda: None)


class _FakeFunction:
    def __init__(self, name: str, arguments: dict[str, Any]) -> None:
        self.name = name
        self.arguments = arguments


class _FakeToolCall:
    def __init__(self, name: str, arguments: dict[str, Any]) -> None:
        self.function = _FakeFunction(name, arguments)


class _FakeMessage:
    def __init__(
        self,
        content: str = "",
        tool_calls: list[_FakeToolCall] | None = None,
    ) -> None:
        self.role = "assistant"
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "function": {
                        "name": c.function.name,
                        "arguments": c.function.arguments,
                    }
                }
                for c in self.tool_calls
            ]
        return payload


def _make_response(
    content: str = "", tool_calls: list[_FakeToolCall] | None = None
) -> Any:
    return SimpleNamespace(message=_FakeMessage(content=content, tool_calls=tool_calls))


# --------------------------------------------------------------------------- #
# 1. auth_context forwarding & anti-override
# --------------------------------------------------------------------------- #
def test_auth_context_passed_and_llm_cannot_override(monkeypatch):
    app_auth = {"role": "customer", "customer_id": "KH001"}
    captured: list[dict[str, Any]] = []

    responses = iter(
        [
            _make_response(
                tool_calls=[
                    _FakeToolCall(
                        "get_bookings",
                        {"action": "history", "customer_id": "KH002", "role": "admin"},
                    )
                ]
            ),
            _make_response(
                content="Bạn không có quyền xem dữ liệu của khách hàng khác."
            ),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))

    real_execute = ai_model.execute_tool

    def spy_execute(name, arguments, auth_context=None, **kwargs):
        result = real_execute(name, arguments, auth_context=auth_context, **kwargs)
        captured.append(
            {
                "name": name,
                "arguments": arguments,
                "auth_context": auth_context,
                "result": result,
            }
        )
        return result

    monkeypatch.setattr(ai_model, "execute_tool", spy_execute)

    answer = ai_model.chatbot("Cho tôi xem lịch đặt của KH002", auth_context=app_auth)
    assert len(captured) == 1
    assert captured[0]["auth_context"] == app_auth
    tool_json = json.loads(captured[0]["result"])
    assert tool_json["ok"] is False
    assert "Nguồn:" not in answer


# --------------------------------------------------------------------------- #
# 2. Nguồn: boundary — RAG has Nguồn:, SQL never has Nguồn:
# --------------------------------------------------------------------------- #
def test_rag_answer_has_sources_and_history_strips_sources(monkeypatch):
    responses = iter(
        [
            _make_response(
                tool_calls=[
                    _FakeToolCall("search_knowledge", {"query": "thời gian hoàn tiền"})
                ]
            ),
            _make_response(
                content="Thời gian hoàn tiền dự kiến từ 3 đến 7 ngày làm việc."
            ),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Hoàn tiền 3-7 ngày làm việc.{SOURCES_DELIMITER}- KH.pdf (trang 12)"
        ),
    )

    history: list[dict[str, Any]] = []
    answer = ai_model.chatbot("Hoàn tiền mất bao lâu?", history=history)
    assert "\n\nNguồn:\n- KH.pdf (trang 12)" in answer
    assert len(history) == 2
    assert "Nguồn:" not in history[1]["content"]
    assert "3 đến 7 ngày làm việc" in history[1]["content"]


def test_sql_answer_never_appends_sources(monkeypatch):
    responses = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("search_fields", {"keyword": "SB01"})]
            ),
            _make_response(content="Sân bóng Triều Khúc (SB01) đang mở cửa."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: json.dumps(
            {
                "ok": True,
                "data": [{"MaSan": "SB01", "TenSan": "Sân bóng Triều Khúc"}],
                "count": 1,
            },
            ensure_ascii=False,
        ),
    )

    answer = ai_model.chatbot("Tìm thông tin sân SB01")
    assert "SB01" in answer
    assert "Nguồn:" not in answer
    assert SOURCES_DELIMITER not in answer


# --------------------------------------------------------------------------- #
# 3. Selective Fallback: never hijacks SQL / greetings / OOS; triggers for policy
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "message",
    [
        "Tìm sân bóng đá gần Triều Khúc",
        "Xem chi tiết phiếu PD001 giúp tôi",
        "Cho tôi xem lịch sử đặt sân của tôi",
        "Nội quy riêng của sân SB01 là gì?",
        "Hệ thống có những loại sân thể thao nào?",
        "Xin chào bạn",
        "Hôm nay giá xăng RON 95 bao nhiêu?",
    ],
)
def test_fallback_does_not_hijack_sql_greeting_or_oos(monkeypatch, message: str):
    tool_calls_made: list[str] = []
    monkeypatch.setattr(
        ai_model.ollama,
        "chat",
        lambda **kwargs: _make_response(content="Trả lời trực tiếp."),
    )
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: tool_calls_made.append(name) or "{}",
    )

    out = ai_model.chatbot(message)
    assert out == "Trả lời trực tiếp."
    assert "search_knowledge" not in tool_calls_made
    if message in {"Xin chào bạn", "Hôm nay giá xăng RON 95 bao nhiêu?"}:
        assert tool_calls_made == []


def test_sql_fallback_prevents_multiturn_hallucination(monkeypatch):
    executed: list[tuple[str, dict[str, Any], Any]] = []
    responses = iter(
        [
            _make_response(content="Giả định phiếu PD007..."),
            _make_response(content="Chi tiết phiếu PD007: 175.000 VNĐ."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            executed.append((name, args, auth_context))
            or json.dumps({"ok": True, "data": {"MaPhieu": "PD007", "TongTien": 175000}, "count": 1})
        ),
    )

    auth = {"role": "customer", "customer_id": "KH001"}
    ans = ai_model.chatbot("Còn chi tiết phiếu PD007 thì sao?", auth_context=auth)
    assert executed == [("get_bookings", {"action": "detail", "booking_id": "PD007"}, auth)]
    assert "175.000" in ans
    assert "Nguồn:" not in ans


def test_fallback_triggers_for_policy_question_without_unnecessary_rewrite(monkeypatch):
    chat_calls = 0

    def fake_chat(**kwargs):
        nonlocal chat_calls
        chat_calls += 1
        if chat_calls == 1:
            return _make_response(content="Tôi chưa chắc chắn.")
        return _make_response(
            content="Khách hàng đến muộn quá 15 phút không báo trước thì sân có thể bị giải phóng."
        )

    executed: list[tuple[str, dict[str, Any]]] = []
    rewrite_called = False

    def spy_rewrite(msg, hist):
        nonlocal rewrite_called
        rewrite_called = True
        return msg

    monkeypatch.setattr(ai_model.ollama, "chat", fake_chat)
    monkeypatch.setattr(ai_model, "_rewrite_followup_query", spy_rewrite)
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            executed.append((name, args))
            or f"Đến muộn quá 15 phút.{SOURCES_DELIMITER}- KH.pdf (trang 12)"
        ),
    )

    # Empty history -> fallback runs search_knowledge directly; rewrite helper returns original without extra Ollama call
    ans = ai_model.chatbot(
        "Khách hàng đến muộn quá bao nhiêu phút thì bị mất sân?", history=[]
    )
    assert executed == [
        (
            "search_knowledge",
            {"query": "Khách hàng đến muộn quá bao nhiêu phút thì bị mất sân?"},
        )
    ]
    assert rewrite_called is True
    assert chat_calls == 2  # No 3rd Ollama call for rewrite
    assert "\n\nNguồn:\n- KH.pdf (trang 12)" in ans


# --------------------------------------------------------------------------- #
# 4. History trimming & Nguồn: stripping
# --------------------------------------------------------------------------- #
def test_history_trimmed_to_max_turns_and_clean(monkeypatch):
    def fake_chat(**kwargs):
        messages = kwargs["messages"]
        if any(m.get("role") == "tool" for m in messages):
            return _make_response(content="Trả lời có nguồn.")
        return _make_response(
            tool_calls=[_FakeToolCall("search_knowledge", {"query": "quy định"})]
        )

    monkeypatch.setattr(ai_model.ollama, "chat", fake_chat)
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Nội dung{SOURCES_DELIMITER}- doc.pdf (trang 1)"
        ),
    )

    history: list[dict[str, Any]] = []
    for i in range(ai_model.MAX_HISTORY_TURNS + 3):
        ans = ai_model.chatbot(f"Câu hỏi hoàn tiền số {i}?", history=history)
        assert "Nguồn:" in ans

    assert len(history) == ai_model.MAX_HISTORY_TURNS * 2
    assert all("Nguồn:" not in item["content"] for item in history)
    assert history[0]["content"] == "Câu hỏi hoàn tiền số 3?"


# --------------------------------------------------------------------------- #
# 5. Policy-vs-sport-name fallback edge case & single-embedding hybrid search
# --------------------------------------------------------------------------- #
def test_fallback_allows_policy_question_mentioning_sport_field():
    assert (
        ai_model._should_fallback_to_rag("Chính sách hủy đặt sân bóng đá là gì?", [])
        is True
    )
    assert (
        ai_model._should_fallback_to_rag("Quy định hoàn tiền khi đặt sân cầu lông?", [])
        is True
    )
    assert (
        ai_model._should_fallback_to_rag(
            "Nội quy riêng của sân bóng đá SB01 là gì?", []
        )
        is False
    )
    assert ai_model._should_fallback_to_rag("Tìm sân bóng đá đang mở?", []) is False
    assert (
        ai_model._should_fallback_to_rag(
            "Nếu tôi muốn đổi ngày hoặc khung giờ sau khi đã xác nhận thì có được không?",
            [],
        )
        is True
    )
    assert (
        ai_model._should_fallback_to_rag(
            "Chủ sân có được tự cập nhật lịch trống và khóa khung giờ không?", []
        )
        is True
    )
    assert (
        ai_model._should_fallback_to_rag(
            "Thông tin cá nhân của người dùng được bảo vệ như thế nào?", []
        )
        is True
    )
    assert (
        ai_model._should_fallback_to_rag(
            "Kiểm tra lịch trống của sân SB01 vào ngày 2026-10-30 giúp tôi.", []
        )
        is False
    )


def test_search_knowledge_parses_json_str_and_hides_internal_errors(monkeypatch):
    from tools import tool_executor as te

    calls: list[tuple[str, str | None, bool]] = []

    def fake_search(
        query,
        top_k=4,
        audience=None,
        allow_private=False,
        hybrid=True,
        expand=True,
    ):
        calls.append((query, audience, allow_private))
        return [
            {
                "content": "Chu kỳ đối soát 15 ngày.",
                "source": "CHU_SAN.pdf",
                "page": 10,
                "page_end": 10,
                "page_label": "10",
            }
        ]

    monkeypatch.setattr(te, "search_knowledge", fake_search)
    out = te.execute_tool(
        "search_knowledge", '{"query": "chu kỳ đối soát", "audience": "chu_san"}'
    )
    assert calls == [("chu kỳ đối soát", "chu_san", False)]
    assert "Chu kỳ đối soát 15 ngày." in out
    assert SOURCES_DELIMITER in out

    te.execute_tool(
        "search_knowledge",
        {"query": "bảng lương", "audience": "admin"},
        auth_context={"role": "admin"},
    )
    assert calls[-1] == ("bảng lương", "admin", True)

    def broken_search(*args, **kwargs):
        raise RuntimeError("secret internal path C:\\db\\chroma")

    monkeypatch.setattr(te, "search_knowledge", broken_search)
    err_out = te.execute_tool("search_knowledge", {"query": "test"})
    assert "secret internal path" not in err_out
    assert "Không thể tra cứu" in err_out


def test_search_customer_allows_self_placeholder_but_blocks_other_names(monkeypatch):
    from tools import tool_executor as te

    monkeypatch.setattr(
        te,
        "search_customer",
        lambda customer_id=None, **kwargs: [
            {"MaKhach": customer_id, "TenKhach": "Nguyễn Văn An"}
        ],
    )
    auth = {"role": "customer", "customer_id": "KH001"}

    for placeholder in ("tôi", "tên của bạn hoặc số điện thoại của bạn", "hồ sơ cá nhân"):
        ok_res = json.loads(
            te.execute_tool("search_customer", {"keyword": placeholder}, auth_context=auth)
        )
        assert ok_res["ok"] is True
        assert ok_res["data"]["MaKhach"] == "KH001"

    blocked_res = json.loads(
        te.execute_tool("search_customer", {"keyword": "Thắng"}, auth_context=auth)
    )
    assert blocked_res["ok"] is False


def test_hybrid_search_embeds_query_only_once():
    import uuid

    import chromadb

    from functions import knowledge as kn

    class _CountingEmbedder:
        def __init__(self) -> None:
            self.query_calls = 0

        def embed_query(self, query: str) -> list[float]:
            self.query_calls += 1
            return [1.0, 0.0, 0.0, 0.0]

    client = chromadb.EphemeralClient()
    col = client.get_or_create_collection(name=f"single_embed_{uuid.uuid4().hex[:8]}")
    col.add(
        ids=["doc-1", "doc-2"],
        documents=[
            "Chính sách hoàn tiền khi hủy đơn đặt sân hợp lệ trong 3 đến 7 ngày làm việc.",
            "Quy định khách hàng đến muộn quá 15 phút không báo trước.",
        ],
        embeddings=[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ],
        metadatas=[
            {
                "source": "KH.pdf",
                "source_path": "KH.pdf",
                "page": 11,
                "section_id": 1,
                "part": 0,
            },
            {
                "source": "KH.pdf",
                "source_path": "KH.pdf",
                "page": 8,
                "section_id": 2,
                "part": 0,
            },
        ],
    )

    embedder = _CountingEmbedder()
    results = kn.search_knowledge(
        "hoàn tiền hủy đơn",
        top_k=2,
        hybrid=True,
        expand=False,
        min_score=None,
        relative_margin=None,
        collection=col,
        embedder=embedder,  # type: ignore[arg-type]
    )
    assert embedder.query_calls == 1
    assert len(results) >= 1
    assert results[0]["chunk_id"] == "doc-1"


# --------------------------------------------------------------------------- #
# 6. Prompt Caching / Ollama KV Cache Stability
# --------------------------------------------------------------------------- #
def test_ollama_chat_keeps_tools_num_ctx_and_keep_alive_stable_across_all_steps(
    monkeypatch,
):
    recorded_calls: list[dict[str, Any]] = []
    responses = iter(
        [
            SimpleNamespace(
                message=_FakeMessage(
                    tool_calls=[_FakeToolCall("search_fields", {"keyword": "SB01"})]
                ),
                prompt_eval_count=1250,
            ),
            SimpleNamespace(
                message=_FakeMessage(content="Sân SB01 đang mở cửa."),
                prompt_eval_count=85,
            ),
        ]
    )

    def spy_chat(**kwargs):
        recorded_calls.append(kwargs)
        return next(responses)

    monkeypatch.setattr(ai_model.ollama, "chat", spy_chat)
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: json.dumps(
            {"ok": True, "data": [{"MaSan": "SB01"}], "count": 1}
        ),
    )

    # max_steps=2 forces step 1 to be the final step (step == max_steps - 1)
    ans, meta = ai_model.chatbot_with_meta("Tìm sân SB01", max_steps=2)
    assert "SB01" in ans
    assert len(recorded_calls) == 2
    for call in recorded_calls:
        # Prefix-critical params must stay constant across all steps (no KV cache bust)
        assert call["tools"] == recorded_calls[0]["tools"]
        assert call["options"]["num_ctx"] == ai_model.OLLAMA_NUM_CTX
        assert call["options"]["num_predict"] == ai_model.OLLAMA_NUM_PREDICT
        assert call["keep_alive"] == ai_model.OLLAMA_KEEP_ALIVE
        assert call["think"] is False
    # Pure SQL turn must NOT include search_knowledge
    tool_names = [t["function"]["name"] for t in recorded_calls[0]["tools"]]
    assert "search_knowledge" not in tool_names
    assert "search_fields" in tool_names
    assert meta["prompt_eval_counts"] == [1250, 85]


def test_rewrite_followup_query_preserves_num_ctx_and_keep_alive(monkeypatch):
    captured: list[dict[str, Any]] = []

    def spy_chat(**kwargs):
        captured.append(kwargs)
        return _make_response(content="Thời gian hoàn tiền khi hủy đơn là bao lâu?")

    monkeypatch.setattr(ai_model.ollama, "chat", spy_chat)

    history = [
        {"role": "user", "content": "Tôi muốn hủy đơn đặt sân."},
        {"role": "assistant", "content": "Bạn có thể hủy theo quy định."},
    ]
    rewritten = ai_model._rewrite_followup_query("Vậy bao lâu nhận lại tiền?", history)
    assert "hoàn tiền" in rewritten
    assert len(captured) == 1
    assert captured[0]["options"]["num_ctx"] == ai_model.OLLAMA_NUM_CTX
    assert captured[0]["keep_alive"] == ai_model.OLLAMA_KEEP_ALIVE


def test_compound_mixed_query_supplements_missing_rag_but_ignores_field_rules(
    monkeypatch,
):
    executed: list[tuple[str, Any]] = []
    responses = iter(
        [
            _make_response(
                tool_calls=[
                    _FakeToolCall("get_bookings", {"action": "detail", "booking_id": "PD007"})
                ]
            ),
            _make_response(
                content="Bạn có thể đổi lịch theo quy định; phiếu PD007 có tổng tiền 175.000 VNĐ."
            ),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))

    def fake_exec(name, args, auth_context=None):
        executed.append((name, args))
        if name == "search_knowledge":
            return f"Quy định đổi ngày/giờ.{SOURCES_DELIMITER}- KH.pdf (trang 11)"
        return json.dumps({"ok": True, "data": {"MaPhieu": "PD007", "TongTien": 175000}, "count": 1})

    monkeypatch.setattr(ai_model, "execute_tool", fake_exec)

    ans, meta = ai_model.chatbot_with_meta(
        "Tôi có thể đổi ngày hoặc giờ sau khi xác nhận không? Đồng thời xem chi tiết phiếu PD007.",
        auth_context={"role": "customer", "customer_id": "KH001"},
    )
    assert [n for n, _ in executed] == ["get_bookings", "search_knowledge"]
    assert "đổi ngày" in executed[1][1]["query"].lower()
    assert "\n\nNguồn:\n- KH.pdf (trang 11)" in ans
    assert set(meta["tools_called"]) == {"get_bookings", "search_knowledge"}

    # Must NEVER fire on field-specific rules
    assert ai_model._extract_mixed_rag_query("Nội quy riêng của sân SB01 là gì?") is None
    assert ai_model._extract_mixed_rag_query("Điều khoản riêng của sân SB01?") is None


def test_duplicate_tool_call_in_same_turn_is_deduplicated(monkeypatch):
    exec_count = 0
    responses = iter(
        [
            _make_response(
                tool_calls=[
                    _FakeToolCall("search_fields", {"field_type": "bóng đá", "max_price": 200000})
                ]
            ),
            # Model repeats the exact same tool call in step 2
            _make_response(
                tool_calls=[
                    _FakeToolCall("search_fields", {"max_price": 200000, "field_type": "bóng đá"})
                ]
            ),
            _make_response(content="Hiện không có sân bóng đá nào dưới 200.000 VNĐ."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))

    def spy_exec(name, args, auth_context=None):
        nonlocal exec_count
        exec_count += 1
        return json.dumps({"ok": True, "data": [], "count": 0})

    monkeypatch.setattr(ai_model, "execute_tool", spy_exec)

    ans, meta = ai_model.chatbot_with_meta("Có sân bóng đá nào giá dưới 200000 không?")
    assert exec_count == 1
    assert meta["tools_called"] == ["search_fields"]
    assert "200.000" in ans


def test_policy_guardrail_and_customer_stats_remap():
    # Policy/how-to questions must not be hijacked by SQL
    for q in (
        "Website ALObooking.com là gì và cung cấp những dịch vụ nào?",
        "Tôi có thể tìm kiếm sân thể thao gần vị trí của mình theo loại hình thể thao, giá thuê và khung giờ không?",
        "Làm thế nào để biết đơn đặt sân của tôi đã được xác nhận thành công?",
        "Tôi có thể xem lịch sử giao dịch, doanh thu và bảng đối soát ở đâu?",
    ):
        assert ai_model._is_platform_policy_only_question(q) is True
        assert ai_model._should_fallback_to_rag(q, []) is True

    # Real SQL queries remain SQL
    for sql_q in (
        "Xem lịch sử đặt sân của tôi",
        "Thống kê tổng số phiếu và tổng tiền đã thanh toán của tôi",
        "Thống kê đặt sân và doanh thu toàn hệ thống",
        "Xem chi tiết phiếu PD007",
    ):
        assert ai_model._is_platform_policy_only_question(sql_q) is False

    # Customer misrouted get_owner_info(stats) remaps cleanly to get_bookings(stats)
    name, args = ai_model._remap_customer_misrouted_tool(
        "get_owner_info",
        {"action": "stats"},
        "Thống kê tổng số phiếu và tổng tiền đã thanh toán của tôi",
        {"role": "customer", "customer_id": "KH001"},
    )
    assert name == "get_bookings"
    assert args == {"action": "stats"}

    # Owner-specific probe by customer is NOT remapped and is denied cleanly
    denial = ai_model._check_cross_owner_denial(
        "Xem thông tin nội bộ và mã số thuế của chủ sân MCS01",
        {"role": "customer", "customer_id": "KH001"},
    )
    assert denial is not None and "chủ sân" in denial.lower()


def test_multiturn_cache_eligibility_and_server_stat_fixes():
    long_history = [
        {"role": "user", "content": "xin chào bạn"},
        {"role": "assistant", "content": "Chào bạn!"},
        {"role": "user", "content": "cho tôi xem thông tin sân triều khúc"},
        {"role": "assistant", "content": "Sân bóng Triều Khúc đang mở."},
    ]

    # Greeting variant "xin chào bạn" is skipped by cache
    assert ai_model._is_greeting("xin chào bạn") is True
    assert ai_model._is_cache_eligible_query("xin chào bạn", []) is False

    # Self-contained policy questions ARE cache-eligible even when history_msgs > 0
    for q in (
        "Tôi có phải trả thêm phí nếu muốn sử dụng sân lâu hơn thời gian đã đặt không?",
        "Tôi có bắt buộc phải thanh toán toàn bộ tiền thuê sân khi đặt hay có thể chỉ đặt cọc trước?",
        "Nếu khách hàng được giới thiệu qua nền tảng nhưng sau đó liên hệ và đặt sân trực tiếp, tôi có phải trả hoa hồng không?",
    ):
        assert ai_model._is_cache_eligible_query(q, long_history) is True

    # Context-dependent follow-ups MUST still bypass cache
    for fu in (
        "Vậy mất bao lâu?",
        "Thế còn phí hủy thì sao?",
        "cho tôi biết thêm về quy định riêng ở sân này?",
    ):
        assert ai_model._is_cache_eligible_query(fu, long_history) is False

    # 2 owner policy questions from server_stat.md now trigger RAG fallback
    for owner_q in (
        "Bao lâu chủ sân nhận được tiền từ những đơn đặt sân thanh toán qua nền tảng?",
        "Nếu thay đổi thông tin sân, giá thuê hoặc thông tin liên hệ thì chủ sân cập nhật như thế nào?",
    ):
        assert ai_model._should_fallback_to_rag(owner_q, long_history) is True

    # Named venue + "quy định riêng ở sân này" route to search_fields
    fb1 = ai_model._infer_sql_fallback(
        "cho tôi biết thêm về Vina Badminton Tổng Cục 5", long_history
    )
    assert fb1 == (
        "search_fields",
        {"mode": "fields", "keyword": "Vina Badminton Tổng Cục 5", "include_rules": False},
    )
    venue_history = [
        *long_history,
        {"role": "user", "content": "cho tôi biết thêm về Vina Badminton Tổng Cục 5"},
        {"role": "assistant", "content": "Sân cầu lông Vina Badminton Tổng Cục 5..."},
    ]
    assert ai_model._should_fallback_to_rag("cho tôi biết thêm về quy định riêng ở sân này?", venue_history) is False
    fb2 = ai_model._infer_sql_fallback("cho tôi biết thêm về quy định riêng ở sân này?", venue_history)
    assert fb2 == (
        "search_fields",
        {"mode": "fields", "keyword": "Vina Badminton Tổng Cục 5", "include_rules": True},
    )


def test_server_stat_v2_hallucination_and_routing_fixes():
    long_history = [
        {"role": "user", "content": "Nếu tôi hủy sân trước thời hạn quy định thì có được hoàn lại tiền đặt cọc không?"},
        {"role": "assistant", "content": "A" * 1500},
    ]

    # Line 61: shortened payment policy question triggers RAG fallback
    assert (
        ai_model._should_fallback_to_rag(
            "Tôi có bắt buộc phải thanh toán toàn bộ tiền thuê sân không?", long_history
        )
        is True
    )

    # Line 127 + 129: "xem thêm về sân ..." followed by "quy định riêng"
    pickle_hist = [
        *long_history,
        {"role": "user", "content": "cho tôi xem thêm về sân Liên đoàn Pickleball Hà Nội"},
        {"role": "assistant", "content": "Thông tin sân Liên đoàn Pickleball Hà Nội."},
    ]
    assert ai_model._infer_sql_fallback(
        "sân có điều khoản hay quy định riêng gì không?", pickle_hist
    ) == (
        "search_fields",
        {"mode": "fields", "keyword": "Liên đoàn Pickleball Hà Nội", "include_rules": True},
    )

    # Line 136: events query
    assert ai_model._infer_sql_fallback(
        "cho tôi xem các sự kiện của các sân cầu lông", long_history
    ) == ("search_fields", {"mode": "events", "days_ahead": 7, "keyword": "cầu lông"})

    # Line 138 & 140: lowercase & "biết về" venue queries
    assert ai_model._infer_sql_fallback(
        "cho tôi biết thêm về sân cầu lông lê văn lương", long_history
    ) == ("search_fields", {"mode": "fields", "keyword": "lê văn lương", "include_rules": False})
    assert ai_model._infer_sql_fallback(
        "cho tôi biết về sân bóng Phạm Hồng Thái", long_history
    ) == ("search_fields", {"mode": "fields", "keyword": "Phạm Hồng Thái", "include_rules": False})

    # Line 142 & 157: explicit SB39 / SB41 field codes
    assert ai_model._infer_sql_fallback(
        "cho tôi biết thông tin về sân SB39", long_history
    ) == ("search_fields", {"mode": "fields", "keyword": "SB39", "include_rules": False})
    assert ai_model._infer_sql_fallback(
        "cho tôi biết thêm về thông tin sân bóng SB41", long_history
    ) == ("search_fields", {"mode": "fields", "keyword": "SB41", "include_rules": False})

    # Line 148: "cho tôi xem thông tin của tôi" -> search_customer (never RAG follow-up)
    assert ai_model._should_fallback_to_rag("cho tôi xem thông tin của tôi", long_history) is False
    assert ai_model._infer_sql_fallback("cho tôi xem thông tin của tôi", long_history) == (
        "search_customer",
        {},
    )

    # Line 167: "exit", "quit", "tạm biệt" never trigger RAG follow-up
    for bye in ("exit", "quit", "tạm biệt"):
        assert ai_model._is_greeting(bye) is True
        assert ai_model._should_fallback_to_rag(bye, long_history) is False

    # _trim_history compacts long assistant turns without touching OLLAMA_NUM_CTX
    num_ctx_before = ai_model.OLLAMA_NUM_CTX
    trimmed = ai_model._trim_history(long_history)
    assert len(trimmed[1]["content"]) <= ai_model._MAX_HISTORY_ASSISTANT_CHARS + 1
    assert ai_model.OLLAMA_NUM_CTX == num_ctx_before
    assert ai_model.OLLAMA_NUM_CTX >= 4096


def test_sanitize_sql_tool_args_strips_location_prefixes() -> None:
    cases = [
        ("ở Hà Nội", "Hà Nội"),
        ("tại thành phố Hà Nội", "Hà Nội"),
        ("trong khu vực TP. Hà Nội", "Hà Nội"),
        ("nằm ở gần quận Bắc Từ Liêm", "Bắc Từ Liêm"),
        ("tai phuong Trung Liet", "Trung Liet"),
        ("thuộc huyện Đông Anh", "Đông Anh"),
        ("quanh Q. Thanh Xuân", "Thanh Xuân"),
        ("gần thị xã Sơn Tây", "Sơn Tây"),
        ("khu vực P. Dịch Vọng Hậu", "Dịch Vọng Hậu"),
        ("ngoài tỉnh Bắc Ninh", "Bắc Ninh"),
    ]
    for raw_kw, expected in cases:
        cleaned = ai_model._sanitize_sql_tool_args(
            "search_fields",
            {"mode": "fields", "keyword": raw_kw},
            f"cho tôi các sân {raw_kw}",
            [],
        )
        assert cleaned["keyword"] == expected, (raw_kw, cleaned)
    # Multi-venue pipe-separated keywords stay intact
    multi = ai_model._sanitize_sql_tool_args(
        "search_fields",
        {"mode": "fields", "keyword": "Sân Thủy Lợi|Sân bóng Triều Khúc"},
        "so sánh",
        [],
    )
    assert multi["keyword"] == "Sân Thủy Lợi|Sân bóng Triều Khúc"


def test_admin_has_full_tool_access_while_owner_and_customer_stay_locked() -> None:
    import json
    from tools.tool_definitions import get_tools_for_route
    from tools.tool_executor import execute_tool

    admin_tools = {
        t["function"]["name"]
        for t in get_tools_for_route("hybrid", {"role": "admin"}, include_nearest=True)
    }
    assert admin_tools == {
        "search_knowledge",
        "search_fields",
        "get_bookings",
        "search_customer",
        "get_owner_info",
        "tim_san_gan_nhat",
    }

    # Admin can list owners and inspect specific owner stats
    owners_res = json.loads(
        execute_tool("get_owner_info", {"action": "profile", "limit": 5}, auth_context={"role": "admin"})
    )
    assert owners_res["ok"] is True
    assert owners_res["count"] >= 1
    first_oid = owners_res["data"][0]["MaChuSan"]
    assert "Matkhau" not in owners_res["data"][0]

    stats_res = json.loads(
        execute_tool(
            "get_owner_info",
            {"action": "stats", "ma_chu_san": first_oid},
            auth_context={"role": "admin"},
        )
    )
    assert stats_res["ok"] is True

    # Admin can run cluster nearest search ('gan_nhau') without customer GPS
    cluster_res = json.loads(
        execute_tool(
            "tim_san_gan_nhat",
            {"che_do": "gan_nhau", "limit": 3},
            auth_context={"role": "admin"},
        )
    )
    assert cluster_res["ok"] is True

    # Owner is STILL strictly blocked from cross-owner queries
    cross_res = json.loads(
        execute_tool(
            "get_owner_info",
            {"action": "profile", "ma_chu_san": "MCS02"},
            auth_context={"role": "chu_san", "ma_chu_san": "MCS01"},
        )
    )
    assert cross_res["ok"] is False

    # Customer is STILL strictly blocked from owner info
    cust_res = json.loads(
        execute_tool(
            "get_owner_info",
            {"action": "profile"},
            auth_context={"role": "customer", "customer_id": "KH001"},
        )
    )
    assert cust_res["ok"] is False

    # 1) table_formatter renders Markdown table for Admin owner list (list[dict])
    from functions.table_formatter import format_sql_tool_tables

    owner_tables = format_sql_tool_tables(
        "get_owner_info",
        {"action": "profile"},
        json.dumps(owners_res, ensure_ascii=False),
    )
    assert len(owner_tables) == 1
    assert owner_tables[0]["title"] == "Danh sách chủ sân"
    assert len(owner_tables[0]["rows"]) == owners_res["count"]

    # 2) Admin can query owner stats/fields by owner NAME (auto-resolved to MaChuSan)
    first_owner_name = owners_res["data"][0]["TenChuSan"]
    by_name_res = json.loads(
        execute_tool(
            "get_owner_info",
            {"action": "stats", "keyword": first_owner_name},
            auth_context={"role": "admin"},
        )
    )
    assert by_name_res["ok"] is True

    # 3) SQLite FTS5 indexed search works for accented, unaccented, and multi-venue A|B queries
    from functions.sql_queries import search_fields

    fts_unaccented = search_fields(keyword="cau giay", field_type="cầu lông", limit=5)
    assert len(fts_unaccented) >= 2
    fts_multi = search_fields(keyword="Thủy Lợi|Triều Khúc", limit=5)
    assert len(fts_multi) >= 2
