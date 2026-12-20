"""Comprehensive tests for the Redis 8 Hybrid Response Cache (L1 Exact + L2 Semantic)."""

from __future__ import annotations

import json
import math
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
import redis

import ai_model
from cache.config import CacheConfig, load_cache_config
from cache.hybrid_cache import HybridResponseCache, normalize_query
from tools.tool_executor import SOURCES_DELIMITER


# --------------------------------------------------------------------------- #
# Test Helpers
# --------------------------------------------------------------------------- #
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


def _unit_vec(dim: int, weights: dict[int, float]) -> list[float]:
    vec = [0.0] * dim
    for idx, val in weights.items():
        vec[idx] = float(val)
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


class _DeterministicEmbedder:
    """Fast, predictable 384-dim embedder for controlled cosine similarity tests."""

    def __init__(self, mapping: dict[str, list[float]], dim: int = 384) -> None:
        self.mapping = mapping
        self.dim = dim
        self.calls: list[str] = []

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        norm = normalize_query(text)
        for key, vec in self.mapping.items():
            if key in norm:
                return vec
        return _unit_vec(self.dim, {self.dim - 1: 1.0})


def _redis_available() -> bool:
    try:
        client = redis.Redis(
            host="localhost",
            port=6379,
            db=0,
            socket_connect_timeout=0.5,
            socket_timeout=0.5,
        )
        return bool(client.ping())
    except redis.RedisError:
        return False


@pytest.fixture
def isolated_redis_cache():
    """Provide a real Redis 8 HybridResponseCache isolated by unique prefix & index."""
    if not _redis_available():
        pytest.skip("Local Redis 8 at localhost:6379 is not reachable")

    token = uuid.uuid4().hex[:10]
    exact_prefix = f"rag:test_{token}:exact:"
    semantic_prefix = f"rag:test_{token}:semantic:"
    index_name = f"idx:rag_test_{token}"

    client = redis.Redis(
        host="localhost",
        port=6379,
        db=0,
        socket_connect_timeout=0.5,
        socket_timeout=0.5,
        decode_responses=False,
    )

    def _factory(
        *,
        embedder: Any = None,
        threshold: float = 0.92,
        semantic_enabled: bool = True,
        ttl_seconds: int = 60,
    ) -> HybridResponseCache:
        cfg = CacheConfig(
            enabled=True,
            redis_host="localhost",
            redis_port=6379,
            redis_db=0,
            ttl_seconds=ttl_seconds,
            semantic_enabled=semantic_enabled,
            semantic_similarity_threshold=threshold,
            socket_timeout=0.5,
            exact_prefix=exact_prefix,
            semantic_prefix=semantic_prefix,
            semantic_index_name=index_name,
            embedding_dim=384,
        )
        return HybridResponseCache(cfg, redis_client=client, embedder=embedder)

    yield _factory, client, exact_prefix, semantic_prefix, index_name

    # Teardown: remove only test index & test keys; never touch other keys on DB 0
    try:
        client.execute_command("FT.DROPINDEX", index_name, "DD")
    except redis.RedisError:
        pass
    for pattern in (f"{exact_prefix}*", f"{semantic_prefix}*"):
        keys = list(client.scan_iter(match=pattern, count=200))
        if keys:
            client.delete(*keys)


# --------------------------------------------------------------------------- #
# 0. Config loading (.env + environment overrides)
# --------------------------------------------------------------------------- #
def test_config_loads_defaults_and_env_overrides(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "# Cache settings",
                "CACHE_ENABLED=true",
                "REDIS_HOST=127.0.0.1",
                "REDIS_PORT=6380",
                "REDIS_DB=2",
                "CACHE_TTL_SECONDS=1800",
                "SEMANTIC_CACHE_ENABLED=false",
                "SEMANTIC_SIMILARITY_THRESHOLD=0.95",
                "REDIS_SOCKET_TIMEOUT=0.25",
            ]
        ),
        encoding="utf-8",
    )
    for key in (
        "CACHE_ENABLED",
        "REDIS_HOST",
        "REDIS_PORT",
        "REDIS_DB",
        "CACHE_TTL_SECONDS",
        "SEMANTIC_CACHE_ENABLED",
        "SEMANTIC_SIMILARITY_THRESHOLD",
        "REDIS_SOCKET_TIMEOUT",
    ):
        monkeypatch.delenv(key, raising=False)

    cfg = load_cache_config(env_file)
    assert cfg.enabled is True
    assert cfg.redis_host == "127.0.0.1"
    assert cfg.redis_port == 6380
    assert cfg.redis_db == 2
    assert cfg.ttl_seconds == 1800
    assert cfg.semantic_enabled is False
    assert cfg.semantic_similarity_threshold == pytest.approx(0.95)
    assert cfg.socket_timeout == pytest.approx(0.25)

    # Process env overrides .env
    monkeypatch.setenv("REDIS_PORT", "6379")
    monkeypatch.setenv("SEMANTIC_CACHE_ENABLED", "true")
    cfg2 = load_cache_config(env_file)
    assert cfg2.redis_port == 6379
    assert cfg2.semantic_enabled is True


# --------------------------------------------------------------------------- #
# 1. Query normalization & L1 Exact HIT
# --------------------------------------------------------------------------- #
def test_normalize_query_variants():
    base = normalize_query("Hoàn tiền mất bao lâu?")
    assert base == "hoàn tiền mất bao lâu"
    assert normalize_query("  HOÀN   TIỀN   mất bao lâu???  ") == base
    assert normalize_query("hoàn tiền mất bao lâu.") == base
    assert normalize_query("Hoàn tiền mất bao lâu !!") == base
    assert normalize_query("Hoàn tiền mất bao lâu,") == base
    assert normalize_query("hoàn tiền mất bao lâu") == base


def test_l1_exact_hit_across_formatting_variants(isolated_redis_cache):
    make_cache, _, _, _, _ = isolated_redis_cache
    embedder = _DeterministicEmbedder({"hoàn tiền": _unit_vec(384, {0: 1.0})})
    cache = make_cache(embedder=embedder)

    written = cache.set(
        "Hoàn tiền mất bao lâu?",
        "Thời gian hoàn tiền dự kiến từ 3 đến 7 ngày làm việc.",
        ["- KH.pdf (trang 12)"],
    )
    assert written is True
    embed_calls_after_set = len(embedder.calls)

    for variant in (
        "hoàn tiền mất bao lâu",
        "  HOÀN   TIỀN mất bao lâu??? ",
        "Hoàn tiền mất bao lâu.",
        "Hoàn tiền mất bao lâu !",
    ):
        res = cache.get(variant)
        assert res.hit is True
        assert res.hit_type == "exact"
        assert res.similarity == pytest.approx(1.0)
        assert "3 đến 7 ngày làm việc" in (res.answer or "")
        assert res.sources == ["- KH.pdf (trang 12)"]
        assert res.latency_ms >= 0.0

    # L1 exact hits must NOT invoke the embedding model again
    assert len(embedder.calls) == embed_calls_after_set


# --------------------------------------------------------------------------- #
# 2. L2 Semantic HIT & L2 MISS (controlled vectors + real ONNX E5 model)
# --------------------------------------------------------------------------- #
def test_l2_semantic_hit_and_miss_controlled_vectors(isolated_redis_cache):
    make_cache, _, _, _, _ = isolated_redis_cache
    # Cosine(v_base, v_near) = 0.98 >= 0.92 -> HIT
    # Cosine(v_base, v_far)  = 0.50 <  0.92 -> MISS
    v_base = _unit_vec(384, {0: 1.0})
    v_near = _unit_vec(384, {0: 0.98, 1: math.sqrt(1.0 - 0.98**2)})
    v_far = _unit_vec(384, {0: 0.50, 2: math.sqrt(1.0 - 0.50**2)})

    embedder = _DeterministicEmbedder(
        {
            "hủy đơn hoàn tiền": v_base,
            "nhận lại tiền khi hủy": v_near,
            "đến muộn bị phạt": v_far,
        }
    )
    cache = make_cache(embedder=embedder, threshold=0.92)

    assert cache.set(
        "Hủy đơn hoàn tiền bao lâu?",
        "Hoàn tiền trong 3-7 ngày làm việc.",
        ["- KH.pdf (trang 12)"],
    )

    # Paraphrase misses L1, hits L2 semantic, and promotes into L1
    sem_res = cache.get("Nhận lại tiền khi hủy mất mấy ngày?")
    assert sem_res.hit is True
    assert sem_res.hit_type == "semantic"
    assert sem_res.similarity is not None and sem_res.similarity >= 0.97
    assert sem_res.answer == "Hoàn tiền trong 3-7 ngày làm việc."
    assert sem_res.sources == ["- KH.pdf (trang 12)"]

    # Repeat the paraphrased query -> now served from L1 exact!
    promoted = cache.get("Nhận lại tiền khi hủy mất mấy ngày?")
    assert promoted.hit is True
    assert promoted.hit_type == "exact"

    # Unrelated question must MISS L2
    miss_res = cache.get("Đến muộn bị phạt như thế nào?")
    assert miss_res.hit is False
    assert miss_res.hit_type == "miss"
    assert miss_res.similarity is not None and miss_res.similarity < 0.92


def test_l2_semantic_with_real_e5_singleton_reuse(isolated_redis_cache):
    """Verify real ONNX intfloat/multilingual-e5-small singleton reuse & Vietnamese semantics."""
    from functions.knowledge.models.embedding import get_embedder

    make_cache, _, _, _, _ = isolated_redis_cache
    shared_embedder = get_embedder()
    cache = make_cache(embedder=None, threshold=0.92)

    # Cache must reuse the exact same singleton instance (zero extra RAM)
    assert cache._get_embedder() is shared_embedder

    assert cache.set(
        "Khách hàng hủy đơn đặt sân hợp lệ thì bao lâu được hoàn tiền?",
        "Thời gian hoàn tiền dự kiến từ 3 đến 7 ngày làm việc.",
        ["- KH.pdf (trang 12)"],
    )

    # Paraphrased Vietnamese question with same meaning -> L2 Semantic HIT
    hit_res = cache.get("Khi hủy đơn đặt sân hợp lệ thì mất bao lâu để được hoàn tiền?")
    assert hit_res.hit is True
    assert hit_res.hit_type == "semantic"
    assert hit_res.similarity is not None and hit_res.similarity >= 0.92
    assert "3 đến 7 ngày" in (hit_res.answer or "")

    # Different Vietnamese policy topic -> L2 MISS (no false positive)
    miss_res = cache.get("Quy định về bảo mật và bảo vệ dữ liệu cá nhân của khách hàng?")
    assert miss_res.hit is False
    assert miss_res.hit_type == "miss"


def test_l2_semantic_conflict_guard():
    from cache.hybrid_cache import _has_semantic_conflict

    # T1: weekend vs weekday trap -> blocked
    assert _has_semantic_conflict(
        "sân golf long biên nếu hủy lịch ngày thường thì cần báo trước tối thiểu mấy giờ",
        "sân golf long biên nếu hủy lịch cuối tuần thì cần báo trước tối thiểu mấy giờ",
    )
    # T2: heavy rain vs light drizzle trap -> blocked
    assert _has_semantic_conflict(
        "trời chỉ mưa phùn nhẹ sân vẫn đá bình thường muốn hủy có được hoàn 100% cọc không",
        "trời đang mưa to sấm sét trước giờ đá tầm 45 phút mình muốn hủy sân có mất cọc không",
    )
    # Numeric hour/day mismatch -> blocked
    assert _has_semantic_conflict(
        "hủy sân trước 48 giờ có mất cọc không",
        "hủy sân trước 120 giờ có mất cọc không",
    )
    # P3: late >15 mins vs 20 mins (both in late-arrival policy bucket) -> allowed
    assert not _has_semantic_conflict(
        "đến sân trễ hơn 15 phút mà không báo trước thì có bị mất lượt không",
        "nhóm mình lỡ kẹt xe đến muộn 20 phút mà quên không báo trước thì sân có bị hủy không",
    )


def test_l2_jina_verification_gate_blocks_traps(isolated_redis_cache):
    """Real E5 (0.85) + Jina Reranker symmetric gate (0.65) + conflict guard: 100% precision on traps."""
    make_cache, _, _, _, _ = isolated_redis_cache
    cache = make_cache(embedder=None, threshold=0.85)

    q_pending = "Mình vừa chuyển khoản cọc sân xong, app ngân hàng trừ tiền rồi mà trên web vẫn báo chờ xác nhận. Thế là đã giữ được chỗ chưa, lát ra sân bị người khác vào đá mất thì ai chịu?"
    q_rain = "Trời đang mưa to sấm sét trước giờ đá tầm 45 phút, mình muốn hủy sân thì có bị mất cọc không và bao lâu mới nhận lại được tiền?"
    q_late = "Nhóm mình lỡ kẹt xe đến muộn 20 phút mà quên không báo trước thì sân có bị hủy hay nhường cho đội khác không?"
    q_comm = "Khách đặt sân qua web nhưng đến nơi họ trả tiền mặt trực tiếp cho tôi thì tôi có phải trả hoa hồng cho ALObooking không? Và chu kỳ đối soát tiền của nền tảng là ngày nào, bao lâu thì tôi nhận được tiền?"

    assert cache.set(q_pending, "Đơn ở trạng thái chờ xác nhận chưa đảm bảo giữ chỗ.", ["- KH.pdf"])
    assert cache.set(q_rain, "Mưa lớn sấm sét được hoàn/bảo lưu 3-7 ngày làm việc.", ["- KH.pdf"])
    assert cache.set(q_late, "Đến muộn quá 15 phút không báo trước có thể bị hủy.", ["- KH.pdf"])
    assert cache.set(q_comm, "Phải trả hoa hồng; đối soát ngày 15 hàng tháng.", ["- CS.pdf"])

    # Real paraphrases -> L2 HIT
    p1 = cache.get("Chuyển tiền cọc qua ngân hàng báo thành công rồi nhưng web vẫn hiện pending thì sân đã giữ cho mình chưa?")
    assert p1.hit is True and p1.hit_type == "semantic"
    assert "chờ xác nhận" in (p1.answer or "")

    p3 = cache.get("Đến sân trễ hơn 15 phút mà không báo trước thì có bị mất lượt không?")
    assert p3.hit is True and p3.hit_type == "semantic"
    assert "15 phút" in (p3.answer or "")

    # Traps -> MUST MISS (0 false positives)
    t2 = cache.get("Trời chỉ mưa phùn nhẹ, sân vẫn đá bình thường nhưng đội mình ngại ướt muốn hủy thì có được hoàn 100% cọc không?")
    assert t2.hit is False

    t3 = cache.get("Nếu chủ sân muốn khiếu nại số liệu bảng đối soát bị sai thì có thời hạn bao nhiêu ngày?")
    assert t3.hit is False


# --------------------------------------------------------------------------- #
# 3. Block caching of dynamic SQL tools & mixed RAG+SQL turns
# --------------------------------------------------------------------------- #
def test_sql_queries_never_cached_in_redis(isolated_redis_cache, monkeypatch):
    make_cache, client, exact_prefix, semantic_prefix, _ = isolated_redis_cache
    cache = make_cache(embedder=_DeterministicEmbedder({}))

    # 3a. Pure SQL tool call (get_bookings)
    responses = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("get_bookings", {"action": "history"})]
            ),
            _make_response(content="Bạn có 2 phiếu đặt sân gần nhất."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: json.dumps(
            {"ok": True, "data": [{"MaPhieu": "PD001"}], "count": 1},
            ensure_ascii=False,
        ),
    )

    ans, meta = ai_model.chatbot_with_meta(
        "Cho tôi xem lịch sử đặt sân của tôi",
        auth_context={"role": "customer", "customer_id": "KH001"},
        cache=cache,
    )
    assert "2 phiếu" in ans
    assert meta["hit_type"] == "miss"
    assert meta["cache_written"] is False
    assert meta["tools_called"] == ["get_bookings"]

    # 3b. Dynamic catalog SQL tool call (search_fields)
    responses2 = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("search_fields", {"field_type": "Cầu lông"})]
            ),
            _make_response(content="Hiện có 2 sân cầu lông đang mở."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses2))
    _, meta2 = ai_model.chatbot_with_meta(
        "Có sân cầu lông nào giá dưới 150k không?",
        cache=cache,
    )
    assert meta2["cache_written"] is False
    assert meta2["tools_called"] == ["search_fields"]

    # 3c. Mixed RAG + SQL turn MUST also NOT be cached
    responses3 = iter(
        [
            _make_response(
                tool_calls=[
                    _FakeToolCall("search_knowledge", {"query": "hoàn tiền"}),
                    _FakeToolCall("search_fields", {"keyword": "SB01"}),
                ]
            ),
            _make_response(content="Chính sách hoàn tiền 3-7 ngày; sân SB01 đang mở."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses3))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Hoàn tiền 3-7 ngày.{SOURCES_DELIMITER}- KH.pdf (trang 12)"
            if name == "search_knowledge"
            else json.dumps({"ok": True, "data": [{"MaSan": "SB01"}], "count": 1})
        ),
    )
    _, meta3 = ai_model.chatbot_with_meta(
        "Hoàn tiền bao lâu và sân SB01 hiện có mở không?",
        cache=cache,
    )
    assert meta3["cache_written"] is False
    assert set(meta3["tools_called"]) == {"search_knowledge", "search_fields"}

    # Redis must have ZERO keys written for any of the SQL/mixed queries
    assert list(client.scan_iter(match=f"{exact_prefix}*")) == []
    assert list(client.scan_iter(match=f"{semantic_prefix}*")) == []


def test_pure_rag_standalone_is_cached_and_reused_without_ollama(
    isolated_redis_cache, monkeypatch
):
    make_cache, _, _, _, _ = isolated_redis_cache
    cache = make_cache(
        embedder=_DeterministicEmbedder({"hoàn tiền": _unit_vec(384, {0: 1.0})})
    )

    ollama_calls = 0

    def fake_chat(**kwargs):
        nonlocal ollama_calls
        ollama_calls += 1
        if ollama_calls == 1:
            return _make_response(
                tool_calls=[_FakeToolCall("search_knowledge", {"query": "hoàn tiền"})]
            )
        return _make_response(content="Thời gian hoàn tiền là 3 đến 7 ngày làm việc.")

    monkeypatch.setattr(ai_model.ollama, "chat", fake_chat)
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Hoàn tiền 3-7 ngày làm việc.{SOURCES_DELIMITER}- KH.pdf (trang 12)"
        ),
    )

    # First standalone turn -> MISS -> calls Ollama + writes cache
    ans1, meta1 = ai_model.chatbot_with_meta("Hoàn tiền mất bao lâu?", cache=cache)
    assert meta1["hit_type"] == "miss"
    assert meta1["cache_written"] is True
    assert ollama_calls == 2
    assert "\n\nNguồn:\n- KH.pdf (trang 12)" in ans1

    # Second standalone turn (variant formatting) -> L1 Exact HIT, ZERO Ollama calls!
    history: list[dict[str, Any]] = []
    ans2, meta2 = ai_model.chatbot_with_meta(
        "  hoàn   tiền mất bao lâu??? ", history=history, cache=cache
    )
    assert meta2["hit_type"] == "exact"
    assert ollama_calls == 2
    assert "\n\nNguồn:\n- KH.pdf (trang 12)" in ans2
    # History still records clean turn without Nguồn:
    assert len(history) == 2
    assert "Nguồn:" not in history[1]["content"]


# --------------------------------------------------------------------------- #
# 4. Block caching of context-dependent multi-turn conversations
# --------------------------------------------------------------------------- #
def test_context_dependent_multiturn_bypasses_cache_get_and_set(
    isolated_redis_cache, monkeypatch
):
    make_cache, client, exact_prefix, semantic_prefix, _ = isolated_redis_cache
    cache = make_cache(
        embedder=_DeterministicEmbedder({"bao lâu": _unit_vec(384, {0: 1.0})})
    )

    # Pre-seed an entry with the same text to prove multi-turn does NOT read it either
    cache.set("Vậy mất bao lâu?", "Câu trả lời cũ trong cache.", ["- OLD.pdf (trang 1)"])
    keys_before = set(client.scan_iter(match=f"{exact_prefix}*"))

    responses = iter(
        [
            _make_response(
                tool_calls=[
                    _FakeToolCall("search_knowledge", {"query": "thời gian hoàn tiền"})
                ]
            ),
            _make_response(content="Trong trường hợp này cần 3 đến 7 ngày làm việc."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Hoàn tiền 3-7 ngày.{SOURCES_DELIMITER}- KH.pdf (trang 12)"
        ),
    )

    existing_history = [
        {"role": "user", "content": "Tôi muốn hủy đơn đặt sân."},
        {"role": "assistant", "content": "Bạn có thể hủy trước giờ chơi theo quy định."},
    ]
    ans, meta = ai_model.chatbot_with_meta(
        "Vậy mất bao lâu?",
        history=existing_history,
        cache=cache,
    )
    assert meta["hit_type"] == "miss"
    assert meta["cache_written"] is False
    assert "3 đến 7 ngày" in ans
    assert "Câu trả lời cũ" not in ans

    # Ensure no new exact/semantic keys were added for this multi-turn query
    assert set(client.scan_iter(match=f"{exact_prefix}*")) == keys_before
    # Follow-up question with different text should also never write to Redis
    responses2 = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("search_knowledge", {"query": "phí hủy đơn"})]
            ),
            _make_response(content="Phí hủy tùy thời điểm trước giờ chơi."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses2))
    _, meta2 = ai_model.chatbot_with_meta(
        "Thế còn phí hủy thì sao?",
        history=existing_history,
        cache=cache,
    )
    assert meta2["cache_written"] is False
    assert set(client.scan_iter(match=f"{exact_prefix}*")) == keys_before
    assert len(list(client.scan_iter(match=f"{semantic_prefix}*"))) == 1


# --------------------------------------------------------------------------- #
# 5. Graceful Fallback when Redis is down or Search module is unavailable
# --------------------------------------------------------------------------- #
def test_graceful_fallback_when_redis_is_down(monkeypatch):
    class _BrokenRedis:
        def get(self, *args, **kwargs):
            raise redis.ConnectionError("Connection refused (simulated Redis down)")

        def set(self, *args, **kwargs):
            raise redis.ConnectionError("Connection refused (simulated Redis down)")

        def execute_command(self, *args, **kwargs):
            raise redis.ConnectionError("Connection refused (simulated Redis down)")

        def pipeline(self, *args, **kwargs):
            raise redis.ConnectionError("Connection refused (simulated Redis down)")

        def scan_iter(self, *args, **kwargs):
            raise redis.ConnectionError("Connection refused (simulated Redis down)")

    broken_cache = HybridResponseCache(
        CacheConfig(enabled=True, semantic_enabled=True, socket_timeout=0.5),
        redis_client=_BrokenRedis(),  # type: ignore[arg-type]
        embedder=_DeterministicEmbedder({}),
    )

    # Direct cache calls must never raise
    res = broken_cache.get("Hoàn tiền mất bao lâu?")
    assert res.hit is False
    assert res.hit_type == "miss"
    assert broken_cache.set("Hoàn tiền mất bao lâu?", "3-7 ngày.", []) is False
    assert broken_cache.invalidate_rag_cache() == 0

    # End-to-end chatbot call still succeeds seamlessly
    responses = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("search_knowledge", {"query": "hoàn tiền"})]
            ),
            _make_response(content="Hoàn tiền trong 3-7 ngày làm việc."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Hoàn tiền 3-7 ngày.{SOURCES_DELIMITER}- KH.pdf (trang 12)"
        ),
    )

    ans, meta = ai_model.chatbot_with_meta(
        "Hoàn tiền mất bao lâu?", cache=broken_cache
    )
    assert "3-7 ngày làm việc" in ans
    assert "\n\nNguồn:\n- KH.pdf (trang 12)" in ans
    assert meta["hit_type"] == "miss"
    assert meta["cache_written"] is False


def test_semantic_degrades_to_l1_only_when_search_module_missing():
    store: dict[str, bytes] = {}

    class _NoSearchRedis:
        def get(self, key: str):
            return store.get(key)

        def set(self, key: str, value: bytes, ex: int | None = None):
            store[key] = value
            return True

        def expire(self, key: str, ttl: int):
            return key in store

        def execute_command(self, cmd: str, *args, **kwargs):
            raise redis.ResponseError(f"ERR unknown command '{cmd}'")

    cache = HybridResponseCache(
        CacheConfig(enabled=True, semantic_enabled=True),
        redis_client=_NoSearchRedis(),  # type: ignore[arg-type]
        embedder=_DeterministicEmbedder({}),
    )

    assert cache.set("Quy định đến muộn?", "Muộn quá 15 phút có thể hủy sân.", []) is True
    assert cache.semantic_enabled is False  # Degraded cleanly to L1-only

    # L1 exact still works normally!
    hit = cache.get("quy định đến muộn")
    assert hit.hit is True
    assert hit.hit_type == "exact"
    assert "15 phút" in (hit.answer or "")


# --------------------------------------------------------------------------- #
# 6. Cache Invalidation via SCAN (never KEYS *) & sync_knowledge hook
# --------------------------------------------------------------------------- #
def test_invalidate_rag_cache_clears_only_rag_keys(isolated_redis_cache, monkeypatch):
    make_cache, client, exact_prefix, semantic_prefix, _ = isolated_redis_cache
    cache = make_cache(embedder=_DeterministicEmbedder({"a": _unit_vec(384, {0: 1.0})}))

    # Guard: forbid KEYS command during invalidation
    def _forbid_keys(*args, **kwargs):
        raise AssertionError("KEYS command must NEVER be used; use scan_iter instead!")

    monkeypatch.setattr(client, "keys", _forbid_keys)

    unrelated_key = f"other:test_keep:{uuid.uuid4().hex[:8]}"
    client.set(unrelated_key, b"do-not-delete", ex=60)
    try:
        assert cache.set("Câu hỏi A?", "Trả lời A.", ["- A.pdf (trang 1)"])
        assert cache.set("Câu hỏi B?", "Trả lời B.", ["- B.pdf (trang 2)"])
        assert len(list(client.scan_iter(match=f"{exact_prefix}*"))) == 2
        assert len(list(client.scan_iter(match=f"{semantic_prefix}*"))) == 2

        deleted = cache.invalidate_rag_cache()
        assert deleted == 4
        assert list(client.scan_iter(match=f"{exact_prefix}*")) == []
        assert list(client.scan_iter(match=f"{semantic_prefix}*")) == []
        # Non-RAG key must remain completely untouched
        assert client.get(unrelated_key) == b"do-not-delete"
    finally:
        client.delete(unrelated_key)


def test_sync_knowledge_triggers_cache_invalidation_when_changed(tmp_path, monkeypatch):
    import chromadb

    from functions.knowledge.vector import sync as sync_mod

    (tmp_path / "policy.md").write_text(
        "# Chính sách\n\nĐiều 1. Hoàn tiền\nKhách hàng được hoàn tiền trong 3 ngày.\n",
        encoding="utf-8",
    )

    col = chromadb.EphemeralClient().get_or_create_collection(
        name=f"sync_hook_{uuid.uuid4().hex[:8]}"
    )

    class _FakeEmbedder:
        dimension = 384

        def count_tokens(self, text: str) -> int:
            return len(text.split())

        def embed_passages(self, texts):
            return [_unit_vec(384, {0: 1.0}) for _ in texts]

    invalidated_calls = 0

    def _spy_invalidate() -> None:
        nonlocal invalidated_calls
        invalidated_calls += 1

    monkeypatch.setattr(sync_mod, "_resolve_collection", lambda c: col)
    monkeypatch.setattr(sync_mod, "_invalidate_response_cache", _spy_invalidate)

    # First sync adds policy.md -> changed=True -> invalidates cache
    report1 = sync_mod.sync_knowledge(tmp_path, embedder=_FakeEmbedder())  # type: ignore[arg-type]
    assert report1.changed is True
    assert invalidated_calls == 1

    # Second sync with unchanged files -> changed=False -> does NOT invalidate cache
    report2 = sync_mod.sync_knowledge(tmp_path, embedder=_FakeEmbedder())  # type: ignore[arg-type]
    assert report2.changed is False
    assert invalidated_calls == 1


# --------------------------------------------------------------------------- #
# 7. Upgrades: Circuit Breaker, Audience Guard, Vector Reuse, Ungrounded Guard,
#    Version Isolation, REDIS_DB!=0 Guard, Metrics & Concurrent Stress Test
# --------------------------------------------------------------------------- #
def test_circuit_breaker_skips_redis_during_cooldown():
    call_count = 0

    class _CountingBrokenRedis:
        def get(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise redis.ConnectionError("Redis offline")

        def set(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise redis.ConnectionError("Redis offline")

        def execute_command(self, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            raise redis.ConnectionError("Redis offline")

    cache = HybridResponseCache(
        CacheConfig(enabled=True, semantic_enabled=True, circuit_cooldown_seconds=30.0),
        redis_client=_CountingBrokenRedis(),  # type: ignore[arg-type]
        embedder=_DeterministicEmbedder({}),
    )

    # First call hits L1 GET -> ConnectionError -> trips circuit immediately
    res1 = cache.get("Hoàn tiền mất bao lâu?")
    assert res1.hit is False
    assert cache.circuit_open is True
    assert call_count == 1  # Did NOT waste another call on L2 FT.INFO!

    # Subsequent get() and set() must skip Redis completely (0 additional network calls)
    res2 = cache.get("Quy định đến muộn?")
    assert res2.hit is False
    assert cache.set("Quy định đến muộn?", "15 phút.", []) is False
    assert call_count == 1

    stats = cache.get_cache_stats()
    assert stats["circuit_open"] is True
    assert stats["errors"] == 1
    assert stats["circuit_skips"] >= 2


def test_l2_audience_guard_prevents_customer_vs_owner_false_hit(isolated_redis_cache):
    make_cache, _, _, _, _ = isolated_redis_cache
    # Force identical vectors to prove TAG pre-filter + audience guard blocks cross-audience match!
    same_vec = _unit_vec(384, {0: 1.0})
    embedder = _DeterministicEmbedder(
        {
            "khách hàng hủy đơn": same_vec,
            "chủ sân hủy đơn": same_vec,
            "người chơi hủy đơn": same_vec,
        }
    )
    cache = make_cache(embedder=embedder, threshold=0.92)

    assert cache.set(
        "Khách hàng hủy đơn đặt sân thì bị xử lý thế nào?",
        "Khách hàng hủy trước giờ chơi được hoàn theo chính sách khách hàng.",
        ["- KH.pdf (trang 10)"],
    )

    # Different audience ("chủ sân") MUST NOT match even with cosine=1.0!
    owner_res = cache.get("Chủ sân hủy đơn đặt sân thì bị xử lý thế nào?")
    assert owner_res.hit is False
    assert owner_res.hit_type == "miss"

    # Same audience paraphrase ("người chơi") DOES match via L2 semantic!
    cust_res = cache.get("Người chơi hủy đơn đặt sân thì xử lý ra sao?")
    assert cust_res.hit is True
    assert cust_res.hit_type == "semantic"
    assert "chính sách khách hàng" in (cust_res.answer or "")


def test_miss_then_set_reuses_query_vector_and_embeds_once(
    isolated_redis_cache, monkeypatch
):
    make_cache, _, _, _, _ = isolated_redis_cache
    embedder = _DeterministicEmbedder({"đặt cọc": _unit_vec(384, {0: 1.0})})
    cache = make_cache(embedder=embedder)

    responses = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("search_knowledge", {"query": "quy định đặt cọc"})]
            ),
            _make_response(content="Khách hàng có thể đặt cọc trước theo quy định."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Quy định đặt cọc.{SOURCES_DELIMITER}- KH.pdf (trang 5)"
        ),
    )

    _, meta = ai_model.chatbot_with_meta("Tôi có thể chỉ đặt cọc trước không?", cache=cache)
    assert meta["hit_type"] == "miss"
    assert meta["cache_written"] is True
    # get() embedded once; set() reused query_vector_bytes -> total 1 embed call!
    assert len(embedder.calls) == 1


def test_ungrounded_rag_answer_without_sources_is_never_cached(
    isolated_redis_cache, monkeypatch
):
    make_cache, client, exact_prefix, semantic_prefix, _ = isolated_redis_cache
    cache = make_cache(embedder=_DeterministicEmbedder({}))

    responses = iter(
        [
            _make_response(
                tool_calls=[_FakeToolCall("search_knowledge", {"query": "thủ tục hoàn thuế"})]
            ),
            # Custom phrasing not in _UNCACHEABLE_ANSWER_PHRASES, but ZERO sources!
            _make_response(content="Rất tiếc, hiện tại tôi chưa có dữ liệu về vấn đề này."),
        ]
    )
    monkeypatch.setattr(ai_model.ollama, "chat", lambda **kwargs: next(responses))
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: "Không tìm thấy thông tin liên quan trong tài liệu hệ thống.",
    )

    _, meta = ai_model.chatbot_with_meta("Thủ tục hoàn thuế VAT thế nào?", cache=cache)
    assert meta["cache_written"] is False
    assert list(client.scan_iter(match=f"{exact_prefix}*")) == []
    assert list(client.scan_iter(match=f"{semantic_prefix}*")) == []


def test_version_tag_isolates_cache_entries_and_invalidate_clears_all(isolated_redis_cache):
    _, client, exact_prefix, semantic_prefix, index_name = isolated_redis_cache
    vec = _unit_vec(384, {0: 1.0})
    embedder = _DeterministicEmbedder({"hoàn tiền": vec})

    cfg_v1 = CacheConfig(
        enabled=True,
        redis_db=0,
        ttl_seconds=60,
        semantic_enabled=True,
        version_tag="v_old",
        exact_prefix=exact_prefix,
        semantic_prefix=semantic_prefix,
        semantic_index_name=index_name,
    )
    cfg_v2 = CacheConfig(
        enabled=True,
        redis_db=0,
        ttl_seconds=60,
        semantic_enabled=True,
        version_tag="v_new",
        exact_prefix=exact_prefix,
        semantic_prefix=semantic_prefix,
        semantic_index_name=index_name,
    )
    cache_v1 = HybridResponseCache(cfg_v1, redis_client=client, embedder=embedder)
    cache_v2 = HybridResponseCache(cfg_v2, redis_client=client, embedder=embedder)

    assert cache_v1.set("Hoàn tiền bao lâu?", "Đáp án cũ v1.", ["- OLD.pdf (trang 1)"])
    # v2 MUST NOT hit v1 (neither L1 nor L2!)
    assert cache_v2.get("Hoàn tiền bao lâu?").hit is False
    assert cache_v2.get("Thời gian hoàn tiền mất bao lâu?").hit is False

    # invalidate_rag_cache cleans all versions under rag:exact:* & rag:semantic:*
    deleted = cache_v2.invalidate_rag_cache()
    assert deleted == 2


def test_non_zero_redis_db_degrades_semantic_to_l1_only():
    store: dict[str, bytes] = {}

    class _FakeDb1Redis:
        def get(self, key: str):
            return store.get(key)

        def set(self, key: str, value: bytes, ex: int | None = None):
            store[key] = value
            return True

        def expire(self, key: str, ttl: int):
            return True

        def execute_command(self, *args, **kwargs):
            raise AssertionError("FT.* must not be called when redis_db != 0")

    cache = HybridResponseCache(
        CacheConfig(enabled=True, redis_db=1, semantic_enabled=True),
        redis_client=_FakeDb1Redis(),  # type: ignore[arg-type]
        embedder=_DeterministicEmbedder({}),
    )
    assert cache.set("Quy định đến muộn?", "Muộn 15 phút.", []) is True
    assert cache.semantic_enabled is False
    res = cache.get("quy định đến muộn")
    assert res.hit is True
    assert res.hit_type == "exact"


def test_concurrent_stress_on_real_redis_8(isolated_redis_cache):
    """Multi-threaded stress test: 8 threads x 25 mixed L1/L2 ops on live Redis 8."""
    from concurrent.futures import ThreadPoolExecutor

    make_cache, _, _, _, _ = isolated_redis_cache
    embedder = _DeterministicEmbedder(
        {
            "hoàn tiền": _unit_vec(384, {0: 1.0}),
            "đến muộn": _unit_vec(384, {1: 1.0}),
            "đặt cọc": _unit_vec(384, {2: 1.0}),
            "bảo mật": _unit_vec(384, {3: 1.0}),
        }
    )
    cache = make_cache(embedder=embedder, threshold=0.92)

    # Seed 4 topics
    topics = [
        ("Hoàn tiền mất bao lâu?", "3 đến 7 ngày làm việc."),
        ("Đến muộn bao nhiêu phút bị mất sân?", "Quá 15 phút không báo trước."),
        ("Có cần đặt cọc khi đặt sân không?", "Có thể đặt cọc hoặc thanh toán toàn bộ."),
        ("Bảo mật thông tin cá nhân thế nào?", "Tuân thủ chính sách bảo mật."),
    ]
    for q, a in topics:
        assert cache.set(q, a, ["- DOC.pdf (trang 1)"])

    errors: list[Exception] = []

    def _worker(worker_id: int) -> int:
        hits = 0
        try:
            for i in range(25):
                q, expected = topics[(worker_id + i) % len(topics)]
                variant = f"  {q.upper()}  " if i % 2 == 0 else q
                res = cache.get(variant)
                assert res.hit is True
                assert res.answer == expected
                hits += 1
        except Exception as exc:
            errors.append(exc)
        return hits

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_worker, range(8)))

    assert errors == []
    assert sum(results) == 200
    stats = cache.get_cache_stats()
    assert stats["exact_hits"] == 200
    assert stats["errors"] == 0
    assert stats["hit_rate"] == pytest.approx(1.0)
    assert stats["avg_lookup_ms"] < 25.0


def test_ft_info_parser_no_false_positive_and_real_redis_schema(isolated_redis_cache):
    from cache.hybrid_cache import _extract_ft_info_fields, _ft_info_has_fields

    # Metadata containing "version" string must NOT falsely satisfy required indexed fields
    legacy_info = {
        b"index_name": b"idx:legacy",
        b"index_version": 2,
        b"attributes": [
            {b"identifier": b"query", b"attribute": b"query", b"type": b"TEXT"},
            {b"identifier": b"embedding", b"attribute": b"embedding", b"type": b"VECTOR"},
        ],
    }
    assert _ft_info_has_fields(legacy_info, {"audience", "version", "embedding"}) is False
    assert _extract_ft_info_fields(legacy_info) == {"query", "embedding"}

    # Real Redis 8 index created by HybridResponseCache must parse cleanly & mark query/created_at NOINDEX
    make_cache, client, _, _, index_name = isolated_redis_cache
    cache = make_cache(embedder=_DeterministicEmbedder({"test": _unit_vec(384, {0: 1.0})}))
    assert cache.set("Test schema?", "OK.", ["- A.pdf (trang 1)"]) is True
    real_info = client.execute_command("FT.INFO", index_name)
    assert _ft_info_has_fields(real_info, {"audience", "version", "embedding"}) is True


def test_invalidate_uses_unlink_and_l1_uses_getex(isolated_redis_cache, monkeypatch):
    make_cache, client, _, _, _ = isolated_redis_cache
    cache = make_cache(embedder=_DeterministicEmbedder({"a": _unit_vec(384, {0: 1.0})}))

    assert cache.set("Câu hỏi test GETEX?", "Đáp án GETEX.", ["- A.pdf (trang 1)"]) is True

    # Spy on getex vs get/expire on L1 HIT
    getex_calls = 0
    real_getex = client.getex

    def _spy_getex(*args, **kwargs):
        nonlocal getex_calls
        getex_calls += 1
        return real_getex(*args, **kwargs)

    monkeypatch.setattr(client, "getex", _spy_getex)
    hit = cache.get("câu hỏi test getex")
    assert hit.hit is True
    assert hit.hit_type == "exact"
    assert getex_calls == 1

    # Spy on unlink and forbid synchronous DEL during invalidate_rag_cache
    unlink_calls = 0
    real_unlink = client.unlink

    def _spy_unlink(*args, **kwargs):
        nonlocal unlink_calls
        unlink_calls += 1
        return real_unlink(*args, **kwargs)

    def _forbid_del(*args, **kwargs):
        raise AssertionError("invalidate_rag_cache should use UNLINK instead of DEL")

    monkeypatch.setattr(client, "unlink", _spy_unlink)
    monkeypatch.setattr(client, "delete", _forbid_del)

    deleted = cache.invalidate_rag_cache()
    assert deleted == 2
    assert unlink_calls >= 1


def test_self_contained_policy_hits_and_writes_cache_during_multiturn_chat(
    isolated_redis_cache, monkeypatch
):
    """Self-contained policy questions in an ongoing chat (history_msgs > 0) MUST write & hit L1/L2 cache."""
    make_cache, _, _, _, _ = isolated_redis_cache
    embedder = _DeterministicEmbedder({"trả thêm phí": _unit_vec(384, {0: 1.0})})
    cache = make_cache(embedder=embedder)

    ollama_calls = 0

    def fake_ollama(**kwargs):
        nonlocal ollama_calls
        ollama_calls += 1
        if ollama_calls == 1:
            return _make_response(
                tool_calls=[
                    _FakeToolCall("search_knowledge", {"query": "trả thêm phí sử dụng sân lâu hơn"})
                ]
            )
        return _make_response(content="Khách hàng cần thanh toán thêm phí phát sinh nếu chơi quá giờ.")

    monkeypatch.setattr(ai_model.ollama, "chat", fake_ollama)
    monkeypatch.setattr(
        ai_model,
        "execute_tool",
        lambda name, args, auth_context=None: (
            f"Phí phát sinh khi chơi quá giờ.{SOURCES_DELIMITER}- KH.pdf (trang 8)"
        ),
    )

    chat_history = [
        {"role": "user", "content": "xin chào bạn"},
        {"role": "assistant", "content": "Chào bạn! Tôi có thể giúp gì?"},
    ]
    q = "Tôi có phải trả thêm phí nếu muốn sử dụng sân lâu hơn thời gian đã đặt không?"

    # Turn 2 (history_msgs=2): MISS -> calls RAG -> WRITES cache!
    ans1, meta1 = ai_model.chatbot_with_meta(q, history=chat_history, cache=cache)
    assert meta1["hit_type"] == "miss"
    assert meta1["cache_written"] is True
    assert ollama_calls == 2
    assert "Nguồn:" in ans1

    # Turn 3 (history_msgs=4): exact same self-contained question -> L1 HIT without calling Ollama!
    ans2, meta2 = ai_model.chatbot_with_meta(q, history=chat_history, cache=cache)
    assert meta2["hit_type"] == "exact"
    assert meta2["similarity"] == pytest.approx(1.0)
    assert meta2["tools_called"] == []
    assert ollama_calls == 2
    assert "Nguồn:" in ans2
