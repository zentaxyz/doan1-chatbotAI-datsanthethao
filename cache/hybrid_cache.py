"""Two-tier Hybrid Response Cache (L1 Exact + L2 Redis 8 Vector Semantic)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import struct
import threading
import time
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import redis

from .config import CacheConfig, load_cache_config
from utils.telemetry import get_current_tracer

logger = logging.getLogger(__name__)

HitType = Literal["exact", "semantic", "miss"]

_MULTI_SPACE_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"[\s?!.,]+$")
_SCAN_BATCH_SIZE = 200

_CHU_SAN_RE = re.compile(
    r"(?:\bchủ sân\b|\bđối soát\b|\bhoa hồng\b|\bniêm yết\b|\bkhóa khung giờ\b|"
    r"quản lý nhiều sân|sân gặp sự cố|hủy đơn sát giờ|bồi thường cho khách hàng|"
    r"quảng bá|thu hút khách hàng|trở thành chủ sân|xác minh quyền quản lý sân|xét duyệt)",
    re.IGNORECASE,
)
_KHACH_HANG_RE = re.compile(
    r"(?:\bkhách hàng\b|\bngười chơi\b|\bkhách đặt\b|"
    r"đặt cọc|đến muộn|không thể đến sân|hoàn lại tiền|chờ xác nhận|đơn đặt sân của tôi)",
    re.IGNORECASE,
)


def normalize_query(query: str) -> str:
    """Normalize a user query for L1 exact lookup and consistent hashing.

    Steps: Unicode NFC -> strip + lowercase -> collapse whitespace ->
    strip trailing ``? ! . ,`` punctuation.
    """
    text = unicodedata.normalize("NFC", str(query or "")).strip().lower()
    text = _MULTI_SPACE_RE.sub(" ", text)
    text = _TRAILING_PUNCT_RE.sub("", text)
    return text


def detect_query_audience(normalized_query: str) -> str:
    """Infer audience tag (``chu_san`` | ``khach_hang`` | ``chung``) to prevent L2 cross-audience hits."""
    has_owner = bool(_CHU_SAN_RE.search(normalized_query))
    has_customer = bool(_KHACH_HANG_RE.search(normalized_query))
    if has_owner and not has_customer:
        return "chu_san"
    if has_customer and not has_owner:
        return "khach_hang"
    return "chung"


def _query_hash(normalized_query: str) -> str:
    return hashlib.sha256(normalized_query.encode("utf-8")).hexdigest()[:16]


def _pack_float32(vector: Sequence[float]) -> bytes:
    return struct.pack(f"<{len(vector)}f", *(float(x) for x in vector))


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return "" if value is None else str(value)


def _parse_sources(raw: Any) -> list[str]:
    if isinstance(raw, list):
        return [str(item) for item in raw if str(item).strip()]
    text = _decode_str(raw).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [str(item) for item in parsed if str(item).strip()]
    except json.JSONDecodeError:
        pass
    return [line.strip() for line in text.splitlines() if line.strip()]


def _parse_ft_search_top1(response: Any) -> tuple[str | None, dict[str, str]] | None:
    """Parse top-1 ``(doc_key, fields)`` from Redis ``FT.SEARCH`` (supports RESP2 and RESP3)."""
    if not response:
        return None

    # RESP3 dict format: {b"total_results": 1, b"results": [{b"id": ..., b"extra_attributes": {...}}]}
    if isinstance(response, dict):
        results = response.get(b"results") or response.get("results") or []
        if not results:
            return None
        first = results[0]
        doc_key = _decode_str(first.get(b"id") or first.get("id") or "") or None
        attrs = first.get(b"extra_attributes") or first.get("extra_attributes") or {}
        if isinstance(attrs, dict):
            return doc_key, {_decode_str(k): _decode_str(v) for k, v in attrs.items()}
        return None

    # RESP2 list format: [total_count, doc_key, [field1, val1, field2, val2, ...]]
    if isinstance(response, (list, tuple)):
        if len(response) < 3 or int(response[0]) < 1:
            return None
        doc_key = _decode_str(response[1]) or None
        raw_fields = response[2]
        if isinstance(raw_fields, dict):
            return doc_key, {_decode_str(k): _decode_str(v) for k, v in raw_fields.items()}
        if isinstance(raw_fields, (list, tuple)):
            parsed: dict[str, str] = {}
            for i in range(0, len(raw_fields) - 1, 2):
                parsed[_decode_str(raw_fields[i])] = _decode_str(raw_fields[i + 1])
            return (doc_key, parsed) if parsed else None
    return None


def _parse_ft_search_topk(
    response: Any,
) -> list[tuple[str | None, dict[str, str]]]:
    """Parse all returned ``(doc_key, fields)`` from Redis ``FT.SEARCH`` (RESP2 and RESP3)."""
    out: list[tuple[str | None, dict[str, str]]] = []
    if not response:
        return out

    if isinstance(response, dict):
        results = response.get(b"results") or response.get("results") or []
        for item in results:
            doc_key = _decode_str(item.get(b"id") or item.get("id") or "") or None
            attrs = item.get(b"extra_attributes") or item.get("extra_attributes") or {}
            if isinstance(attrs, dict) and attrs:
                out.append(
                    (doc_key, {_decode_str(k): _decode_str(v) for k, v in attrs.items()})
                )
        return out

    if isinstance(response, (list, tuple)) and len(response) >= 3:
        try:
            total = int(response[0])
        except (TypeError, ValueError):
            return out
        if total < 1:
            return out
        for i in range(1, len(response) - 1, 2):
            doc_key = _decode_str(response[i]) or None
            raw_fields = response[i + 1]
            if isinstance(raw_fields, dict):
                out.append(
                    (doc_key, {_decode_str(k): _decode_str(v) for k, v in raw_fields.items()})
                )
            elif isinstance(raw_fields, (list, tuple)):
                parsed: dict[str, str] = {}
                for j in range(0, len(raw_fields) - 1, 2):
                    parsed[_decode_str(raw_fields[j])] = _decode_str(raw_fields[j + 1])
                if parsed:
                    out.append((doc_key, parsed))
    return out


_OPPOSITE_TERM_GROUPS: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (
        re.compile(r"ngày thường|trong tuần|ngày trong tuần"),
        re.compile(r"cuối tuần|chủ nhật|thứ 7|thứ bảy|ngày lễ|ngày tết"),
    ),
    (
        re.compile(r"mưa phùn|mưa nhẹ|mưa nhỏ|ngại ướt|vẫn đá bình thường|vẫn sử dụng bình thường"),
        re.compile(r"mưa to|mưa lớn|sấm sét|giông bão|ngập úng|ngập lụt|mưa ngập"),
    ),
    (
        re.compile(r"trước giờ"),
        re.compile(r"quá giờ|đánh thêm|chơi thêm"),
    ),
    (
        re.compile(r"đăng ký|tạo tài khoản|mở tài khoản"),
        re.compile(r"đăng nhập"),
    ),
    (
        re.compile(r"đăng ký|tạo tài khoản|mở tài khoản|đăng nhập"),
        re.compile(r"quên mật khẩu|khôi phục mật khẩu|mất mật khẩu|đặt lại mật khẩu|lấy lại mật khẩu"),
    ),
)
_UNIT_NUM_RES: dict[str, re.Pattern[str]] = {
    "hour": re.compile(r"(\d+)\s*(?:giờ|tiếng)\b"),
    "day": re.compile(r"(\d+)\s*ngày\b"),
    "percent": re.compile(r"(\d+)\s*%"),
}
_MINUTE_RE = re.compile(r"(\d+)\s*phút\b")
_MINUTE_BOUND_RE = re.compile(r"(?:hơn|quá|trên)\s*(\d+)\s*phút\b")


def _has_semantic_conflict(q1: str, q2: str) -> bool:
    """Fast guard rejecting L2 candidates whose key conditions or figures contradict each other."""
    a, b = normalize_query(q1), normalize_query(q2)
    for left, right in _OPPOSITE_TERM_GROUPS:
        if (left.search(a) and right.search(b)) or (right.search(a) and left.search(b)):
            return True

    for pat in _UNIT_NUM_RES.values():
        sa, sb = set(pat.findall(a)), set(pat.findall(b))
        if sa and sb and sa != sb:
            return True

    ma, mb = set(_MINUTE_RE.findall(a)), set(_MINUTE_RE.findall(b))
    if ma and mb and ma != mb:
        bound_a = _MINUTE_BOUND_RE.search(a)
        bound_b = _MINUTE_BOUND_RE.search(b)
        if bound_a and all(int(x) > int(bound_a.group(1)) for x in mb):
            return False
        if bound_b and all(int(x) > int(bound_b.group(1)) for x in ma):
            return False
        return True
    return False


def _extract_ft_info_fields(info: Any) -> set[str]:
    """Extract indexed attribute names from ``FT.INFO`` (supports RESP3 dict & RESP2 list)."""
    raw_attrs: Any = None
    if isinstance(info, dict):
        raw_attrs = info.get(b"attributes") or info.get("attributes")
    elif isinstance(info, (list, tuple)):
        for i in range(0, len(info) - 1, 2):
            if _decode_str(info[i]) == "attributes":
                raw_attrs = info[i + 1]
                break

    if not isinstance(raw_attrs, (list, tuple)):
        return set()

    fields: set[str] = set()
    for entry in raw_attrs:
        if isinstance(entry, dict):
            for key in (b"identifier", "identifier", b"attribute", "attribute"):
                if key in entry:
                    val = _decode_str(entry[key]).strip()
                    if val:
                        fields.add(val)
        elif isinstance(entry, (list, tuple)):
            for i in range(0, len(entry) - 1, 2):
                k = _decode_str(entry[i])
                if k in ("identifier", "attribute"):
                    val = _decode_str(entry[i + 1]).strip()
                    if val:
                        fields.add(val)
    return fields


def _ft_info_has_fields(info: Any, required: set[str]) -> bool:
    """Check whether an existing RediSearch index already includes ``required`` attributes."""
    found = _extract_ft_info_fields(info)
    return required.issubset(found)


@dataclass(frozen=True)
class CacheLookupResult:
    """Outcome of a Hybrid Response Cache lookup."""

    hit: bool
    hit_type: HitType
    answer: str | None = None
    sources: list[str] = field(default_factory=list)
    similarity: float | None = None
    latency_ms: float = 0.0
    matched_query: str | None = None
    query_vector_bytes: bytes | None = field(default=None, repr=False)


class HybridResponseCache:
    """Two-tier Redis 8 response cache for static RAG answers.

    - **L1 Exact:** Normalized query -> versioned SHA-256 key -> JSON value with TTL.
    - **L2 Semantic:** Redis 8 HNSW Vector Search (``FLOAT32``, ``DIM 384``, ``COSINE``)
      with ``version`` + ``audience`` TAG pre-filtering, reusing the process-wide ONNX
      ``intfloat/multilingual-e5-small`` embedder.
    - **Resilience:** Circuit breaker on connection/timeout errors + graceful fallback.
    """

    def __init__(
        self,
        config: CacheConfig | None = None,
        *,
        redis_client: redis.Redis | None = None,
        embedder: Any | None = None,
        reranker: Any | None = None,
    ) -> None:
        self.config = config or load_cache_config()
        self._client = redis_client or self._build_client(self.config)
        self._embedder = embedder
        self._custom_embedder = embedder is not None
        self._reranker = reranker
        self._index_lock = threading.Lock()
        self._index_ready = False
        self._semantic_degraded = False

        # Circuit breaker state (monotonic timestamp)
        self._circuit_lock = threading.Lock()
        self._circuit_open_until: float = 0.0

        # Thread-safe observability counters
        self._stats_lock = threading.Lock()
        self._stats: dict[str, Any] = {
            "exact_hits": 0,
            "semantic_hits": 0,
            "misses": 0,
            "writes": 0,
            "errors": 0,
            "circuit_skips": 0,
            "invalidations": 0,
            "total_lookup_ms": 0.0,
        }

    @staticmethod
    def _build_client(cfg: CacheConfig) -> redis.Redis:
        return redis.Redis(
            host=cfg.redis_host,
            port=cfg.redis_port,
            db=cfg.redis_db,
            username=cfg.redis_username,
            password=cfg.redis_password,
            ssl=cfg.redis_ssl,
            max_connections=cfg.redis_max_connections,
            health_check_interval=30,
            client_name=cfg.redis_client_name,
            socket_connect_timeout=cfg.socket_timeout,
            socket_timeout=cfg.socket_timeout,
            decode_responses=False,
        )

    @property
    def enabled(self) -> bool:
        return self.config.enabled

    @property
    def semantic_enabled(self) -> bool:
        return self.config.enabled and self.config.semantic_enabled and not self._semantic_degraded

    @property
    def circuit_open(self) -> bool:
        return time.monotonic() < self._circuit_open_until

    def _inc_stat(self, key: str, delta: int | float = 1) -> None:
        with self._stats_lock:
            self._stats[key] = self._stats.get(key, 0) + delta

    def get_cache_stats(self) -> dict[str, Any]:
        """Return live cache metrics and health state (suitable for ``/health`` or ``/metrics``)."""
        with self._stats_lock:
            snap = dict(self._stats)
        exact_hits = int(snap["exact_hits"])
        semantic_hits = int(snap["semantic_hits"])
        misses = int(snap["misses"])
        total_lookups = exact_hits + semantic_hits + misses
        hit_rate = ((exact_hits + semantic_hits) / total_lookups) if total_lookups else 0.0
        avg_lookup_ms = (
            float(snap["total_lookup_ms"]) / total_lookups if total_lookups else 0.0
        )
        return {
            "enabled": self.enabled,
            "semantic_enabled": self.semantic_enabled,
            "semantic_degraded": self._semantic_degraded,
            "circuit_open": self.circuit_open,
            "version_tag": self.config.version_tag,
            "exact_hits": exact_hits,
            "semantic_hits": semantic_hits,
            "misses": misses,
            "total_lookups": total_lookups,
            "hit_rate": round(hit_rate, 4),
            "avg_lookup_ms": round(avg_lookup_ms, 2),
            "writes": int(snap["writes"]),
            "errors": int(snap["errors"]),
            "circuit_skips": int(snap["circuit_skips"]),
            "invalidations": int(snap["invalidations"]),
        }

    def reset_circuit(self) -> None:
        """Manually close the circuit breaker (useful in tests or recovery hooks)."""
        with self._circuit_lock:
            self._circuit_open_until = 0.0

    def _handle_redis_error(self, op: str, exc: redis.RedisError) -> None:
        self._inc_stat("errors")
        if isinstance(exc, (redis.ConnectionError, redis.TimeoutError)):
            cooldown = self.config.circuit_cooldown_seconds
            if cooldown > 0:
                now = time.monotonic()
                with self._circuit_lock:
                    was_open = now < self._circuit_open_until
                    self._circuit_open_until = now + cooldown
                if not was_open:
                    logger.warning(
                        "Redis %s failed (%s); opening cache circuit breaker for %.0fs.",
                        op,
                        exc,
                        cooldown,
                    )
                return
        logger.warning("Redis %s failed: %s", op, exc)

    def _scope_version_tag(self, scope: str | None = None) -> str:
        """Isolate L1/L2 cache namespaces per scope while keeping ``scope=None`` unchanged."""
        if not scope:
            return self.config.version_tag
        cleaned = re.sub(r"[^a-z0-9_]+", "_", str(scope).strip().lower()).strip("_")
        if not cleaned:
            return self.config.version_tag
        return f"{self.config.version_tag}__{cleaned}"

    def _exact_key(self, normalized: str, scope: str | None = None) -> str:
        return f"{self.config.exact_prefix}{self._scope_version_tag(scope)}:{_query_hash(normalized)}"

    def _semantic_key(self, normalized: str, scope: str | None = None) -> str:
        return f"{self.config.semantic_prefix}{self._scope_version_tag(scope)}:{_query_hash(normalized)}"

    def _get_embedder(self) -> Any:
        """Lazily reuse the existing ONNX E5 singleton (never loads a second model copy)."""
        if self._embedder is None:
            from functions.knowledge.models.embedding import get_embedder

            self._embedder = get_embedder()
        return self._embedder

    def _should_use_reranker(self) -> bool:
        if not self.config.semantic_rerank_enabled:
            return False
        # Injected mock embedders (unit tests) skip Jina unless a reranker is explicitly injected.
        return self._reranker is not None or not self._custom_embedder

    def _get_reranker(self) -> Any:
        if self._reranker is None:
            from functions.knowledge.models.reranker import get_reranker

            self._reranker = get_reranker()
        return self._reranker

    def _verify_candidate(
        self,
        raw_query: str,
        normalized: str,
        matched_query: str,
        similarity: float | None = None,
    ) -> bool:
        """Dual-band symmetric Jina verification with semantic conflict guard.

        - For ``0.85 <= E5 < 0.92``: require ``min(fwd, rev) >= threshold`` (strict).
        - For ``E5 >= 0.92``: allow ``avg(fwd, rev) >= threshold`` and ``min(fwd, rev) >= 0.45``
          to catch heavily reworded synonyms without increasing false positives.
        """
        matched_norm = normalize_query(matched_query)
        if not matched_norm:
            return False
        if _has_semantic_conflict(normalized, matched_norm):
            return False
        if not self._should_use_reranker():
            return True
        q_text = raw_query.strip() or normalized
        c_text = matched_query.strip() or matched_norm
        try:
            rr = self._get_reranker()
            fwd = float(rr.score_pairs(q_text, [c_text])[0])
            rev = float(rr.score_pairs(c_text, [q_text])[0])
        except Exception as exc:
            logger.warning("L2 reranker verification failed; rejecting candidate: %s", exc)
            return False
        thr = self.config.semantic_rerank_threshold
        if similarity is not None and similarity >= 0.92:
            avg_score = (fwd + rev) / 2.0
            return avg_score >= thr and min(fwd, rev) >= max(0.45, thr - 0.10)
        return min(fwd, rev) >= thr

    def _embed_query_bytes(self, text: str) -> bytes | None:
        try:
            vec = self._get_embedder().embed_query(text)
        except Exception as exc:
            logger.warning("Hybrid cache embedding failed; skipping L2: %s", exc)
            return None
        if len(vec) != self.config.embedding_dim:
            logger.warning(
                "Hybrid cache expected %d-dim vector, got %d; skipping L2",
                self.config.embedding_dim,
                len(vec),
            )
            return None
        return _pack_float32(vec)

    def _ensure_semantic_index(self) -> bool:
        """Create Redis 8 HNSW vector index if absent; degrade to L1-only if unsupported."""
        if not self.semantic_enabled or self.circuit_open:
            return False
        if self._index_ready:
            return True

        with self._index_lock:
            if self._index_ready:
                return True
            if self._semantic_degraded:
                return False

            if self.config.redis_db != 0:
                self._semantic_degraded = True
                logger.warning(
                    "Redis 8 Vector Search requires DB 0 (configured redis_db=%d); "
                    "degrading semantic cache to L1-only.",
                    self.config.redis_db,
                )
                return False

            idx = self.config.semantic_index_name
            try:
                info = self._client.execute_command("FT.INFO", idx)
                if _ft_info_has_fields(info, {"audience", "version", "embedding"}):
                    self._index_ready = True
                    return True
                # Existing legacy index lacks audience/version TAG fields -> recreate schema (keep keys)
                logger.info("Upgrading Redis semantic index '%s' schema with audience/version TAGs.", idx)
                self._client.execute_command("FT.DROPINDEX", idx)
            except redis.ResponseError as exc:
                msg = str(exc).lower()
                if "unknown command" in msg:
                    self._semantic_degraded = True
                    logger.warning(
                        "Redis Search module unavailable (%s); degrading cache to L1-only.",
                        exc,
                    )
                    return False
                # Index does not exist yet -> create it below
            except redis.RedisError as exc:
                self._handle_redis_error(f"FT.INFO({idx})", exc)
                return False

            try:
                self._client.execute_command(
                    "FT.CREATE",
                    idx,
                    "ON",
                    "HASH",
                    "PREFIX",
                    "1",
                    self.config.semantic_prefix,
                    "SCHEMA",
                    "query",
                    "TEXT",
                    "NOINDEX",
                    "answer",
                    "TEXT",
                    "NOINDEX",
                    "sources",
                    "TEXT",
                    "NOINDEX",
                    "audience",
                    "TAG",
                    "version",
                    "TAG",
                    "created_at",
                    "NUMERIC",
                    "NOINDEX",
                    "embedding",
                    "VECTOR",
                    "HNSW",
                    "6",
                    "TYPE",
                    "FLOAT32",
                    "DIM",
                    str(self.config.embedding_dim),
                    "DISTANCE_METRIC",
                    "COSINE",
                )
                self._index_ready = True
                logger.info(
                    "Created Redis semantic cache index '%s' (prefix=%s, dim=%d)",
                    idx,
                    self.config.semantic_prefix,
                    self.config.embedding_dim,
                )
                return True
            except redis.ResponseError as exc:
                msg = str(exc).lower()
                if "index already exists" in msg:
                    self._index_ready = True
                    return True
                self._semantic_degraded = True
                logger.warning(
                    "Cannot create Redis semantic index '%s' (%s); degrading cache to L1-only.",
                    idx,
                    exc,
                )
                return False
            except redis.RedisError as exc:
                self._handle_redis_error(f"FT.CREATE({idx})", exc)
                return False

    def _refresh_ttl(self, key: str) -> None:
        if not self.config.sliding_ttl:
            return
        try:
            self._client.expire(key, self.config.ttl_seconds)
        except redis.RedisError:
            pass

    def _set_exact(
        self,
        exact_key: str,
        query: str,
        answer: str,
        sources: Sequence[str],
        *,
        ttl_seconds: int | None = None,
    ) -> bool:
        payload = json.dumps(
            {
                "query": query,
                "answer": answer,
                "sources": list(sources),
                "created_at": time.time(),
            },
            ensure_ascii=False,
        )
        effective_ttl = (
            max(1, int(ttl_seconds))
            if ttl_seconds is not None
            else self.config.ttl_seconds
        )
        try:
            self._client.set(
                exact_key,
                payload.encode("utf-8"),
                ex=effective_ttl,
            )
            return True
        except redis.RedisError as exc:
            self._handle_redis_error("L1 SET", exc)
            return False

    def _get_exact(self, exact_key: str) -> tuple[str, list[str], str] | None:
        refreshed_atomically = False
        try:
            if self.config.sliding_ttl and hasattr(self._client, "getex"):
                raw = self._client.getex(exact_key, ex=self.config.ttl_seconds)
                refreshed_atomically = True
            else:
                raw = self._client.get(exact_key)
        except redis.RedisError as exc:
            self._handle_redis_error("L1 GET", exc)
            return None

        if not raw:
            return None
        try:
            data = json.loads(_decode_str(raw))
        except json.JSONDecodeError:
            return None
        answer = str(data.get("answer") or "").strip()
        if not answer:
            return None
        if not refreshed_atomically:
            self._refresh_ttl(exact_key)
        sources = _parse_sources(data.get("sources"))
        matched_query = str(data.get("query") or "")
        return answer, sources, matched_query

    def _build_semantic_filter(self, audience: str, scope: str | None = None) -> str:
        ver = self._scope_version_tag(scope)
        if audience == "chu_san":
            # Strictly isolate owner queries from generic/customer entries
            return f"(@version:{{{ver}}} @audience:{{chu_san}})"
        if audience == "khach_hang":
            return f"(@version:{{{ver}}} @audience:{{khach_hang|chung}})"
        return f"(@version:{{{ver}}} @audience:{{chung|khach_hang}})"

    def _get_semantic(
        self,
        raw_query: str,
        normalized: str,
        audience: str,
        scope: str | None = None,
    ) -> tuple[str | None, list[str] | None, str | None, float | None, bytes | None]:
        if not self.semantic_enabled or self.circuit_open or not self._ensure_semantic_index():
            return None, None, None, None, None

        vec_bytes = self._embed_query_bytes(normalized)
        if vec_bytes is None:
            return None, None, None, None, None

        pre_filter = self._build_semantic_filter(audience, scope=scope)
        knn_query = f"{pre_filter}=>[KNN 3 @embedding $vec AS score]"

        timeout_ms = str(max(50, int(self.config.socket_timeout * 1000)))
        raw_res = None
        for attempt in range(2):
            try:
                raw_res = self._client.execute_command(
                    "FT.SEARCH",
                    self.config.semantic_index_name,
                    knn_query,
                    "PARAMS",
                    "2",
                    "vec",
                    vec_bytes,
                    "RETURN",
                    "5",
                    "query",
                    "answer",
                    "sources",
                    "audience",
                    "score",
                    "SORTBY",
                    "score",
                    "ASC",
                    "TIMEOUT",
                    timeout_ms,
                    "DIALECT",
                    "2",
                )
                break
            except redis.ResponseError as exc:
                msg = str(exc).lower()
                missing_idx = (
                    "no such index" in msg
                    or "index not found" in msg
                    or "search_index_not_found" in msg
                )
                if missing_idx:
                    with self._index_lock:
                        self._index_ready = False
                    if attempt == 0 and self._ensure_semantic_index():
                        logger.info(
                            "Redis L2 index '%s' was missing (e.g. FLUSHDB/restart); recreated and retrying search.",
                            self.config.semantic_index_name,
                        )
                        continue
                    return None, None, None, None, vec_bytes
                self._semantic_degraded = True
                logger.warning(
                    "Redis L2 FT.SEARCH error (%s); degrading cache to L1-only.", exc
                )
                return None, None, None, None, vec_bytes
            except redis.RedisError as exc:
                self._handle_redis_error("L2 GET", exc)
                return None, None, None, None, vec_bytes

        candidates = _parse_ft_search_topk(raw_res)
        if not candidates:
            return None, None, None, None, vec_bytes

        best_similarity: float | None = None
        for doc_key, doc in candidates:
            doc_audience = doc.get("audience", "chung") or "chung"
            if (audience == "chu_san") != (doc_audience == "chu_san"):
                continue
            if audience != "chung" and doc_audience != "chung" and audience != doc_audience:
                continue

            try:
                cosine_distance = float(doc["score"])
            except (KeyError, TypeError, ValueError):
                continue

            similarity = 1.0 - cosine_distance
            if best_similarity is None or similarity > best_similarity:
                best_similarity = similarity
            if similarity < self.config.semantic_similarity_threshold:
                continue

            answer = doc.get("answer", "").strip()
            if not answer:
                continue
            matched_query = doc.get("query", "")
            if not self._verify_candidate(raw_query, normalized, matched_query, similarity=similarity):
                continue

            if doc_key:
                self._refresh_ttl(doc_key)
            sources = _parse_sources(doc.get("sources"))
            return answer, sources, matched_query, similarity, vec_bytes

        return None, None, None, best_similarity, vec_bytes

    def get(self, query: str, *, scope: str | None = None) -> CacheLookupResult:
        """Check L1 Exact -> L2 Semantic cache. Always fails gracefully on Redis errors."""
        started = time.perf_counter()
        tracer = get_current_tracer()
        if not self.enabled:
            if tracer is not None:
                tracer.record_cache("BYPASS", 0.0, None)
            return CacheLookupResult(hit=False, hit_type="miss", latency_ms=0.0)

        normalized = normalize_query(query)
        if not normalized:
            if tracer is not None:
                tracer.record_cache("BYPASS", 0.0, None)
            return CacheLookupResult(hit=False, hit_type="miss", latency_ms=0.0)

        if self.circuit_open:
            self._inc_stat("circuit_skips")
            self._inc_stat("misses")
            if tracer is not None:
                tracer.record_cache("BYPASS", 0.0, None)
            return CacheLookupResult(hit=False, hit_type="miss", latency_ms=0.0)

        exact_key = self._exact_key(normalized, scope=scope)
        exact_hit = self._get_exact(exact_key)
        if exact_hit is not None:
            answer, sources, matched_query = exact_hit
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._inc_stat("exact_hits")
            self._inc_stat("total_lookup_ms", latency_ms)
            if tracer is not None:
                tracer.record_cache("L1_HIT", latency_ms, None)
            logger.info("Cache HIT [exact] latency_ms=%.2f key=%s", latency_ms, exact_key)
            return CacheLookupResult(
                hit=True,
                hit_type="exact",
                answer=answer,
                sources=sources,
                similarity=1.0,
                latency_ms=latency_ms,
                matched_query=matched_query,
            )

        audience = detect_query_audience(normalized)
        sem_answer, sem_sources, sem_query, similarity, vec_bytes = self._get_semantic(
            query, normalized, audience, scope=scope
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        self._inc_stat("total_lookup_ms", latency_ms)

        if sem_answer is not None and sem_sources is not None:
            self._inc_stat("semantic_hits")
            if tracer is not None:
                tracer.record_cache("L2_HIT", latency_ms, similarity)
            # Promote L2 hit into L1 exact cache for sub-millisecond future hits
            self._set_exact(exact_key, query.strip(), sem_answer, sem_sources)
            logger.info(
                "Cache HIT [semantic] audience=%s similarity=%.4f latency_ms=%.2f",
                audience,
                similarity or 0.0,
                latency_ms,
            )
            return CacheLookupResult(
                hit=True,
                hit_type="semantic",
                answer=sem_answer,
                sources=sem_sources,
                similarity=similarity,
                latency_ms=latency_ms,
                matched_query=sem_query,
                query_vector_bytes=vec_bytes,
            )

        self._inc_stat("misses")
        if tracer is not None:
            tracer.record_cache("MISS", latency_ms, similarity)
        logger.debug(
            "Cache MISS latency_ms=%.2f best_similarity=%s",
            latency_ms,
            f"{similarity:.4f}" if similarity is not None else "n/a",
        )
        return CacheLookupResult(
            hit=False,
            hit_type="miss",
            similarity=similarity,
            latency_ms=latency_ms,
            query_vector_bytes=vec_bytes,
        )

    def set(
        self,
        query: str,
        answer: str,
        sources: Sequence[str] = (),
        *,
        query_vector_bytes: bytes | None = None,
        scope: str | None = None,
        ttl_seconds: int | None = None,
        audience: str | None = None,
    ) -> bool:
        """Write a validated static RAG response into L1 Exact and L2 Semantic caches."""
        if not self.enabled:
            return False
        if self.circuit_open:
            self._inc_stat("circuit_skips")
            return False

        normalized = normalize_query(query)
        clean_answer = str(answer or "").strip()
        if not normalized or not clean_answer:
            return False

        effective_ttl = (
            max(1, int(ttl_seconds))
            if ttl_seconds is not None
            else self.config.ttl_seconds
        )
        clean_sources = list(dict.fromkeys(str(s).strip() for s in sources if str(s).strip()))
        exact_key = self._exact_key(normalized, scope=scope)
        l1_ok = self._set_exact(
            exact_key,
            query.strip(),
            clean_answer,
            clean_sources,
            ttl_seconds=effective_ttl,
        )

        l2_ok = False
        if self.semantic_enabled and not self.circuit_open and self._ensure_semantic_index():
            expected_bytes = self.config.embedding_dim * 4
            vec_bytes = (
                query_vector_bytes
                if (
                    query_vector_bytes is not None
                    and len(query_vector_bytes) == expected_bytes
                )
                else self._embed_query_bytes(normalized)
            )
            if vec_bytes is not None:
                sem_key = self._semantic_key(normalized, scope=scope)
                resolved_audience = (
                    audience.strip().lower()
                    if isinstance(audience, str) and audience.strip() in {"chung", "khach_hang", "chu_san"}
                    else detect_query_audience(normalized)
                )
                ver_tag = self._scope_version_tag(scope)
                try:
                    pipe = self._client.pipeline(transaction=False)
                    pipe.hset(
                        sem_key,
                        mapping={
                            "query": query.strip().encode("utf-8"),
                            "answer": clean_answer.encode("utf-8"),
                            "sources": json.dumps(
                                clean_sources, ensure_ascii=False
                            ).encode("utf-8"),
                            "audience": resolved_audience.encode("utf-8"),
                            "version": ver_tag.encode("utf-8"),
                            "created_at": str(time.time()).encode("utf-8"),
                            "embedding": vec_bytes,
                        },
                    )
                    pipe.expire(sem_key, effective_ttl)
                    pipe.execute()
                    l2_ok = True
                except redis.RedisError as exc:
                    self._handle_redis_error("L2 SET", exc)

        if l1_ok or l2_ok:
            self._inc_stat("writes")
        return l1_ok or l2_ok

    def invalidate_rag_cache(self) -> int:
        """Delete all ``rag:exact:*`` and ``rag:semantic:*`` keys via ``SCAN`` (never ``KEYS *``)."""
        if self.circuit_open:
            self._inc_stat("circuit_skips")
            return 0
        deleted = 0
        patterns = (
            f"{self.config.exact_prefix}*",
            f"{self.config.semantic_prefix}*",
        )
        unlink_fn = getattr(self._client, "unlink", self._client.delete)
        try:
            for pattern in patterns:
                batch: list[Any] = []
                for key in self._client.scan_iter(match=pattern, count=_SCAN_BATCH_SIZE):
                    batch.append(key)
                    if len(batch) >= _SCAN_BATCH_SIZE:
                        deleted += int(unlink_fn(*batch))
                        batch.clear()
                if batch:
                    deleted += int(unlink_fn(*batch))
        except redis.RedisError as exc:
            self._handle_redis_error("INVALIDATE", exc)
            return deleted

        self._inc_stat("invalidations")
        logger.info("Invalidated %d RAG cache key(s).", deleted)
        return deleted
