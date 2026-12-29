from __future__ import annotations

import asyncio
from collections import deque
import json
import logging
import os
import re
import secrets
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import ollama
import redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, Field
from starlette.middleware.gzip import GZipMiddleware

from ai_model import (
    MAX_HISTORY_TURNS,
    MODEL as OLLAMA_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    OLLAMA_THINK_MODE,
    _append_sources,
    _get_cache_scope,
    _is_cache_eligible_query,
    bind_overflow_history,
    bind_prechecked_cache_miss,
    bind_stream_callback,
    bind_web_table_mode,
    chatbot_with_meta,
    get_ollama_client,
)
from backend.logs_dashboard import router as logs_router
from cache import (
    USER_PROFILE_TTL_SECONDS,
    delete_user_profile_cache,
    get_cache_stats,
    get_hybrid_cache,
    get_user_profile_cache,
    profile_cache_key,
    sanitize_profile_payload,
    seed_faq_cache,
    set_user_profile_cache,
)
from database import (
    authenticate_admin,
    authenticate_customer,
    authenticate_owner,
    register_customer,
    register_owner,
)
from functions.knowledge import (
    get_embedder,
    get_reranker,
    get_retriever,
    sync_knowledge,
)
from functions.sql_queries import get_owner_profile, search_customer
from tools.tool_executor import bind_verified_user_session
from utils.telemetry import RequestTracer, bind_tracer, get_aggregator

_REAL_CHATBOT_WITH_META = chatbot_with_meta
COLD_LLM_MAX_CONCURRENT = max(1, int(os.getenv("COLD_LLM_MAX_CONCURRENT", "4")))
COLD_LLM_QUEUE_TIMEOUT_S = max(1.0, float(os.getenv("COLD_LLM_QUEUE_TIMEOUT_S", "15.0")))
_COLD_SEMAPHORES: dict[int, asyncio.Semaphore] = {}


def _get_cold_llm_semaphore() -> asyncio.Semaphore:
    loop_id = id(asyncio.get_running_loop())
    sem = _COLD_SEMAPHORES.get(loop_id)
    if sem is None:
        sem = asyncio.Semaphore(COLD_LLM_MAX_CONCURRENT)
        _COLD_SEMAPHORES[loop_id] = sem
    return sem

logger = logging.getLogger(__name__)

FRONTEND_DIR = BASE_DIR / "frontend"
FRONTEND_PATH = FRONTEND_DIR / "index.html"

_ALLOWED_ROLES = frozenset({"guest", "customer", "chu_san", "admin"})
_PRIVILEGED_ROLES = frozenset({"admin"})
_CUSTOMER_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
_HIT_TYPE_LABELS = {
    "exact": "L1",
    "semantic": "L2",
    "miss": "MISS",
}

_SESSION_COOKIE_NAME = "sportai_admin_session"
_SESSION_TTL_SECONDS = 8 * 3600
_ADMIN_SESSION_REDIS_PREFIX = "auth:session:admin:"
_SESSIONS_LOCK = threading.Lock()
_AUTH_SESSIONS: dict[str, dict[str, Any]] = {}

_USER_SESSION_COOKIE_NAME = "sportai_user_session"
_USER_SESSION_TTL_SECONDS = USER_PROFILE_TTL_SECONDS  # 1 hour
_USER_SESSION_REDIS_PREFIX = "auth:session:user:"
_USER_SESSIONS_LOCK = threading.Lock()
_USER_SESSIONS: dict[str, dict[str, Any]] = {}

RATE_LIMIT_ENABLED = os.getenv("RATE_LIMIT_ENABLED", "1").strip() != "0"
RATE_LIMIT_WINDOW_SECONDS = max(10, int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60")))
RATE_LIMIT_CHAT_PER_MIN = max(5, int(os.getenv("RATE_LIMIT_CHAT_PER_MIN", "30")))
RATE_LIMIT_AUTH_PER_MIN = max(5, int(os.getenv("RATE_LIMIT_AUTH_PER_MIN", "20")))


class _SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding-window rate limiter keyed by client IP / session."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def allow(self, key: str, limit: int) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.get(key)
            if q is None:
                q = deque()
                self._hits[key] = q
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                return False
            q.append(now)
            # Periodic cleanup to bound memory across many transient clients
            if len(self._hits) > 2048:
                stale = [k for k, v in self._hits.items() if not v or v[-1] <= cutoff]
                for k in stale:
                    self._hits.pop(k, None)
            return True

    def clear(self) -> None:
        with self._lock:
            self._hits.clear()


_RATE_LIMITER = _SlidingWindowRateLimiter(window_seconds=RATE_LIMIT_WINDOW_SECONDS)
_CHAT_RATE_LIMIT_PATHS = frozenset({"/api/chat", "/api/chat/stream"})
_AUTH_RATE_LIMIT_PATHS = frozenset(
    {
        "/api/auth/login",
        "/api/auth/user-login",
        "/api/auth/register",
        "/api/auth/register-owner",
    }
)


def _get_session_redis_client() -> Any | None:
    """Reuse the shared Redis connection pool when online (graceful RAM fallback when offline)."""
    try:
        cache = get_hybrid_cache()
        if cache is None or not cache.enabled or cache.circuit_open:
            return None
        return getattr(cache, "_client", None)
    except Exception:
        return None


def _redis_session_set(key: str, payload: dict[str, Any], ttl_seconds: int) -> None:
    client = _get_session_redis_client()
    if client is None:
        return
    try:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        client.set(key, raw, ex=max(60, int(ttl_seconds)))
    except Exception as exc:
        logger.debug("Redis session SET skipped (%s): %s", key, exc)


def _redis_session_get_and_refresh(
    key: str,
    ttl_seconds: int,
    *,
    also_refresh_key: str | None = None,
) -> dict[str, Any] | None:
    client = _get_session_redis_client()
    if client is None:
        return None
    try:
        raw = client.get(key)
        if not raw:
            return None
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
        if not isinstance(data, dict):
            return None
        # Sliding TTL: keep active Tailscale/mobile sessions alive while in use
        ttl = max(60, int(ttl_seconds))
        client.expire(key, ttl)
        if also_refresh_key:
            client.expire(also_refresh_key, ttl)
        return data
    except Exception as exc:
        logger.debug("Redis session GET skipped (%s): %s", key, exc)
        return None


def _redis_session_delete(key: str) -> None:
    client = _get_session_redis_client()
    if client is None:
        return
    try:
        client.delete(key)
    except Exception as exc:
        logger.debug("Redis session DEL skipped (%s): %s", key, exc)


def _get_user_session(request: Request) -> dict[str, Any] | None:
    token = request.cookies.get(_USER_SESSION_COOKIE_NAME)
    if not token:
        return None
    now = time.time()
    redis_key = f"{_USER_SESSION_REDIS_PREFIX}{token}"
    # 1) Try Redis first (persists across server restarts, Sliding TTL 1h)
    session_data = _redis_session_get_and_refresh(redis_key, _USER_SESSION_TTL_SECONDS)
    if session_data is not None and session_data.get("role") and session_data.get("user_id"):
        prof_key = profile_cache_key(session_data["role"], session_data["user_id"])
        if prof_key:
            client = _get_session_redis_client()
            if client is not None:
                try:
                    client.expire(prof_key, _USER_SESSION_TTL_SECONDS)
                except Exception:
                    pass
        with _USER_SESSIONS_LOCK:
            _USER_SESSIONS[token] = {
                "role": session_data["role"],
                "user_id": session_data["user_id"],
                "expires_at": now + _USER_SESSION_TTL_SECONDS,
            }
        return dict(_USER_SESSIONS[token])

    # 2) Fallback to in-memory dict (when Redis is offline)
    with _USER_SESSIONS_LOCK:
        session = _USER_SESSIONS.get(token)
        if session is None:
            return None
        if session["expires_at"] <= now:
            _USER_SESSIONS.pop(token, None)
            delete_user_profile_cache(session["role"], session["user_id"])
            return None
        session["expires_at"] = now + _USER_SESSION_TTL_SECONDS
        return dict(session)


def _clear_user_session_and_cache(request: Request, response: Response) -> None:
    token = request.cookies.get(_USER_SESSION_COOKIE_NAME)
    old_session: dict[str, Any] | None = None
    if token:
        redis_key = f"{_USER_SESSION_REDIS_PREFIX}{token}"
        old_session = _redis_session_get_and_refresh(redis_key, _USER_SESSION_TTL_SECONDS)
        _redis_session_delete(redis_key)
        with _USER_SESSIONS_LOCK:
            mem_old = _USER_SESSIONS.pop(token, None)
            if old_session is None:
                old_session = mem_old
    if old_session is not None and old_session.get("role") and old_session.get("user_id"):
        delete_user_profile_cache(old_session["role"], old_session["user_id"])
    response.delete_cookie(key=_USER_SESSION_COOKIE_NAME, path="/")


def _load_safe_profile_from_db(role: str, user_id: str) -> dict[str, Any] | None:
    if role == "customer":
        rows = search_customer(customer_id=user_id, limit=1)
        return sanitize_profile_payload("customer", rows[0]) if rows else None
    if role == "chu_san":
        prof = get_owner_profile(owner_id=user_id)
        return sanitize_profile_payload("chu_san", prof) if prof else None
    return None


def _establish_user_session_and_cache(
    role: str,
    user_id: str,
    request: Request,
    response: Response,
) -> dict[str, Any] | None:
    # Always delete any previous account's session and Redis profile cache first
    _clear_user_session_and_cache(request, response)
    norm_id = user_id.strip().upper()
    token = secrets.token_urlsafe(32)
    now = time.time()
    session_payload = {
        "role": role,
        "user_id": norm_id,
        "expires_at": now + _USER_SESSION_TTL_SECONDS,
    }
    _redis_session_set(
        f"{_USER_SESSION_REDIS_PREFIX}{token}",
        {"role": role, "user_id": norm_id},
        _USER_SESSION_TTL_SECONDS,
    )
    with _USER_SESSIONS_LOCK:
        expired = [k for k, v in _USER_SESSIONS.items() if v["expires_at"] <= now]
        for k in expired:
            old = _USER_SESSIONS.pop(k, None)
            if old is not None:
                delete_user_profile_cache(old["role"], old["user_id"])
        _USER_SESSIONS[token] = session_payload
    response.set_cookie(
        key=_USER_SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=_USER_SESSION_TTL_SECONDS,
        path="/",
    )
    safe_profile = _load_safe_profile_from_db(role, norm_id)
    if safe_profile is not None:
        set_user_profile_cache(
            role, norm_id, safe_profile, ttl_seconds=_USER_SESSION_TTL_SECONDS
        )
    return safe_profile


def _create_admin_session(admin_info: dict[str, str]) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    redis_payload = {
        "ma_admin": admin_info["ma_admin"],
        "quyen": admin_info["quyen"],
        "role": admin_info["role"],
    }
    _redis_session_set(
        f"{_ADMIN_SESSION_REDIS_PREFIX}{token}",
        redis_payload,
        _SESSION_TTL_SECONDS,
    )
    with _SESSIONS_LOCK:
        # Opportunistic cleanup of expired sessions
        expired = [k for k, v in _AUTH_SESSIONS.items() if v["expires_at"] <= now]
        for k in expired:
            _AUTH_SESSIONS.pop(k, None)
        _AUTH_SESSIONS[token] = {
            **redis_payload,
            "expires_at": now + _SESSION_TTL_SECONDS,
        }
    return token


def _get_admin_session(request: Request) -> dict[str, Any] | None:
    token = request.cookies.get(_SESSION_COOKIE_NAME)
    if not token:
        return None
    now = time.time()
    redis_key = f"{_ADMIN_SESSION_REDIS_PREFIX}{token}"
    # 1) Try Redis first (persists across server restarts, Sliding TTL 8h)
    session_data = _redis_session_get_and_refresh(redis_key, _SESSION_TTL_SECONDS)
    if session_data is not None and session_data.get("ma_admin") and session_data.get("role"):
        with _SESSIONS_LOCK:
            _AUTH_SESSIONS[token] = {
                "ma_admin": session_data["ma_admin"],
                "quyen": session_data.get("quyen", "ADMIN"),
                "role": session_data["role"],
                "expires_at": now + _SESSION_TTL_SECONDS,
            }
        return dict(_AUTH_SESSIONS[token])

    # 2) Fallback to in-memory dict (when Redis is offline)
    with _SESSIONS_LOCK:
        session = _AUTH_SESSIONS.get(token)
        if session is None:
            return None
        if session["expires_at"] <= now:
            _AUTH_SESSIONS.pop(token, None)
            return None
        session["expires_at"] = now + _SESSION_TTL_SECONDS
        return dict(session)


def _delete_admin_session(request: Request) -> None:
    token = request.cookies.get(_SESSION_COOKIE_NAME)
    if not token:
        return
    _redis_session_delete(f"{_ADMIN_SESSION_REDIS_PREFIX}{token}")
    with _SESSIONS_LOCK:
        _AUTH_SESSIONS.pop(token, None)


def _sanitize_log_text(text: str, max_len: int = 120) -> str:
    """Strip control characters/newlines to prevent log forging on terminal."""
    cleaned = re.sub(r"[\r\n\t]+", " ", text).strip()
    if len(cleaned) > max_len:
        return f"{cleaned[:max_len]}..."
    return cleaned


def _format_auth_label(auth_context: dict[str, Any] | None) -> str:
    if not auth_context:
        return "guest"
    role = auth_context.get("role", "unknown")
    cid = auth_context.get("customer_id")
    oid = auth_context.get("ma_chu_san")
    ma_admin = auth_context.get("ma_admin")
    if role == "customer" and cid:
        return f"customer({cid})"
    if role == "chu_san" and oid:
        return f"chu_san({oid})"
    if role in _PRIVILEGED_ROLES and ma_admin:
        return f"{role}({ma_admin})"
    return str(role)


def _resolve_auth_context(
    raw: dict[str, Any] | None,
    admin_session: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Validate and resolve effective auth_context (fail-closed; privileged roles require Admin login)."""
    if raw is None:
        if admin_session is not None:
            return {
                "role": admin_session["role"],
                "ma_admin": admin_session["ma_admin"],
            }
        return None

    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="auth_context không hợp lệ.")

    role = str(raw.get("role") or "").strip().lower()
    if role not in _ALLOWED_ROLES:
        raise HTTPException(
            status_code=400,
            detail="Vai trò trong auth_context không hợp lệ (chỉ hỗ trợ guest, customer, chu_san, admin).",
        )

    if role == "guest":
        return None

    if role == "customer":
        raw_cid = str(raw.get("customer_id") or "").strip().upper()
        if not raw_cid or not _CUSTOMER_ID_RE.match(raw_cid):
            raise HTTPException(
                status_code=400,
                detail="Mã khách hàng (customer_id) không hợp lệ (vd: KH001).",
            )
        return {"role": "customer", "customer_id": raw_cid}

    if role == "chu_san":
        raw_oid = (
            str(raw.get("ma_chu_san") or raw.get("owner_id") or "").strip().upper()
        )
        if not raw_oid or not _CUSTOMER_ID_RE.match(raw_oid):
            raise HTTPException(
                status_code=400,
                detail="Mã chủ sân (ma_chu_san) không hợp lệ (vd: MCS01).",
            )
        return {"role": "chu_san", "ma_chu_san": raw_oid}

    # Privileged role (admin) MUST be backed by a valid server-side Admin session
    if admin_session is None:
        raise HTTPException(
            status_code=401,
            detail="Vui lòng đăng nhập bằng tài khoản Admin trước khi sử dụng quyền quản trị.",
        )
    return {
        "role": admin_session["role"],
        "ma_admin": admin_session["ma_admin"],
    }


def _log_chat_metrics(
    user_message: str,
    auth_context: dict[str, Any] | None,
    history_len: int,
    meta: dict[str, Any],
) -> None:
    """Print detailed performance, cache, and tool-call metrics strictly to terminal."""
    raw_hit = str(meta.get("hit_type", "miss")).lower()
    hit_label = _HIT_TYPE_LABELS.get(raw_hit, raw_hit.upper())
    sim = meta.get("similarity")
    sim_str = f"{sim:.4f}" if isinstance(sim, (int, float)) else "n/a"
    latency_ms = float(meta.get("latency_ms", 0.0))
    tools_called = meta.get("tools_called") or []
    cache_written = bool(meta.get("cache_written", False))
    prompt_eval_counts = meta.get("prompt_eval_counts") or []

    log_line = (
        f"[CHAT METRICS] "
        f"auth={_format_auth_label(auth_context)} | "
        f"history_msgs={history_len} | "
        f"cache={hit_label} | "
        f"similarity={sim_str} | "
        f"latency_ms={latency_ms:.2f} | "
        f"tools_called={tools_called} | "
        f"cache_written={cache_written} | "
        f"prompt_eval_counts={prompt_eval_counts} | "
        f"query={_sanitize_log_text(user_message)!r}"
    )
    print(log_line, flush=True)
    logger.info(log_line)


def _warmup_runtime() -> None:
    """Warm up RAG retriever/models and verify Redis hybrid cache safely (sync, runs in worker thread)."""
    try:
        report = sync_knowledge()
        print(f"[WARMUP] Knowledge sync: {report.summary()}", flush=True)
        get_embedder()
        get_reranker()
        get_retriever()
        print("[WARMUP] RAG embedder, reranker & retriever ready.", flush=True)
    except Exception as exc:
        logger.warning("Knowledge warm-up encountered an issue: %s", exc)
        print(f"[WARMUP] Knowledge warm-up warning: {exc}", flush=True)

    try:
        cache = get_hybrid_cache()
        if not cache.enabled:
            print(
                "[WARMUP] Redis Hybrid Cache: DISABLED (CACHE_ENABLED=false).",
                flush=True,
            )
            return
        try:
            cache._client.ping()
            maxmem = os.getenv("REDIS_MAXMEMORY", "256mb").strip() or "256mb"
            policy = os.getenv("REDIS_MAXMEMORY_POLICY", "allkeys-lru").strip() or "allkeys-lru"
            try:
                cache._client.config_set("maxmemory", maxmem)
                cache._client.config_set("maxmemory-policy", policy)
            except redis.RedisError as cfg_exc:
                logger.debug("Redis CONFIG SET maxmemory skipped: %s", cfg_exc)
            semantic_ok = cache._ensure_semantic_index()
            mode = "L1+L2 Semantic" if semantic_ok else "L1 Exact only"
            print(
                f"[WARMUP] Redis Hybrid Cache: ONLINE ({mode}, maxmemory={maxmem}, policy={policy}).",
                flush=True,
            )
            seed_rep = seed_faq_cache(cache)
            print(
                f"[WARMUP] Curated FAQ Seed: status={seed_rep['status']} "
                f"seeded={seed_rep['seeded']} skipped={seed_rep['skipped']} "
                f"failed={seed_rep['failed']} ttl={seed_rep.get('ttl_seconds', 'n/a')}s.",
                flush=True,
            )
        except (redis.RedisError, OSError) as exc:
            print(
                f"[WARMUP] Redis Hybrid Cache: OFFLINE ({exc}) — circuit breaker active, chatbot vẫn chạy bình thường.",
                flush=True,
            )
    except Exception as exc:
        logger.warning("Cache warm-up warning: %s", exc)
        print(f"[WARMUP] Cache initialization warning: {exc}", flush=True)

    try:
        get_ollama_client().chat(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": "ok"}],
            options={"num_ctx": OLLAMA_NUM_CTX, "num_predict": 1},
            keep_alive=OLLAMA_KEEP_ALIVE,
            think=False,
        )
        print(
            f"[WARMUP] Ollama pre-loaded: {OLLAMA_MODEL} (num_ctx={OLLAMA_NUM_CTX}, keep_alive={OLLAMA_KEEP_ALIVE}).",
            flush=True,
        )
    except Exception as exc:
        logger.warning("Ollama pre-load skipped: %s", exc)
        print(f"[WARMUP] Ollama pre-load skipped: {exc}", flush=True)


def _shutdown_runtime() -> None:
    """Flush buffered telemetry reports and release Redis connection pool cleanly on shutdown."""
    try:
        get_aggregator().flush_reports()
    except Exception:
        pass
    try:
        cache = get_hybrid_cache()
        pool = getattr(cache._client, "connection_pool", None)
        if pool is not None:
            pool.disconnect()
    except Exception:
        pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    skip_warmup = os.getenv("SKIP_WARMUP", "0").strip() == "1"
    if not skip_warmup:
        await asyncio.to_thread(_warmup_runtime)
        for _ in range(3):
            print("\033[92m[FACEIT^] LIVE!\033[0m")
    else:
        print(
            "[DEV] SKIP_WARMUP=1 — Bỏ qua warm-up AI/Redis (chế độ sửa frontend).",
            flush=True,
        )
    try:
        yield
    finally:
        if not skip_warmup:
            await asyncio.to_thread(_shutdown_runtime)


app = FastAPI(title="Chatbot Đặt Sân Thể Thao", lifespan=lifespan)


class _SelectiveGZipMiddleware:
    """Compress JSON/HTML/static payloads (>= 1KB) while keeping SSE streaming unbuffered."""

    def __init__(self, asgi_app: Any, minimum_size: int = 1000) -> None:
        self._app = asgi_app
        self._gzip = GZipMiddleware(asgi_app, minimum_size=minimum_size)

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") == "http" and scope.get("path") == "/api/chat/stream":
            await self._app(scope, receive, send)
            return
        await self._gzip(scope, receive, send)


app.add_middleware(_SelectiveGZipMiddleware, minimum_size=1000)


@app.middleware("http")
async def add_security_headers_and_rate_limit(request: Request, call_next) -> Response:
    if RATE_LIMIT_ENABLED and request.method == "POST":
        path = request.url.path
        if path in _CHAT_RATE_LIMIT_PATHS or path in _AUTH_RATE_LIMIT_PATHS:
            client_host = request.client.host if request.client else "unknown"
            session_tok = (
                request.cookies.get(_USER_SESSION_COOKIE_NAME)
                or request.cookies.get(_SESSION_COOKIE_NAME)
            )
            bucket = "chat" if path in _CHAT_RATE_LIMIT_PATHS else "auth"
            limit = (
                RATE_LIMIT_CHAT_PER_MIN
                if bucket == "chat"
                else RATE_LIMIT_AUTH_PER_MIN
            )
            client_key = f"{bucket}:{session_tok or client_host}"
            if not _RATE_LIMITER.allow(client_key, limit):
                return JSONResponse(
                    status_code=429,
                    content={
                        "detail": "Bạn đang gửi yêu cầu quá nhanh, vui lòng chờ vài giây rồi thử lại."
                    },
                )
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response


app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
app.include_router(logs_router)


class AdminLoginRequest(BaseModel):
    ma_admin: str = Field(..., min_length=1, max_length=64)
    mat_khau: str = Field(..., min_length=1, max_length=128)


class UserLoginRequest(BaseModel):
    identifier: str = Field(..., min_length=1, max_length=120)
    mat_khau: str = Field(..., min_length=1, max_length=128)
    role: Literal["customer", "chu_san", "admin"] = "customer"


class CustomerRegisterRequest(BaseModel):
    fullname: str = Field(
        ...,
        min_length=1,
        max_length=120,
        validation_alias=AliasChoices("fullname", "TenKhach", "ten_khach"),
    )
    phone: str | None = Field(
        default=None,
        max_length=32,
        validation_alias=AliasChoices("phone", "SoDienThoai", "so_dien_thoai"),
    )
    email: str | None = Field(
        default=None,
        max_length=120,
        validation_alias=AliasChoices("email", "Email"),
    )
    mat_khau: str = Field(
        ...,
        min_length=6,
        max_length=128,
        validation_alias=AliasChoices("mat_khau", "MatKhau", "Matkhau"),
    )
    gioi_tinh: str | None = Field(
        default=None,
        max_length=20,
        validation_alias=AliasChoices("gioi_tinh", "GioiTinh"),
    )
    ngay_sinh: str | None = Field(
        default=None,
        max_length=32,
        validation_alias=AliasChoices("ngay_sinh", "NgaySinh"),
    )
    diachi: str | None = Field(
        default=None,
        max_length=255,
        validation_alias=AliasChoices("diachi", "Diachi", "DiaChi"),
    )


class OwnerRegisterRequest(BaseModel):
    ten_chu_san: str = Field(
        ...,
        min_length=1,
        max_length=120,
        validation_alias=AliasChoices("TenChuSan", "ten_chu_san", "fullname"),
    )
    so_dien_thoai: str = Field(
        ...,
        min_length=1,
        max_length=32,
        validation_alias=AliasChoices("SoDienThoai", "so_dien_thoai", "phone"),
    )
    email: str = Field(
        ...,
        min_length=1,
        max_length=120,
        validation_alias=AliasChoices("Email", "email"),
    )
    mst: str = Field(
        ...,
        min_length=1,
        max_length=32,
        validation_alias=AliasChoices("MST", "mst"),
    )
    mat_khau: str = Field(
        ...,
        min_length=6,
        max_length=128,
        validation_alias=AliasChoices("MatKhau", "Matkhau", "mat_khau"),
    )


class UserAuthResponse(BaseModel):
    authenticated: bool
    role: str
    fullname: str
    customer_id: str | None = None
    ma_chu_san: str | None = None
    ma_admin: str | None = None
    quyen: str | None = None


class AuthStatusResponse(BaseModel):
    authenticated: bool
    ma_admin: str | None = None
    quyen: str | None = None
    role: str | None = None


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(..., max_length=60)
    auth_context: dict[str, Any] | None = None


class SqlTable(BaseModel):
    title: str
    columns: list[str]
    rows: list[list[str]]
    markdown: str


class ChatResponse(BaseModel):
    reply: str
    tables: list[SqlTable] = Field(default_factory=list)


@app.get("/")
async def serve_frontend() -> FileResponse:
    return FileResponse(FRONTEND_PATH)


@app.get("/api/health")
async def health() -> dict[str, Any]:
    """Lightweight LAN health check endpoint."""
    cache = get_hybrid_cache()
    return {
        "status": "ok",
        "model": OLLAMA_MODEL,
        "think_mode": OLLAMA_THINK_MODE,
        "num_ctx": OLLAMA_NUM_CTX,
        "cold_llm_max_concurrent": COLD_LLM_MAX_CONCURRENT,
        "redis_enabled": bool(cache is not None and cache.enabled and not cache.circuit_open),
    }


@app.post("/api/auth/login", response_model=AuthStatusResponse)
async def admin_login(
    req: AdminLoginRequest,
    response: Response,
) -> AuthStatusResponse:
    """Xác thực tài khoản quản trị qua bảng Admin trên kết nối DB tách biệt hoàn toàn với AI."""
    try:
        admin_info = await asyncio.to_thread(
            authenticate_admin,
            req.ma_admin.strip(),
            req.mat_khau,
        )
    except Exception:
        logger.exception("Database error during Admin login")
        raise HTTPException(
            status_code=500,
            detail="Không thể xác thực lúc này. Vui lòng thử lại sau.",
        )

    if admin_info is None:
        raise HTTPException(
            status_code=401,
            detail="Sai mã Admin hoặc mật khẩu.",
        )

    token = _create_admin_session(admin_info)
    response.set_cookie(
        key=_SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=_SESSION_TTL_SECONDS,
        path="/",
    )
    print(
        f"[AUTH] Admin login SUCCESS: ma_admin={admin_info['ma_admin']} quyen={admin_info['quyen']} role={admin_info['role']}",
        flush=True,
    )
    return AuthStatusResponse(
        authenticated=True,
        ma_admin=admin_info["ma_admin"],
        quyen=admin_info["quyen"],
        role=admin_info["role"],
    )


@app.get("/api/auth/me", response_model=AuthStatusResponse)
async def admin_me(request: Request) -> AuthStatusResponse:
    session = _get_admin_session(request)
    if session is None:
        return AuthStatusResponse(authenticated=False)
    return AuthStatusResponse(
        authenticated=True,
        ma_admin=session["ma_admin"],
        quyen=session["quyen"],
        role=session["role"],
    )


@app.post("/api/auth/logout", response_model=AuthStatusResponse)
async def admin_logout(request: Request, response: Response) -> AuthStatusResponse:
    _delete_admin_session(request)
    response.delete_cookie(key=_SESSION_COOKIE_NAME, path="/")
    _clear_user_session_and_cache(request, response)
    return AuthStatusResponse(authenticated=False)


@app.get("/api/auth/profile")
async def user_profile(request: Request) -> dict[str, Any]:
    """Trả thông tin cá nhân (không chứa MatKhau/ViDo/KinhDo) từ Redis cache của phiên đăng nhập hiện tại."""
    user_session = _get_user_session(request)
    if user_session is None:
        raise HTTPException(
            status_code=401,
            detail="Vui lòng đăng nhập để xem thông tin cá nhân.",
        )
    role = user_session["role"]
    user_id = user_session["user_id"]
    cached = await asyncio.to_thread(get_user_profile_cache, role, user_id)
    if cached is not None:
        return {"ok": True, "role": role, "profile": cached}
    safe_profile = await asyncio.to_thread(_load_safe_profile_from_db, role, user_id)
    if safe_profile is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ người dùng.")
    await asyncio.to_thread(
        set_user_profile_cache,
        role,
        user_id,
        safe_profile,
        ttl_seconds=_USER_SESSION_TTL_SECONDS,
    )
    return {"ok": True, "role": role, "profile": safe_profile}


@app.post("/api/auth/user-login", response_model=UserAuthResponse)
async def user_login(
    req: UserLoginRequest,
    request: Request,
    response: Response,
) -> UserAuthResponse:
    """Xác thực thống nhất cho Khách hàng (KhachHang), Chủ sân (ChuSan) và Quản trị (Admin)."""
    ident = req.identifier.strip()
    try:
        if req.role == "admin":
            info = await asyncio.to_thread(authenticate_admin, ident, req.mat_khau)
            if info is None:
                raise HTTPException(status_code=401, detail="Sai mã Admin hoặc mật khẩu.")
            _clear_user_session_and_cache(request, response)
            token = _create_admin_session(info)
            response.set_cookie(
                key=_SESSION_COOKIE_NAME,
                value=token,
                httponly=True,
                samesite="lax",
                max_age=_SESSION_TTL_SECONDS,
                path="/",
            )
            return UserAuthResponse(
                authenticated=True,
                role="admin",
                fullname=info["ma_admin"],
                ma_admin=info["ma_admin"],
                quyen=info["quyen"],
            )

        # Đảm bảo xóa session admin cũ nếu chuyển sang vai trò không phải admin
        _delete_admin_session(request)
        response.delete_cookie(key=_SESSION_COOKIE_NAME, path="/")

        if req.role == "chu_san":
            owner = await asyncio.to_thread(authenticate_owner, ident, req.mat_khau)
            if owner is None:
                raise HTTPException(
                    status_code=401,
                    detail="Sai SĐT/Email/Mã chủ sân hoặc mật khẩu (MST/Mã chủ sân).",
                )
            await asyncio.to_thread(
                _establish_user_session_and_cache,
                "chu_san",
                owner["ma_chu_san"],
                request,
                response,
            )
            return UserAuthResponse(
                authenticated=True,
                role="chu_san",
                fullname=owner["fullname"],
                ma_chu_san=owner["ma_chu_san"],
            )

        cust = await asyncio.to_thread(authenticate_customer, ident, req.mat_khau)
        if cust is None:
            raise HTTPException(
                status_code=401,
                detail="Sai số điện thoại/email hoặc mật khẩu.",
            )
        await asyncio.to_thread(
            _establish_user_session_and_cache,
            "customer",
            cust["customer_id"],
            request,
            response,
        )
        return UserAuthResponse(
            authenticated=True,
            role="customer",
            fullname=cust["fullname"],
            customer_id=cust["customer_id"],
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Database error during user login (role=%s)", req.role)
        raise HTTPException(
            status_code=500,
            detail="Không thể xác thực lúc này. Vui lòng thử lại sau.",
        )


@app.post("/api/auth/register", response_model=UserAuthResponse)
async def user_register(
    req: CustomerRegisterRequest,
    request: Request,
    response: Response,
) -> UserAuthResponse:
    """Đăng ký tài khoản khách hàng mới vào bảng KhachHang."""
    _delete_admin_session(request)
    response.delete_cookie(key=_SESSION_COOKIE_NAME, path="/")
    try:
        created = await asyncio.to_thread(
            register_customer,
            req.fullname,
            req.mat_khau,
            so_dien_thoai=req.phone,
            email=req.email,
            gioi_tinh=req.gioi_tinh,
            ngay_sinh=req.ngay_sinh,
            diachi=req.diachi,
        )
    except ValueError as exc:
        msg = str(exc)
        status_code = 409 if "đã được đăng ký" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg)
    except Exception:
        logger.exception("Database error during customer registration")
        raise HTTPException(
            status_code=500,
            detail="Không thể tạo tài khoản lúc này. Vui lòng thử lại sau.",
        )

    await asyncio.to_thread(
        _establish_user_session_and_cache,
        "customer",
        created["customer_id"],
        request,
        response,
    )
    return UserAuthResponse(
        authenticated=True,
        role="customer",
        fullname=created["fullname"],
        customer_id=created["customer_id"],
    )


@app.post("/api/auth/register-owner", response_model=UserAuthResponse)
async def owner_register(
    req: OwnerRegisterRequest,
    request: Request,
    response: Response,
) -> UserAuthResponse:
    """Đăng ký tài khoản chủ sân mới vào bảng ChuSan."""
    _delete_admin_session(request)
    response.delete_cookie(key=_SESSION_COOKIE_NAME, path="/")
    try:
        created = await asyncio.to_thread(
            register_owner,
            req.ten_chu_san,
            req.mat_khau,
            so_dien_thoai=req.so_dien_thoai,
            email=req.email,
            mst=req.mst,
        )
    except ValueError as exc:
        msg = str(exc)
        status_code = 409 if "đã được đăng ký" in msg else 400
        raise HTTPException(status_code=status_code, detail=msg)
    except Exception:
        logger.exception("Database error during owner registration")
        raise HTTPException(
            status_code=500,
            detail="Không thể tạo tài khoản chủ sân lúc này. Vui lòng thử lại sau.",
        )

    await asyncio.to_thread(
        _establish_user_session_and_cache,
        "chu_san",
        created["ma_chu_san"],
        request,
        response,
    )
    return UserAuthResponse(
        authenticated=True,
        role="chu_san",
        fullname=created["fullname"],
        ma_chu_san=created["ma_chu_san"],
    )


@app.get("/api/cache/stats")
async def cache_stats() -> dict[str, Any]:
    return await asyncio.to_thread(get_cache_stats)


@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest, request: Request) -> ChatResponse:
    if not req.messages:
        raise HTTPException(status_code=400, detail="Danh sách tin nhắn trống.")

    last_msg = req.messages[-1]
    user_message = last_msg.content.strip()
    if last_msg.role != "user" or not user_message:
        raise HTTPException(
            status_code=400,
            detail="Tin nhắn cuối cùng phải từ người dùng (role='user') và không được rỗng.",
        )

    admin_session = _get_admin_session(request)
    user_session = _get_user_session(request)
    if user_session is not None:
        # Authenticated HttpOnly cookie ALWAYS overrides client-sent auth_context to prevent spoofing
        effective_auth = (
            {"role": "customer", "customer_id": user_session["user_id"]}
            if user_session["role"] == "customer"
            else {"role": "chu_san", "ma_chu_san": user_session["user_id"]}
        )
        verified_role: str | None = user_session["role"]
        verified_uid: str | None = user_session["user_id"]
    else:
        effective_auth = _resolve_auth_context(req.auth_context, admin_session)
        verified_role = None
        verified_uid = None
    # Only pass standard RBAC fields to AI layer (never leak session internals)
    tool_auth: dict[str, Any] | None = None
    if effective_auth is not None:
        tool_auth = {"role": effective_auth["role"]}
        if "customer_id" in effective_auth:
            tool_auth["customer_id"] = effective_auth["customer_id"]
        if "ma_chu_san" in effective_auth:
            tool_auth["ma_chu_san"] = effective_auth["ma_chu_san"]

    max_history_messages = MAX_HISTORY_TURNS * 2
    prior_messages = [
        {"role": m.role, "content": m.content}
        for m in req.messages[:-1]
        if m.content.strip()
    ]
    overflow_history = (
        prior_messages[:-max_history_messages]
        if len(prior_messages) > max_history_messages
        else []
    )
    history = (
        prior_messages[-max_history_messages:]
        if len(prior_messages) > max_history_messages
        else prior_messages
    )
    incoming_history_len = len(history)
    tracer = RequestTracer(auth_context=effective_auth, user_query=user_message)

    # Fast-path Warm Cache check (bypasses Cold LLM Semaphore(4) for high RPS)
    prechecked_miss: Any = None
    if chatbot_with_meta is _REAL_CHATBOT_WITH_META and _is_cache_eligible_query(
        user_message, history
    ):
        active_cache = get_hybrid_cache()
        if active_cache is not None and active_cache.enabled:
            cache_scope = _get_cache_scope(tool_auth)
            with bind_tracer(tracer):
                lookup = await asyncio.to_thread(
                    active_cache.get,
                    user_message,
                    scope=cache_scope,
                )
            if lookup.hit and lookup.answer:
                cache_route = "cache_l1" if lookup.hit_type == "exact" else "cache_l2"
                tracer.set_outcome(route=cache_route, status="ok")
                reply = _append_sources(lookup.answer, lookup.sources)
                meta = {
                    "hit_type": lookup.hit_type,
                    "latency_ms": round(lookup.latency_ms, 2),
                    "similarity": lookup.similarity,
                    "tools_called": [],
                    "cache_written": False,
                    "prompt_eval_counts": [],
                    "sql_tables": [],
                }
                _log_chat_metrics(
                    user_message=user_message,
                    auth_context=effective_auth,
                    history_len=incoming_history_len,
                    meta=meta,
                )
                tracer.flush()
                return ChatResponse(reply=reply, tables=[])
            prechecked_miss = lookup

    # Cold LLM Path: enforce asyncio.Semaphore(4) to prevent >40s queue pile-ups
    cold_sem = _get_cold_llm_semaphore()
    try:
        await asyncio.wait_for(cold_sem.acquire(), timeout=COLD_LLM_QUEUE_TIMEOUT_S)
    except TimeoutError:
        tracer.set_outcome(route="direct", status="error")
        tracer.flush()
        raise HTTPException(
            status_code=429,
            detail="Hệ thống AI đang có nhiều yêu cầu xử lý cùng lúc, vui lòng thử lại sau vài giây.",
        )

    try:
        with (
            bind_tracer(tracer),
            bind_overflow_history(overflow_history),
            bind_prechecked_cache_miss(prechecked_miss),
            bind_verified_user_session(verified_role, verified_uid),
            bind_web_table_mode(True),
        ):
            reply, meta = await asyncio.to_thread(
                chatbot_with_meta,
                user_message,
                history=history,
                auth_context=tool_auth,
            )
    except ollama.ResponseError as exc:
        tracer.set_outcome(status="error")
        tracer.flush()
        logger.error("Ollama ResponseError: %s", exc.error)
        raise HTTPException(status_code=502, detail="Lỗi phản hồi từ dịch vụ AI Local.")
    except Exception as exc:
        tracer.set_outcome(status="error")
        tracer.flush()
        err_msg = str(exc)
        logger.exception("Unhandled error in /api/chat")
        if "Connection" in err_msg or "connect" in err_msg.lower():
            raise HTTPException(
                status_code=503,
                detail="Không kết nối được AI Local. Hãy kiểm tra Ollama đã chạy chưa.",
            )
        raise HTTPException(
            status_code=500,
            detail="Đã xảy ra lỗi nội bộ khi xử lý yêu cầu. Vui lòng thử lại sau.",
        )
    finally:
        cold_sem.release()

    _log_chat_metrics(
        user_message=user_message,
        auth_context=effective_auth,
        history_len=incoming_history_len,
        meta=meta,
    )
    tracer.flush()

    raw_tables = meta.get("sql_tables") or []
    tables = [SqlTable(**tbl) for tbl in raw_tables if isinstance(tbl, dict)]
    return ChatResponse(reply=reply, tables=tables)


@app.post("/api/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    """SSE streaming chat endpoint: emits ``token`` deltas as Ollama generates, then ``done``."""
    if not req.messages:
        raise HTTPException(status_code=400, detail="Danh sách tin nhắn trống.")

    last_msg = req.messages[-1]
    user_message = last_msg.content.strip()
    if last_msg.role != "user" or not user_message:
        raise HTTPException(
            status_code=400,
            detail="Tin nhắn cuối cùng phải từ người dùng (role='user') và không được rỗng.",
        )

    admin_session = _get_admin_session(request)
    user_session = _get_user_session(request)
    if user_session is not None:
        effective_auth = (
            {"role": "customer", "customer_id": user_session["user_id"]}
            if user_session["role"] == "customer"
            else {"role": "chu_san", "ma_chu_san": user_session["user_id"]}
        )
        verified_role: str | None = user_session["role"]
        verified_uid: str | None = user_session["user_id"]
    else:
        effective_auth = _resolve_auth_context(req.auth_context, admin_session)
        verified_role = None
        verified_uid = None
    tool_auth: dict[str, Any] | None = None
    if effective_auth is not None:
        tool_auth = {"role": effective_auth["role"]}
        if "customer_id" in effective_auth:
            tool_auth["customer_id"] = effective_auth["customer_id"]
        if "ma_chu_san" in effective_auth:
            tool_auth["ma_chu_san"] = effective_auth["ma_chu_san"]

    max_history_messages = MAX_HISTORY_TURNS * 2
    prior_messages = [
        {"role": m.role, "content": m.content}
        for m in req.messages[:-1]
        if m.content.strip()
    ]
    overflow_history = (
        prior_messages[:-max_history_messages]
        if len(prior_messages) > max_history_messages
        else []
    )
    history = (
        prior_messages[-max_history_messages:]
        if len(prior_messages) > max_history_messages
        else prior_messages
    )
    incoming_history_len = len(history)
    tracer = RequestTracer(auth_context=effective_auth, user_query=user_message)

    def _sse(payload: dict[str, Any]) -> str:
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

    async def event_gen():
        # Warm Cache Fast-Path
        prechecked_miss: Any = None
        if chatbot_with_meta is _REAL_CHATBOT_WITH_META and _is_cache_eligible_query(
            user_message, history
        ):
            active_cache = get_hybrid_cache()
            if active_cache is not None and active_cache.enabled:
                cache_scope = _get_cache_scope(tool_auth)
                with bind_tracer(tracer):
                    lookup = await asyncio.to_thread(
                        active_cache.get,
                        user_message,
                        scope=cache_scope,
                    )
                if lookup.hit and lookup.answer:
                    cache_route = "cache_l1" if lookup.hit_type == "exact" else "cache_l2"
                    tracer.set_outcome(route=cache_route, status="ok")
                    reply = _append_sources(lookup.answer, lookup.sources)
                    meta = {
                        "hit_type": lookup.hit_type,
                        "latency_ms": round(lookup.latency_ms, 2),
                        "similarity": lookup.similarity,
                        "tools_called": [],
                        "cache_written": False,
                        "prompt_eval_counts": [],
                        "sql_tables": [],
                    }
                    _log_chat_metrics(
                        user_message=user_message,
                        auth_context=effective_auth,
                        history_len=incoming_history_len,
                        meta=meta,
                    )
                    tracer.flush()
                    yield _sse({"type": "done", "reply": reply, "tables": []})
                    return
                prechecked_miss = lookup

        cold_sem = _get_cold_llm_semaphore()
        try:
            await asyncio.wait_for(cold_sem.acquire(), timeout=COLD_LLM_QUEUE_TIMEOUT_S)
        except TimeoutError:
            tracer.set_outcome(route="direct", status="error")
            tracer.flush()
            yield _sse({
                "type": "error",
                "status": 429,
                "detail": "Hệ thống AI đang có nhiều yêu cầu xử lý cùng lúc, vui lòng thử lại sau vài giây.",
            })
            return

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def _on_token(delta: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {"type": "token", "content": delta})

        def _worker() -> None:
            try:
                with (
                    bind_tracer(tracer),
                    bind_overflow_history(overflow_history),
                    bind_prechecked_cache_miss(prechecked_miss),
                    bind_verified_user_session(verified_role, verified_uid),
                    bind_web_table_mode(True),
                    bind_stream_callback(_on_token),
                ):
                    reply, meta = chatbot_with_meta(
                        user_message,
                        history=history,
                        auth_context=tool_auth,
                    )
                _log_chat_metrics(
                    user_message=user_message,
                    auth_context=effective_auth,
                    history_len=incoming_history_len,
                    meta=meta,
                )
                tracer.flush()
                raw_tables = meta.get("sql_tables") or []
                tables = [tbl for tbl in raw_tables if isinstance(tbl, dict)]
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    {"type": "done", "reply": reply, "tables": tables},
                )
            except Exception as exc:
                tracer.set_outcome(status="error")
                tracer.flush()
                logger.exception("Unhandled error in /api/chat/stream")
                detail = (
                    "Không kết nối được AI Local. Hãy kiểm tra Ollama đã chạy chưa."
                    if "connect" in str(exc).lower()
                    else "Đã xảy ra lỗi nội bộ khi xử lý yêu cầu. Vui lòng thử lại sau."
                )
                loop.call_soon_threadsafe(
                    queue.put_nowait, {"type": "error", "status": 500, "detail": detail}
                )
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(_worker))
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                yield _sse(item)
            await task
        finally:
            cold_sem.release()

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
