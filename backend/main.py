from __future__ import annotations

import asyncio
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
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import AliasChoices, BaseModel, Field

from ai_model import (
    MAX_HISTORY_TURNS,
    MODEL as OLLAMA_MODEL,
    OLLAMA_KEEP_ALIVE,
    OLLAMA_NUM_CTX,
    _append_sources,
    _get_cache_scope,
    _is_cache_eligible_query,
    bind_overflow_history,
    bind_prechecked_cache_miss,
    chatbot_with_meta,
)
from backend.logs_dashboard import router as logs_router
from cache import get_cache_stats, get_hybrid_cache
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
_SESSIONS_LOCK = threading.Lock()
_AUTH_SESSIONS: dict[str, dict[str, Any]] = {}


def _create_admin_session(admin_info: dict[str, str]) -> str:
    token = secrets.token_urlsafe(32)
    now = time.time()
    with _SESSIONS_LOCK:
        # Opportunistic cleanup of expired sessions
        expired = [k for k, v in _AUTH_SESSIONS.items() if v["expires_at"] <= now]
        for k in expired:
            _AUTH_SESSIONS.pop(k, None)
        _AUTH_SESSIONS[token] = {
            "ma_admin": admin_info["ma_admin"],
            "quyen": admin_info["quyen"],
            "role": admin_info["role"],
            "expires_at": now + _SESSION_TTL_SECONDS,
        }
    return token


def _get_admin_session(request: Request) -> dict[str, Any] | None:
    token = request.cookies.get(_SESSION_COOKIE_NAME)
    if not token:
        return None
    now = time.time()
    with _SESSIONS_LOCK:
        session = _AUTH_SESSIONS.get(token)
        if session is None:
            return None
        if session["expires_at"] <= now:
            _AUTH_SESSIONS.pop(token, None)
            return None
        return dict(session)


def _delete_admin_session(request: Request) -> None:
    token = request.cookies.get(_SESSION_COOKIE_NAME)
    if not token:
        return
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
        except (redis.RedisError, OSError) as exc:
            print(
                f"[WARMUP] Redis Hybrid Cache: OFFLINE ({exc}) — circuit breaker active, chatbot vẫn chạy bình thường.",
                flush=True,
            )
    except Exception as exc:
        logger.warning("Cache warm-up warning: %s", exc)
        print(f"[WARMUP] Cache initialization warning: {exc}", flush=True)

    try:
        ollama.chat(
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


@app.middleware("http")
async def add_security_headers(request: Request, call_next) -> Response:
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
    return AuthStatusResponse(authenticated=False)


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
    effective_auth = _resolve_auth_context(req.auth_context, admin_session)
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
