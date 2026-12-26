"""Server-side Redis cache for authenticated Customer & Owner personal profiles.

Security invariants:
- Keyed strictly by ``user:profile:{role}:{user_id}`` with sanitized identifiers.
- Strict field allowlists: NEVER caches ``MatKhau`` or coordinates (``ViDo``, ``KinhDo``).
- TTL of 1 hour (3600s, refreshed on active session), plus immediate deletion on logout / account switch.
- Wrapped in ``try/except`` so Redis outages degrade gracefully without crashing login/chat.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .hybrid_cache import HybridResponseCache

logger = logging.getLogger(__name__)

USER_PROFILE_TTL_SECONDS = 3600  # 1 hour
_USER_PROFILE_PREFIX = "user:profile:"
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

CUSTOMER_PROFILE_FIELDS: tuple[str, ...] = (
    "MaKhach",
    "TenKhach",
    "SoDienThoai",
    "Email",
    "GioiTinh",
    "NgaySinh",
    "Diachi",
)

OWNER_PROFILE_FIELDS: tuple[str, ...] = (
    "MaChuSan",
    "TenChuSan",
    "SoDienThoai",
    "Email",
    "MST",
    "Quyen",
)

_ALLOWLIST_BY_ROLE: dict[str, tuple[str, ...]] = {
    "customer": CUSTOMER_PROFILE_FIELDS,
    "chu_san": OWNER_PROFILE_FIELDS,
}


def _normalize_role_and_id(role: str, user_id: str) -> tuple[str, str] | None:
    norm_role = str(role or "").strip().lower()
    if norm_role not in _ALLOWLIST_BY_ROLE:
        return None
    norm_id = str(user_id or "").strip().upper()
    if not norm_id or not _SAFE_ID_RE.match(norm_id):
        return None
    return norm_role, norm_id


def profile_cache_key(role: str, user_id: str) -> str | None:
    pair = _normalize_role_and_id(role, user_id)
    if pair is None:
        return None
    norm_role, norm_id = pair
    return f"{_USER_PROFILE_PREFIX}{norm_role}:{norm_id}"


def sanitize_profile_payload(role: str, data: dict[str, Any] | None) -> dict[str, Any] | None:
    """Keep ONLY allowlisted personal fields (never MatKhau, ViDo, KinhDo, or internal keys)."""
    if not isinstance(data, dict):
        return None
    norm_role = str(role or "").strip().lower()
    allowed = _ALLOWLIST_BY_ROLE.get(norm_role)
    if not allowed:
        return None
    out: dict[str, Any] = {}
    for field in allowed:
        if field in data:
            val = data[field]
            if isinstance(val, str):
                val = val.strip()
            out[field] = val
    return out or None


def _get_redis_client(cache: HybridResponseCache | None = None) -> Any | None:
    if cache is None:
        from . import get_hybrid_cache

        cache = get_hybrid_cache()
    if cache is None or not cache.enabled or cache.circuit_open:
        return None
    return getattr(cache, "_client", None)


def set_user_profile_cache(
    role: str,
    user_id: str,
    profile_data: dict[str, Any],
    *,
    ttl_seconds: int = USER_PROFILE_TTL_SECONDS,
    cache: HybridResponseCache | None = None,
) -> bool:
    """Store a sanitized customer/owner profile in Redis with 30-minute TTL."""
    key = profile_cache_key(role, user_id)
    clean = sanitize_profile_payload(role, profile_data)
    if not key or not clean:
        return False
    client = _get_redis_client(cache)
    if client is None:
        return False
    try:
        payload = json.dumps(clean, ensure_ascii=False).encode("utf-8")
        client.set(key, payload, ex=max(60, int(ttl_seconds)))
        return True
    except Exception as exc:
        logger.warning("User profile cache SET failed (%s): %s", key, exc)
        return False


def get_user_profile_cache(
    role: str,
    user_id: str,
    *,
    cache: HybridResponseCache | None = None,
) -> dict[str, Any] | None:
    """Retrieve a sanitized customer/owner profile from Redis (returns None on miss/error)."""
    key = profile_cache_key(role, user_id)
    if not key:
        return None
    client = _get_redis_client(cache)
    if client is None:
        return None
    try:
        raw = client.get(key)
        if not raw:
            return None
        parsed = json.loads(raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw)
        return sanitize_profile_payload(role, parsed)
    except Exception as exc:
        logger.warning("User profile cache GET failed (%s): %s", key, exc)
        return None


def delete_user_profile_cache(
    role: str,
    user_id: str,
    *,
    cache: HybridResponseCache | None = None,
) -> bool:
    """Immediately delete a customer/owner profile from Redis (on logout / account switch)."""
    key = profile_cache_key(role, user_id)
    if not key:
        return False
    client = _get_redis_client(cache)
    if client is None:
        return False
    try:
        client.delete(key)
        return True
    except Exception as exc:
        logger.warning("User profile cache DEL failed (%s): %s", key, exc)
        return False
