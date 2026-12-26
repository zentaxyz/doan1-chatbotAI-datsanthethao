"""Hybrid Response Cache package (L1 Exact + L2 Redis 8 Semantic)."""

from __future__ import annotations

import threading
from typing import Any

from .config import CacheConfig, compute_default_version_tag, load_cache_config
from .faq_seeder import DEFAULT_FAQ_SEED_PATH, DEFAULT_FAQ_TTL_SECONDS, seed_faq_cache
from .hybrid_cache import (
    CacheLookupResult,
    HybridResponseCache,
    detect_query_audience,
    normalize_query,
)
from .user_profile_cache import (
    CUSTOMER_PROFILE_FIELDS,
    OWNER_PROFILE_FIELDS,
    USER_PROFILE_TTL_SECONDS,
    delete_user_profile_cache,
    get_user_profile_cache,
    profile_cache_key,
    sanitize_profile_payload,
    set_user_profile_cache,
)

_cache_instance: HybridResponseCache | None = None
_cache_lock = threading.Lock()


def get_hybrid_cache(*, reload: bool = False) -> HybridResponseCache:
    """Return the process-wide :class:`HybridResponseCache` singleton."""
    global _cache_instance
    if _cache_instance is None or reload:
        with _cache_lock:
            if _cache_instance is None or reload:
                _cache_instance = HybridResponseCache(load_cache_config())
    return _cache_instance


def invalidate_rag_cache() -> int:
    """Invalidate all cached RAG responses (``rag:exact:*`` and ``rag:semantic:*``)."""
    return get_hybrid_cache().invalidate_rag_cache()


def get_cache_stats() -> dict[str, Any]:
    """Return live metrics and health status of the process-wide Hybrid Response Cache."""
    return get_hybrid_cache().get_cache_stats()


__all__ = [
    "CacheConfig",
    "CacheLookupResult",
    "DEFAULT_FAQ_SEED_PATH",
    "DEFAULT_FAQ_TTL_SECONDS",
    "HybridResponseCache",
    "compute_default_version_tag",
    "detect_query_audience",
    "get_cache_stats",
    "get_hybrid_cache",
    "invalidate_rag_cache",
    "load_cache_config",
    "seed_faq_cache",
    "CUSTOMER_PROFILE_FIELDS",
    "OWNER_PROFILE_FIELDS",
    "USER_PROFILE_TTL_SECONDS",
    "delete_user_profile_cache",
    "get_user_profile_cache",
    "profile_cache_key",
    "sanitize_profile_payload",
    "set_user_profile_cache",
    "normalize_query",
]
