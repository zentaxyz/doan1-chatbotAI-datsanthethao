"""Curated Golden FAQ Cache Pre-warming (L1 Exact + L2 Semantic) for SportAI."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import redis

from .hybrid_cache import HybridResponseCache, normalize_query

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FAQ_SEED_PATH = PROJECT_ROOT / "knowledge" / "faq_seed.json"
DEFAULT_FAQ_TTL_SECONDS = 7 * 24 * 3600  # 7 days


def _seed_hash_key(cache: HybridResponseCache) -> str:
    return f"{cache.config.exact_prefix}__faq_seed_hash__"


def _compute_seed_fingerprint(raw_bytes: bytes, version_tag: str) -> str:
    h = hashlib.sha256()
    h.update(raw_bytes)
    h.update(b"|")
    h.update(version_tag.encode("utf-8"))
    return h.hexdigest()[:24]


def seed_faq_cache(
    cache: HybridResponseCache | None = None,
    *,
    seed_path: str | Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Pre-warm Redis L1 + L2 cache with curated static FAQs from ``knowledge/faq_seed.json``.

    Idempotent: skips re-embedding when the seed file fingerprint + cache version tag
    are already present in Redis (unless ``force=True``). Never raises on Redis/IO failure.
    """
    from . import get_hybrid_cache

    active_cache = cache if cache is not None else get_hybrid_cache()
    if active_cache is None or not active_cache.enabled or active_cache.circuit_open:
        return {"seeded": 0, "skipped": 0, "failed": 0, "status": "cache_unavailable"}

    path = Path(seed_path) if seed_path is not None else DEFAULT_FAQ_SEED_PATH
    if not path.is_file():
        logger.debug("FAQ seed file not found at %s; skipping pre-warm.", path)
        return {"seeded": 0, "skipped": 0, "failed": 0, "status": "file_not_found"}

    try:
        raw_bytes = path.read_bytes()
        payload = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        logger.warning("Could not parse FAQ seed file %s: %s", path, exc)
        return {"seeded": 0, "skipped": 0, "failed": 1, "status": "parse_error"}

    faqs = payload.get("faqs") if isinstance(payload, dict) else None
    if not isinstance(faqs, list) or not faqs:
        return {"seeded": 0, "skipped": 0, "failed": 0, "status": "empty"}

    ttl_seconds = max(
        60,
        int(payload.get("default_ttl_seconds") or DEFAULT_FAQ_TTL_SECONDS),
    )
    fingerprint = _compute_seed_fingerprint(raw_bytes, active_cache.config.version_tag)

    # Fast idempotency check: skip re-embedding when Redis already has this exact seed version
    hash_key = _seed_hash_key(active_cache)
    if not force:
        try:
            existing_fp = active_cache._client.get(hash_key)
            if isinstance(existing_fp, bytes):
                existing_fp = existing_fp.decode("utf-8", errors="replace")
            if existing_fp == fingerprint:
                first_q = normalize_query(str(faqs[0].get("query") or ""))
                first_key = active_cache._exact_key(first_q, scope=None)
                if first_q and active_cache._client.exists(first_key):
                    return {
                        "seeded": 0,
                        "skipped": len(faqs),
                        "failed": 0,
                        "ttl_seconds": ttl_seconds,
                        "status": "already_warm",
                    }
        except (redis.RedisError, OSError) as exc:
            logger.debug("FAQ seed fingerprint check skipped: %s", exc)

    seeded = 0
    failed = 0
    for item in faqs:
        if not isinstance(item, dict):
            failed += 1
            continue
        query = str(item.get("query") or "").strip()
        answer = str(item.get("answer") or "").strip()
        sources = item.get("sources") or []
        audience = item.get("audience")
        item_ttl = int(item.get("ttl_seconds") or ttl_seconds)
        if not query or not answer:
            failed += 1
            continue
        try:
            ok = active_cache.set(
                query,
                answer,
                sources,
                scope=None,
                ttl_seconds=item_ttl,
                audience=str(audience) if audience else None,
            )
            if ok:
                seeded += 1
            else:
                failed += 1
        except Exception as exc:
            logger.warning("Failed to seed FAQ %r: %s", item.get("id"), exc)
            failed += 1

    if seeded > 0 and failed == 0:
        try:
            active_cache._client.set(hash_key, fingerprint.encode("utf-8"), ex=ttl_seconds)
        except (redis.RedisError, OSError) as exc:
            logger.debug("Could not persist FAQ seed fingerprint: %s", exc)

    return {
        "seeded": seeded,
        "skipped": 0,
        "failed": failed,
        "ttl_seconds": ttl_seconds,
        "status": "seeded" if seeded > 0 else "failed",
    }
