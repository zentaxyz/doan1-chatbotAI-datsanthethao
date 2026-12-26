"""Unit tests for Curated Golden FAQ Cache Pre-warming (cache/faq_seeder.py)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from cache.config import CacheConfig
from cache.faq_seeder import DEFAULT_FAQ_SEED_PATH, seed_faq_cache
from cache.hybrid_cache import HybridResponseCache


class _FakeRedis:
    def __init__(self) -> None:
        self.kv: dict[str, bytes] = {}
        self.ttls: dict[str, int] = {}

    def get(self, key: str) -> bytes | None:
        return self.kv.get(key)

    def set(self, key: str, value: bytes, ex: int | None = None) -> bool:
        self.kv[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def exists(self, key: str) -> int:
        return 1 if key in self.kv else 0

    def expire(self, key: str, ttl: int) -> bool:
        if key in self.kv:
            self.ttls[key] = ttl
            return True
        return False

    def scan_iter(self, match: str = "*", count: int = 200):
        prefix = match.rstrip("*")
        return [k for k in list(self.kv.keys()) if k.startswith(prefix)]

    def unlink(self, *keys: str) -> int:
        removed = 0
        for k in keys:
            if k in self.kv:
                del self.kv[k]
                self.ttls.pop(k, None)
                removed += 1
        return removed

    delete = unlink


def _make_fake_cache() -> tuple[HybridResponseCache, _FakeRedis]:
    fake = _FakeRedis()
    cfg = CacheConfig(
        enabled=True,
        semantic_enabled=False,
        ttl_seconds=3600,
        version_tag="test_v1",
    )
    cache = HybridResponseCache(cfg, redis_client=fake)
    return cache, fake


def test_seed_faq_cache_idempotent_and_7day_ttl(tmp_path: Path) -> None:
    cache, fake = _make_fake_cache()
    seed_file = tmp_path / "faq_seed.json"
    seed_file.write_text(
        json.dumps(
            {
                "default_ttl_seconds": 604800,
                "faqs": [
                    {
                        "id": "FAQ01",
                        "audience": "chung",
                        "query": "Hotline ALObooking là gì?",
                        "answer": "Hotline: 0356014638.",
                        "sources": ["- ĐIỀU KHOẢN.pdf (trang 1)"],
                    },
                    {
                        "id": "FAQ02",
                        "audience": "khach_hang",
                        "query": "Hoàn tiền mất bao lâu?",
                        "answer": "3 đến 7 ngày làm việc.",
                        "sources": ["- ĐIỀU KHOẢN.pdf (trang 11)"],
                    },
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 1st call seeds both FAQs with 7-day TTL (604800s) instead of default 3600s
    rep1 = seed_faq_cache(cache, seed_path=seed_file)
    assert rep1["status"] == "seeded"
    assert rep1["seeded"] == 2
    assert rep1["failed"] == 0
    assert any(ttl == 604800 for ttl in fake.ttls.values())

    # L1 exact hit returns curated answer immediately
    hit = cache.get("HOTLINE ALOBOOKING LÀ GÌ???")
    assert hit.hit is True
    assert hit.hit_type == "exact"
    assert "0356014638" in (hit.answer or "")

    # 2nd call is idempotent (skips re-seeding)
    rep2 = seed_faq_cache(cache, seed_path=seed_file)
    assert rep2["status"] == "already_warm"
    assert rep2["seeded"] == 0
    assert rep2["skipped"] == 2

    # After invalidate_rag_cache(), fingerprint is cleared so next call re-seeds cleanly
    cache.invalidate_rag_cache()
    rep3 = seed_faq_cache(cache, seed_path=seed_file)
    assert rep3["status"] == "seeded"
    assert rep3["seeded"] == 2


def test_production_faq_seed_file_valid_30_items() -> None:
    data: dict[str, Any] = json.loads(DEFAULT_FAQ_SEED_PATH.read_text(encoding="utf-8"))
    assert len(data["faqs"]) == 30
    assert data["default_ttl_seconds"] == 604800
    cache, _ = _make_fake_cache()
    rep = seed_faq_cache(cache)
    assert rep["status"] == "seeded"
    assert rep["seeded"] == 30
    assert rep["failed"] == 0
