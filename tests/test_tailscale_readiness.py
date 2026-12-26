"""Unit & concurrency tests for Tailscale multi-device readiness (Part 1 + Part 3)."""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

import ai_model
import backend.main as web_main
import database


def _patch_lifespan_noop(monkeypatch) -> None:
    monkeypatch.setenv("SKIP_WARMUP", "1")


def test_sqlite_wal_mode_and_concurrent_reads(tmp_path) -> None:
    db_copy = tmp_path / "wal_test.db"
    shutil.copy2(database.DB_PATH, db_copy)

    conn = database.connect_sqlite(db_copy)
    try:
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        timeout_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
        assert str(mode).lower() == "wal"
        assert int(timeout_ms) >= 5000
    finally:
        conn.close()

    def _read_worker(idx: int) -> int:
        with database.ai_readonly_connection(db_copy) as ro:
            row = ro.execute("SELECT COUNT(*) FROM v_ai_san").fetchone()
            return int(row[0])

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(_read_worker, range(8)))
    assert len(counts) == 8
    assert all(c > 0 for c in counts)


def test_ollama_client_singleton_and_mock_compatibility(monkeypatch) -> None:
    c1 = ai_model.get_ollama_client()
    c2 = ai_model.get_ollama_client()
    assert c1 is c2

    called: list[dict] = []

    def _fake_chat(**kwargs):
        called.append(kwargs)
        return {"message": {"content": "mocked"}}

    monkeypatch.setattr(ai_model.ollama, "chat", _fake_chat)
    res = ai_model._ollama_chat(model="test-model", messages=[])
    assert res["message"]["content"] == "mocked"
    assert len(called) == 1


def test_redis_backed_sessions_survive_ram_clear(monkeypatch) -> None:
    _patch_lifespan_noop(monkeypatch)
    web_main._AUTH_SESSIONS.clear()
    web_main._USER_SESSIONS.clear()
    web_main._RATE_LIMITER.clear()

    # Fake Redis client with in-memory dict + TTL tracking
    store: dict[str, bytes] = {}
    ttls: dict[str, int] = {}

    class _FakeRedis:
        def set(self, key: str, value: bytes, ex: int | None = None):
            store[key] = value
            if ex is not None:
                ttls[key] = int(ex)
            return True

        def get(self, key: str):
            return store.get(key)

        def expire(self, key: str, ttl: int):
            if key in store:
                ttls[key] = int(ttl)
                return True
            return False

        def delete(self, key: str):
            ttls.pop(key, None)
            return 1 if store.pop(key, None) is not None else 0

    fake_redis = _FakeRedis()
    monkeypatch.setattr(web_main, "_get_session_redis_client", lambda: fake_redis)

    with TestClient(web_main.app) as client:
        login = client.post(
            "/api/auth/login",
            json={"ma_admin": "Admin1", "mat_khau": "55555"},
        )
        assert login.status_code == 200
        assert login.json()["authenticated"] is True
        assert any(k.startswith(web_main._ADMIN_SESSION_REDIS_PREFIX) for k in store)

        # Simulate server restart: wipe in-memory RAM dict
        web_main._AUTH_SESSIONS.clear()

        # Session must still be valid via Redis and refresh Sliding TTL
        me = client.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["authenticated"] is True
        assert me.json()["ma_admin"] == "Admin1"

        # Logout removes key from Redis too
        out = client.post("/api/auth/logout")
        assert out.status_code == 200
        assert not any(k.startswith(web_main._ADMIN_SESSION_REDIS_PREFIX) for k in store)


def test_selective_gzip_and_rate_limiter(monkeypatch) -> None:
    _patch_lifespan_noop(monkeypatch)
    web_main._RATE_LIMITER.clear()

    with TestClient(web_main.app) as client:
        # 1) Static JS (> 1KB) should be gzip-compressed when client accepts gzip
        js = client.get("/static/script.js", headers={"Accept-Encoding": "gzip"})
        assert js.status_code == 200
        assert js.headers.get("content-encoding") == "gzip"

        # 2) Rate limiter enforces limit per bucket without crashing
        monkeypatch.setattr(web_main, "RATE_LIMIT_ENABLED", True)
        monkeypatch.setattr(web_main, "RATE_LIMIT_CHAT_PER_MIN", 2)
        monkeypatch.setattr(
            web_main,
            "chatbot_with_meta",
            lambda msg, history=None, auth_context=None: (
                "ok",
                {"hit_type": "miss", "latency_ms": 1.0, "tools_called": [], "sql_tables": []},
            ),
        )
        payload = {"messages": [{"role": "user", "content": "xin chào"}]}
        r1 = client.post("/api/chat", json=payload)
        r2 = client.post("/api/chat", json=payload)
        r3 = client.post("/api/chat", json=payload)
        assert r1.status_code == 200
        assert r2.status_code == 200
        assert r3.status_code == 429
        assert "quá nhanh" in r3.json()["detail"]
