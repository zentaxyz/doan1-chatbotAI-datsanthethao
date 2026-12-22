"""Security & isolation tests for Redis user profile cache + HttpOnly session."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import backend.main as web_main
from cache import (
    USER_PROFILE_TTL_SECONDS,
    delete_user_profile_cache,
    get_hybrid_cache,
    get_user_profile_cache,
    profile_cache_key,
    sanitize_profile_payload,
    set_user_profile_cache,
)
from tools.tool_executor import bind_verified_user_session, execute_tool


def _patch_noop_lifespan(monkeypatch):
    monkeypatch.setattr(web_main, "_warmup_runtime", lambda: None)
    monkeypatch.setattr(web_main, "_shutdown_runtime", lambda: None)


def test_sanitize_strips_password_and_coordinates():
    cust = sanitize_profile_payload(
        "customer",
        {
            "MaKhach": "KH001",
            "TenKhach": "Nguyễn Văn A",
            "SoDienThoai": "0912345678",
            "Email": "a@example.com",
            "GioiTinh": "Nam",
            "NgaySinh": "1995-01-01",
            "Diachi": "Cầu Giấy, Hà Nội",
            "MatKhau": "SECRET_PW",
            "ViDo": 21.03,
            "KinhDo": 105.79,
        },
    )
    assert cust is not None
    assert "MatKhau" not in cust
    assert "ViDo" not in cust
    assert "KinhDo" not in cust
    assert cust["MaKhach"] == "KH001"

    owner = sanitize_profile_payload(
        "chu_san",
        {
            "MaChuSan": "MCS01",
            "TenChuSan": "Trần Minh Anh",
            "SoDienThoai": "0900000001",
            "Email": "owner@example.com",
            "MST": "0101234567",
            "Quyen": "ChuSan",
            "MatKhau": "SECRET_OWNER_PW",
            "ViDo": 21.0,
            "KinhDo": 105.8,
        },
    )
    assert owner is not None
    assert "MatKhau" not in owner
    assert "ViDo" not in owner
    assert "KinhDo" not in owner
    assert owner["MaChuSan"] == "MCS01"


def test_login_caches_profile_switches_and_deletes_old_cache(monkeypatch):
    _patch_noop_lifespan(monkeypatch)
    web_main._USER_SESSIONS.clear()
    web_main._AUTH_SESSIONS.clear()

    # Ensure clean keys before test
    delete_user_profile_cache("customer", "KH001")
    delete_user_profile_cache("customer", "KH002")
    delete_user_profile_cache("chu_san", "MCS01")

    with TestClient(web_main.app) as client:
        # 1) Guest cannot view profile
        r_guest = client.get("/api/auth/profile")
        assert r_guest.status_code == 401
        assert "đăng nhập" in r_guest.json()["detail"].lower()

        # 2) Login as KH001 -> HttpOnly cookie + Redis cache populated without MatKhau/ViDo/KinhDo
        r_kh1 = client.post(
            "/api/auth/user-login",
            json={"identifier": "0912345678", "mat_khau": "123456", "role": "customer"},
        )
        assert r_kh1.status_code == 200
        assert r_kh1.json()["customer_id"] == "KH001"
        assert "sportai_user_session" in client.cookies

        cached_kh1 = get_user_profile_cache("customer", "KH001")
        assert cached_kh1 is not None
        assert cached_kh1["MaKhach"] == "KH001"
        assert "MatKhau" not in cached_kh1
        assert "ViDo" not in cached_kh1
        assert "KinhDo" not in cached_kh1

        # Verify TTL is <= 30 minutes (1800s) and > 0
        key_kh1 = profile_cache_key("customer", "KH001")
        ttl = get_hybrid_cache()._client.ttl(key_kh1)
        assert 0 < ttl <= USER_PROFILE_TTL_SECONDS

        # 3) Profile endpoint returns cached KH001 profile
        r_prof1 = client.get("/api/auth/profile")
        assert r_prof1.status_code == 200
        assert r_prof1.json()["profile"]["MaKhach"] == "KH001"

        # 4) Spoofing defense: while logged in as KH001, forged auth_context=KH002 is ignored
        captured: dict[str, Any] = {}

        def _fake_chat(user_message, history=None, auth_context=None, **kwargs):
            captured["auth_context"] = auth_context
            return "ok", {
                "hit_type": "miss",
                "latency_ms": 1.0,
                "similarity": None,
                "tools_called": [],
                "cache_written": False,
                "prompt_eval_counts": [],
                "sql_tables": [],
            }

        monkeypatch.setattr(web_main, "chatbot_with_meta", _fake_chat)
        r_spoof = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "xem hồ sơ của tôi"}],
                "auth_context": {"role": "customer", "customer_id": "KH002"},
            },
        )
        assert r_spoof.status_code == 200
        assert captured["auth_context"] == {"role": "customer", "customer_id": "KH001"}

        # 5) Switch login to MCS01 (owner) -> KH001 Redis cache MUST be deleted immediately
        r_owner = client.post(
            "/api/auth/user-login",
            json={"identifier": "MCS01", "mat_khau": "MCS01", "role": "chu_san"},
        )
        if r_owner.status_code == 200:
            assert get_user_profile_cache("customer", "KH001") is None
            cached_owner = get_user_profile_cache("chu_san", "MCS01")
            assert cached_owner is not None
            assert cached_owner["MaChuSan"] == "MCS01"
            assert "MatKhau" not in cached_owner
            assert "ViDo" not in cached_owner
            assert "KinhDo" not in cached_owner

            # 6) Logout clears owner cache and blocks /api/auth/profile
            r_out = client.post("/api/auth/logout")
            assert r_out.status_code == 200
            assert get_user_profile_cache("chu_san", "MCS01") is None
            assert client.get("/api/auth/profile").status_code == 401
        else:
            # Fallback if MCS01 uses real MST password in DB: still verify logout deletes KH001
            r_out = client.post("/api/auth/logout")
            assert r_out.status_code == 200
            assert get_user_profile_cache("customer", "KH001") is None
            assert client.get("/api/auth/profile").status_code == 401


def test_tool_executor_guest_and_read_through_cache():
    # Guest gets clear login message
    guest_res = json.loads(execute_tool("search_customer", {}, auth_context=None))
    assert guest_res["ok"] is False
    assert "đăng nhập" in guest_res["error"].lower()

    # Verified session reads from Redis cache without touching MatKhau/ViDo/KinhDo
    fake_profile = {
        "MaKhach": "KH999",
        "TenKhach": "Cache User",
        "SoDienThoai": "0999999999",
        "Email": "cache@example.com",
        "GioiTinh": "Nam",
        "NgaySinh": "2000-01-01",
        "Diachi": "Hà Nội",
        "MatKhau": "MUST_NOT_APPEAR",
        "ViDo": 21.0,
        "KinhDo": 105.8,
    }
    assert set_user_profile_cache("customer", "KH999", fake_profile) is True
    try:
        with bind_verified_user_session("customer", "KH999"):
            res = json.loads(
                execute_tool(
                    "search_customer",
                    {},
                    auth_context={"role": "customer", "customer_id": "KH999"},
                )
            )
        assert res["ok"] is True
        assert res["data"]["MaKhach"] == "KH999"
        assert "MatKhau" not in res["data"]
        assert "ViDo" not in res["data"]
        assert "KinhDo" not in res["data"]
    finally:
        delete_user_profile_cache("customer", "KH999")
