"""FastAPI TestClient tests for Admin auth, SQLite isolation, and SQL table formatting."""

from __future__ import annotations

import json
import sqlite3
from typing import Any

import pytest
from fastapi.testclient import TestClient

import ai_model
import backend.main as web_main
import database
from functions.table_formatter import format_sql_tool_tables
from tools.tool_definitions import TOOLS


def _patch_lifespan_noop(monkeypatch) -> None:
    monkeypatch.setattr(web_main, "_warmup_runtime", lambda: None)
    monkeypatch.setattr(web_main, "_shutdown_runtime", lambda: None)


def test_serves_frontend_and_security_headers(monkeypatch):
    _patch_lifespan_noop(monkeypatch)
    with TestClient(web_main.app) as client:
        res = client.get("/")
        assert res.status_code == 200
        assert "roleSelect" in res.text
        assert "adminLoginModal" in res.text
        assert "marked.min.js" in res.text
        assert res.headers.get("x-content-type-options") == "nosniff"
        assert res.headers.get("x-frame-options") == "DENY"
        assert res.headers.get("referrer-policy") == "no-referrer"

        js_res = client.get("/static/script.js")
        assert js_res.status_code == 200
        assert "/api/auth/login" in js_res.text
        assert "table-scroll" in js_res.text

        css_res = client.get("/static/style.css")
        assert css_res.status_code == 200
        assert ".sql-table" in css_res.text
        assert "overflow-x: auto" in css_res.text

        stats_res = client.get("/api/cache/stats")
        assert stats_res.status_code == 200
        assert "enabled" in stats_res.json()


def test_admin_login_flow_and_session_enforcement(monkeypatch):
    _patch_lifespan_noop(monkeypatch)
    web_main._AUTH_SESSIONS.clear()

    with TestClient(web_main.app) as client:
        # Initially unauthenticated
        me0 = client.get("/api/auth/me")
        assert me0.status_code == 200
        assert me0.json()["authenticated"] is False

        # Spoofing role=admin without login -> 401
        spoof = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "thống kê toàn hệ thống"}],
                "auth_context": {"role": "admin"},
            },
        )
        assert spoof.status_code == 401

        # Wrong password -> 401
        bad_pw = client.post(
            "/api/auth/login",
            json={"ma_admin": "Admin1", "mat_khau": "sai-mat-khau"},
        )
        assert bad_pw.status_code == 401

        # SQL injection attempt -> 401
        sqli = client.post(
            "/api/auth/login",
            json={"ma_admin": "Admin1' OR '1'='1' --", "mat_khau": "x"},
        )
        assert sqli.status_code == 401

        # Valid Admin table credentials (real quanlydatsan.db)
        ok = client.post(
            "/api/auth/login",
            json={"ma_admin": "Admin1", "mat_khau": "55555"},
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data == {
            "authenticated": True,
            "ma_admin": "Admin1",
            "quyen": "Admin",
            "role": "admin",
        }
        assert "55555" not in ok.text

        # Session persisted via HttpOnly cookie
        me1 = client.get("/api/auth/me")
        assert me1.status_code == 200
        assert me1.json()["authenticated"] is True
        assert me1.json()["ma_admin"] == "Admin1"

        # Logout clears session
        out = client.post("/api/auth/logout")
        assert out.status_code == 200
        assert out.json()["authenticated"] is False
        assert client.get("/api/auth/me").json()["authenticated"] is False


def test_ai_readonly_connection_blocks_real_admin_table():
    with database.ai_readonly_connection() as conn:
        for query in [
            "SELECT * FROM Admin",
            "SELECT MaAdmin, Quyen FROM admin",
            "SELECT COUNT(*) FROM ADMIN",
            "SELECT Matkhau FROM Admin",
            "PRAGMA table_info(Admin)",
            "DELETE FROM Admin",
        ]:
            with pytest.raises(sqlite3.DatabaseError, match=r"prohibited|not authorized"):
                conn.execute(query)

    # Confirm Admin schema is never exposed in SYSTEM_PROMPT or TOOLS
    assert "maadmin" not in ai_model.SYSTEM_PROMPT.lower()
    assert "from admin" not in ai_model.SYSTEM_PROMPT.lower()
    tools_dump = json.dumps(TOOLS, ensure_ascii=False).lower()
    assert "maadmin" not in tools_dump
    assert "matkhau" not in tools_dump


def test_chat_validation_errors(monkeypatch):
    _patch_lifespan_noop(monkeypatch)
    with TestClient(web_main.app) as client:
        assert client.post("/api/chat", json={"messages": []}).status_code == 400

        res_role = client.post(
            "/api/chat",
            json={"messages": [{"role": "assistant", "content": "Xin chào"}]},
        )
        assert res_role.status_code == 400

        res_blank = client.post(
            "/api/chat",
            json={"messages": [{"role": "user", "content": "   "}]},
        )
        assert res_blank.status_code == 400

        res_bad_role = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "xin chào"}],
                "auth_context": {"role": "superroot"},
            },
        )
        assert res_bad_role.status_code == 400

        res_removed_staff = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "xin chào"}],
                "auth_context": {"role": "staff"},
            },
        )
        assert res_removed_staff.status_code == 400

        res_no_cid = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "xin chào"}],
                "auth_context": {"role": "customer"},
            },
        )
        assert res_no_cid.status_code == 400


def test_sql_table_formatter_tabulate_github():
    raw_json = json.dumps(
        {
            "ok": True,
            "count": 2,
            "data": [
                {
                    "MaSan": "SB01",
                    "TenSan": "Sân bóng Triều Khúc",
                    "TenLoaiSan": "Sân bóng đá",
                    "GioBatDau": "06:00",
                    "GioKetThuc": "22:00",
                    "GiaTheoGio": 150000,
                    "Diachi": "Thanh Trì, Hà Nội",
                    "TenTrangThai": "Đang mở",
                },
                {
                    "MaSan": "SB02",
                    "TenSan": "Sân cầu lông Bách Khoa",
                    "TenLoaiSan": "Sân cầu lông",
                    "GioBatDau": "05:30",
                    "GioKetThuc": "22:30",
                    "GiaTheoGio": 90000,
                    "Diachi": "Hai Bà Trưng, Hà Nội",
                    "TenTrangThai": "Đang mở",
                },
            ],
        },
        ensure_ascii=False,
    )
    tables = format_sql_tool_tables("search_fields", {"mode": "fields"}, raw_json)
    assert len(tables) == 1
    tbl = tables[0]
    assert tbl["title"] == "Danh sách sân thể thao"
    assert "Mã sân" in tbl["columns"]
    assert "150.000 đ" in tbl["markdown"]
    assert "|---" in tbl["markdown"] or "|--" in tbl["markdown"]


def test_chat_returns_reply_and_tables_without_debug_meta(monkeypatch, capsys):
    _patch_lifespan_noop(monkeypatch)
    captured: dict[str, Any] = {}

    sample_table = {
        "title": "Danh mục loại sân",
        "columns": ["Mã loại", "Loại sân", "Số lượng sân"],
        "rows": [["1", "Sân bóng đá", "4"]],
        "markdown": "| Mã loại | Loại sân | Số lượng sân |\n|---|---|---|\n| 1 | Sân bóng đá | 4 |",
    }

    def fake_chatbot_with_meta(
        user_message: str,
        history: list[dict[str, Any]] | None = None,
        auth_context: dict[str, Any] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        captured["user_message"] = user_message
        captured["history"] = list(history or [])
        captured["auth_context"] = auth_context
        return (
            "Dưới đây là danh sách các loại sân hiện có:",
            {
                "hit_type": "miss",
                "latency_ms": 42.75,
                "similarity": None,
                "tools_called": ["search_fields"],
                "cache_written": False,
                "prompt_eval_counts": [512, 740],
                "sql_tables": [sample_table],
            },
        )

    monkeypatch.setattr(web_main, "chatbot_with_meta", fake_chatbot_with_meta)

    long_history = []
    for i in range(web_main.MAX_HISTORY_TURNS + 3):
        long_history.append({"role": "user", "content": f"u{i}"})
        long_history.append({"role": "assistant", "content": f"a{i}"})
    long_history.append({"role": "user", "content": "hệ thống có những loại sân nào?"})

    with TestClient(web_main.app) as client:
        res = client.post(
            "/api/chat",
            json={
                "messages": long_history,
                "auth_context": {"role": "customer", "customer_id": "kh001"},
            },
        )

    assert res.status_code == 200
    payload = res.json()
    assert set(payload.keys()) == {"reply", "tables"}
    assert len(payload["tables"]) == 1
    assert payload["tables"][0]["title"] == "Danh mục loại sân"
    for forbidden in ("latency_ms", "hit_type", "similarity", "tools_called", "cache_written", "prompt_eval_counts"):
        assert forbidden not in payload

    assert captured["auth_context"] == {"role": "customer", "customer_id": "KH001"}
    assert len(captured["history"]) == web_main.MAX_HISTORY_TURNS * 2

    out = capsys.readouterr().out
    assert "[CHAT METRICS]" in out
    assert "auth=customer(KH001)" in out
    assert "tools_called=['search_fields']" in out


def test_owner_role_validation_and_cache_scope_isolation(monkeypatch):
    _patch_lifespan_noop(monkeypatch)
    with TestClient(web_main.app) as client:
        # Missing ma_chu_san -> 400
        bad = client.post(
            "/api/chat",
            json={
                "messages": [{"role": "user", "content": "xem hồ sơ chủ sân"}],
                "auth_context": {"role": "chu_san"},
            },
        )
        assert bad.status_code == 400

    # Verify cross-owner prompt denial at router layer
    denial, meta = ai_model.chatbot_with_meta(
        "Doanh thu của chủ sân MCS02 là bao nhiêu?",
        auth_context={"role": "chu_san", "ma_chu_san": "MCS01"},
    )
    assert "MCS01" in denial
    assert meta["tools_called"] == []
    assert meta["cache_written"] is False

    # Verify HybridResponseCache isolates keys by scope (MCS01 vs MCS02 vs customer/guest)
    from cache.config import CacheConfig
    from cache.hybrid_cache import HybridResponseCache

    c = HybridResponseCache(CacheConfig(enabled=False))
    k_mcs01 = c._exact_key("chinh sach doi soat", scope="chu_san:MCS01")
    k_mcs02 = c._exact_key("chinh sach doi soat", scope="chu_san:MCS02")
    k_pub = c._exact_key("chinh sach doi soat", scope=None)
    assert len({k_mcs01, k_mcs02, k_pub}) == 3
    assert c._build_semantic_filter("chu_san", scope="chu_san:MCS01") != c._build_semantic_filter(
        "chu_san", scope="chu_san:MCS02"
    )
    assert c._build_semantic_filter("chu_san", scope="chu_san:MCS01") != c._build_semantic_filter(
        "chu_san", scope=None
    )


def test_unified_auth_register_and_static_bg_login(tmp_path, monkeypatch):
    import shutil

    _patch_lifespan_noop(monkeypatch)
    web_main._AUTH_SESSIONS.clear()

    # Use an isolated copy of quanlydatsan.db so registration test never mutates production DB
    db_copy = tmp_path / "quanlydatsan_test.db"
    shutil.copy2(database.DB_PATH, db_copy)
    monkeypatch.setattr(database, "DB_PATH", db_copy)

    with TestClient(web_main.app) as client:
        # 1) Static background image resolves cleanly at /static/bg-login.png (not 404)
        bg = client.get("/static/bg-login.png")
        assert bg.status_code == 200
        assert len(bg.content) > 1000

        # 2) Unified Admin login sets HttpOnly session cookie
        adm = client.post(
            "/api/auth/user-login",
            json={"identifier": "Admin1", "mat_khau": "55555", "role": "admin"},
        )
        assert adm.status_code == 200
        assert adm.json()["role"] == "admin" and adm.json()["ma_admin"] == "Admin1"
        assert client.get("/api/auth/me").json()["authenticated"] is True

        # 3) Real Customer login (KH001) clears Admin cookie and returns real customer_id
        cust_bad = client.post(
            "/api/auth/user-login",
            json={"identifier": "0912345678", "mat_khau": "wrongpw", "role": "customer"},
        )
        assert cust_bad.status_code == 401

        cust_ok = client.post(
            "/api/auth/user-login",
            json={"identifier": "0912345678", "mat_khau": "123456", "role": "customer"},
        )
        assert cust_ok.status_code == 200
        assert cust_ok.json()["customer_id"] == "KH001"
        assert client.get("/api/auth/me").json()["authenticated"] is False

        # 4) Real Owner (ChuSan) login by phone/code + MST
        owner_ok = client.post(
            "/api/auth/user-login",
            json={"identifier": "MCS14", "mat_khau": "019573826401", "role": "chu_san"},
        )
        assert owner_ok.status_code == 200
        assert owner_ok.json()["ma_chu_san"] == "MCS14"

        # 5) Real Customer Registration writes into KhachHang & supports immediate login
        reg = client.post(
            "/api/auth/register",
            json={
                "fullname": "Trần Kiểm Thử",
                "phone": "0999888777",
                "email": None,
                "mat_khau": "matkhau123",
            },
        )
        assert reg.status_code == 200
        new_cid = reg.json()["customer_id"]
        assert new_cid.startswith("KH")

        # Duplicate phone rejected with 409
        dup = client.post(
            "/api/auth/register",
            json={
                "fullname": "Trùng SĐT",
                "phone": "0999888777",
                "email": None,
                "mat_khau": "matkhau123",
            },
        )
        assert dup.status_code == 409

        # Newly registered customer can log in immediately (including 9-digit +84 phone input)
        login_new = client.post(
            "/api/auth/user-login",
            json={"identifier": "999888777", "mat_khau": "matkhau123", "role": "customer"},
        )
        assert login_new.status_code == 200
        assert login_new.json()["customer_id"] == new_cid

        # 6) Frontend PascalCase payload for Customer Registration (/api/auth/register)
        reg_fe = client.post(
            "/api/auth/register",
            json={
                "TenKhach": "Nguyễn Frontend",
                "SoDienThoai": "0988777666",
                "Email": "frontend.test@example.com",
                "MatKhau": "matkhau456",
                "GioiTinh": "Nam",
                "NgaySinh": "2000-01-15",
                "Diachi": "Cầu Giấy, Hà Nội",
            },
        )
        assert reg_fe.status_code == 200
        fe_cid = reg_fe.json()["customer_id"]
        assert fe_cid.startswith("KH")
        assert reg_fe.json()["fullname"] == "Nguyễn Frontend"

        # 7) Frontend PascalCase payload for Owner Registration (/api/auth/register-owner)
        reg_owner = client.post(
            "/api/auth/register-owner",
            json={
                "TenChuSan": "Lê Chủ Sân Mới",
                "SoDienThoai": "0977666555",
                "Email": "chusan.moi@example.com",
                "MST": "019999888877",
                "MatKhau": "ownerpass123",
            },
        )
        assert reg_owner.status_code == 200
        owner_data = reg_owner.json()
        assert owner_data["role"] == "chu_san"
        assert owner_data["ma_chu_san"].startswith("MCS")
        assert owner_data["fullname"] == "Lê Chủ Sân Mới"

        # Duplicate owner MST/phone rejected with 409
        dup_owner = client.post(
            "/api/auth/register-owner",
            json={
                "TenChuSan": "Trùng Chủ Sân",
                "SoDienThoai": "0977666555",
                "Email": "other@example.com",
                "MST": "019999888899",
                "MatKhau": "ownerpass123",
            },
        )
        assert dup_owner.status_code == 409

        # Newly registered owner can log in immediately with MatKhau
        login_owner = client.post(
            "/api/auth/user-login",
            json={"identifier": "0977666555", "mat_khau": "ownerpass123", "role": "chu_san"},
        )
        assert login_owner.status_code == 200
        assert login_owner.json()["ma_chu_san"] == owner_data["ma_chu_san"]
