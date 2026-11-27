"""
tests/test_auth_rbac.py
Phase 9 — Enterprise Authentication, RBAC & Cryptographic Audit Log Test Suite
"""
from __future__ import annotations

import datetime
import pytest
import tempfile
import os

from fastapi.testclient import TestClient


# ---------------------------------------------------------------------------
# Unit tests: JWT (zero external deps)
# ---------------------------------------------------------------------------

def test_jwt_encode_decode_roundtrip():
    from app.auth.jwt import encode_jwt, decode_jwt
    payload = {"sub": "user-123", "username": "alice", "role": "admin"}
    token = encode_jwt(payload, expires_in_seconds=3600)
    claims = decode_jwt(token)
    assert claims["sub"] == "user-123"
    assert claims["username"] == "alice"
    assert claims["role"] == "admin"
    assert claims["iss"] == "modelautopsy-ai"
    assert "exp" in claims
    assert "iat" in claims


def test_jwt_expired_raises_401():
    from fastapi import HTTPException
    from app.auth.jwt import encode_jwt, decode_jwt
    payload = {"sub": "user-456", "exp": 1}  # Unix epoch far in the past
    token = encode_jwt(payload, expires_in_seconds=1)
    # Manually craft an expired token
    import time
    expired_payload = {"sub": "user-456", "exp": int(time.time()) - 10}
    expired_token = encode_jwt(expired_payload)
    with pytest.raises(HTTPException) as exc_info:
        decode_jwt(expired_token)
    assert exc_info.value.status_code == 401


def test_jwt_invalid_signature_raises_401():
    from fastapi import HTTPException
    from app.auth.jwt import encode_jwt, decode_jwt
    token = encode_jwt({"sub": "user-789"})
    tampered = token[:-5] + "XXXXX"
    with pytest.raises(HTTPException) as exc_info:
        decode_jwt(tampered)
    assert exc_info.value.status_code == 401


def test_password_hash_and_verify():
    from app.auth.jwt import hash_password, verify_password
    pwd = "SuperSecurePassword@2026!"
    hashed = hash_password(pwd)
    assert "$" in hashed
    assert verify_password(pwd, hashed) is True
    assert verify_password("WrongPassword", hashed) is False


def test_create_token_pair_structure():
    from app.auth.jwt import create_token_pair
    pair = create_token_pair("usr-001", "alice", "admin")
    assert "access_token" in pair
    assert "refresh_token" in pair
    assert pair["token_type"] == "bearer"
    assert pair["expires_in"] == 3600
    assert pair["role"] == "admin"
    assert pair["username"] == "alice"


# ---------------------------------------------------------------------------
# Unit tests: Store (isolated SQLite)
# ---------------------------------------------------------------------------

@pytest.fixture
def tmp_db(tmp_path):
    db_path = str(tmp_path / "test_auth.db")
    from app.auth.store import initialize_auth_db
    initialize_auth_db(db_path=db_path)
    return db_path


def test_seed_default_users(tmp_db):
    from app.auth.store import list_users
    users = list_users(db_path=tmp_db)
    usernames = {u.username for u in users}
    assert "admin" in usernames
    assert "mlops_engineer" in usernames
    assert "llm_evaluator" in usernames
    assert "viewer" in usernames


def test_get_user_by_username_valid(tmp_db):
    from app.auth.store import get_user_by_username
    result = get_user_by_username("admin", db_path=tmp_db)
    assert result is not None
    user, pw_hash = result
    assert user.username == "admin"
    assert user.role.value == "admin"
    assert "$" in pw_hash


def test_create_and_retrieve_user(tmp_db):
    from app.auth.store import create_user, get_user_by_username
    from app.auth.models import UserRole
    user = create_user(
        username="new_mlops",
        email="new@test.com",
        password="NewPassword123!",
        role=UserRole.MLOPS_ENGINEER,
        full_name="New MLOps",
        db_path=tmp_db,
    )
    assert user.user_id.startswith("usr-")
    assert user.role == UserRole.MLOPS_ENGINEER
    result = get_user_by_username("new_mlops", db_path=tmp_db)
    assert result is not None


def test_duplicate_username_raises(tmp_db):
    from app.auth.store import create_user
    from app.auth.models import UserRole
    import sqlite3
    with pytest.raises(Exception):  # IntegrityError from unique constraint
        create_user("admin", "dup@test.com", "Pass123!", UserRole.VIEWER, db_path=tmp_db)


def test_api_key_create_and_verify(tmp_db):
    from app.auth.store import create_api_key, verify_api_key
    from app.auth.models import UserRole
    full_key, key_id = create_api_key(
        name="ci-pipeline-key",
        role=UserRole.MLOPS_ENGINEER,
        expires_in_days=30,
        db_path=tmp_db,
    )
    assert full_key.startswith("ma_mlo_")
    assert key_id.startswith("key-")
    result = verify_api_key(full_key, db_path=tmp_db)
    assert result is not None
    name, role = result
    assert name == "ci-pipeline-key"
    assert role == UserRole.MLOPS_ENGINEER


def test_api_key_invalid_returns_none(tmp_db):
    from app.auth.store import verify_api_key
    result = verify_api_key("invalid-key-that-does-not-exist", db_path=tmp_db)
    assert result is None


# ---------------------------------------------------------------------------
# Audit Log & Chain Integrity Tests
# ---------------------------------------------------------------------------

def test_audit_entry_creation(tmp_db):
    from app.auth.store import create_audit_entry, query_audit_logs
    entry = create_audit_entry(
        actor="admin",
        role="admin",
        action="auth.login.success",
        target_type="user",
        target_id="usr-001",
        details={"ip": "10.0.0.1"},
        client_ip="10.0.0.1",
        db_path=tmp_db,
    )
    assert entry.log_id.startswith("aud-")
    assert entry.actor == "admin"
    assert entry.action == "auth.login.success"
    assert len(entry.current_hash) == 64  # SHA-256 hex
    assert entry.prev_hash != entry.current_hash

    records, total = query_audit_logs(db_path=tmp_db)
    assert total >= 1


def test_audit_chain_valid_on_fresh_db(tmp_db):
    from app.auth.store import verify_audit_chain, create_audit_entry
    # Seed some entries
    for i in range(5):
        create_audit_entry(
            actor="admin",
            role="admin",
            action=f"test.action.{i}",
            target_type="system",
            target_id=f"sys-{i}",
            db_path=tmp_db,
        )
    result = verify_audit_chain(db_path=tmp_db)
    assert result.is_valid is True
    assert result.total_records == 5
    assert result.tampered_indices == []


def test_audit_chain_detects_tampering(tmp_db):
    import sqlite3
    from app.auth.store import create_audit_entry, verify_audit_chain
    for i in range(3):
        create_audit_entry("admin", "admin", f"act.{i}", "sys", f"sys-{i}", db_path=tmp_db)
    # Directly tamper record 2 in the DB
    conn = sqlite3.connect(tmp_db)
    conn.execute("UPDATE audit_logs SET details_json = '{\"tampered\":true}' WHERE id = 2")
    conn.commit()
    conn.close()
    result = verify_audit_chain(db_path=tmp_db)
    assert result.is_valid is False
    assert len(result.tampered_indices) > 0


def test_audit_filter_by_actor(tmp_db):
    from app.auth.store import create_audit_entry, query_audit_logs
    create_audit_entry("alice", "viewer", "models.read", "model", "m-01", db_path=tmp_db)
    create_audit_entry("bob", "admin", "models.write", "model", "m-02", db_path=tmp_db)
    records, total = query_audit_logs(actor="alice", db_path=tmp_db)
    assert all(r.actor == "alice" for r in records)


# ---------------------------------------------------------------------------
# Integration tests: FastAPI endpoints
# ---------------------------------------------------------------------------

@pytest.fixture
def client():
    from app.main import app
    return TestClient(app)


def test_login_valid_credentials(client):
    res = client.post("/api/v1/auth/login", json={"username": "admin", "password": "AdminPassword123!"})
    assert res.status_code == 200
    data = res.json()
    assert "access_token" in data
    assert data["token_type"] == "bearer"
    assert data["role"] == "admin"


def test_login_invalid_credentials(client):
    res = client.post("/api/v1/auth/login", json={"username": "admin", "password": "WrongPassword!"})
    assert res.status_code == 401


def test_login_nonexistent_user(client):
    res = client.post("/api/v1/auth/login", json={"username": "ghost_user", "password": "anything"})
    assert res.status_code == 401


def test_get_me_requires_auth(client):
    res = client.get("/api/v1/auth/me")
    assert res.status_code == 401


def test_get_me_with_valid_token(client):
    login_res = client.post("/api/v1/auth/login", json={"username": "mlops_engineer", "password": "MLOpsPassword123!"})
    assert login_res.status_code == 200
    token = login_res.json()["access_token"]
    me_res = client.get("/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert me_res.status_code == 200
    assert me_res.json()["username"] == "mlops_engineer"


def test_get_permissions_for_viewer(client):
    login_res = client.post("/api/v1/auth/login", json={"username": "viewer", "password": "ViewerPassword123!"})
    token = login_res.json()["access_token"]
    perms_res = client.get("/api/v1/auth/me/permissions", headers={"Authorization": f"Bearer {token}"})
    assert perms_res.status_code == 200
    data = perms_res.json()
    assert data["role"] == "viewer"
    assert "models:read" in data["permissions"]
    assert "models:write" not in data["permissions"]


def test_list_users_admin_only(client):
    # Viewer cannot list users
    viewer_res = client.post("/api/v1/auth/login", json={"username": "viewer", "password": "ViewerPassword123!"})
    viewer_token = viewer_res.json()["access_token"]
    res = client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {viewer_token}"})
    assert res.status_code == 403

    # Admin can list users
    admin_res = client.post("/api/v1/auth/login", json={"username": "admin", "password": "AdminPassword123!"})
    admin_token = admin_res.json()["access_token"]
    res = client.get("/api/v1/auth/users", headers={"Authorization": f"Bearer {admin_token}"})
    assert res.status_code == 200
    assert isinstance(res.json(), list)


def test_refresh_token_flow(client):
    login_res = client.post("/api/v1/auth/login", json={"username": "llm_evaluator", "password": "EvaluatorPassword123!"})
    refresh_token = login_res.json()["refresh_token"]
    refresh_res = client.post("/api/v1/auth/refresh", json={"refresh_token": refresh_token})
    assert refresh_res.status_code == 200
    assert "access_token" in refresh_res.json()


def test_issue_api_key(client):
    login_res = client.post("/api/v1/auth/login", json={"username": "admin", "password": "AdminPassword123!"})
    token = login_res.json()["access_token"]
    key_res = client.post(
        "/api/v1/auth/apikeys",
        json={"name": "test-ci-key", "role": "mlops_engineer", "expires_in_days": 30},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert key_res.status_code == 201
    data = key_res.json()
    assert "api_key" in data
    assert data["api_key"].startswith("ma_mlo_")
    assert data["role"] == "mlops_engineer"


def test_audit_query_authenticated(client):
    login_res = client.post("/api/v1/auth/login", json={"username": "admin", "password": "AdminPassword123!"})
    token = login_res.json()["access_token"]
    res = client.get("/api/v1/auth/audit", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    data = res.json()
    assert "records" in data
    assert "total" in data


def test_audit_chain_verification_via_api(client):
    login_res = client.post("/api/v1/auth/login", json={"username": "admin", "password": "AdminPassword123!"})
    token = login_res.json()["access_token"]
    res = client.post("/api/v1/auth/audit/verify", headers={"Authorization": f"Bearer {token}"})
    assert res.status_code == 200
    data = res.json()
    assert "is_valid" in data
    assert "total_records" in data
    assert isinstance(data["tampered_indices"], list)


def test_roles_endpoint(client):
    res = client.get("/api/v1/auth/roles")
    assert res.status_code == 200
    roles = res.json()["roles"]
    assert "admin" in roles
    assert "mlops_engineer" in roles
    assert "llm_evaluator" in roles
    assert "viewer" in roles
    assert "admin:all" in roles["admin"]
