"""
app/auth/store.py
Database persistence and cryptographic audit ledger.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import logging
import os
import pathlib
import secrets
import sqlite3
from typing import Any

from app.auth.jwt import hash_password, verify_password
from app.auth.models import (
    AuditChainVerificationResult,
    AuditLogRecord,
    User,
    UserRole,
)

logger = logging.getLogger(__name__)

DEFAULT_AUTH_DB_PATH = os.getenv("MODELAUTOPSY_AUTH_DB_PATH", "auth_audit.db")
GENESIS_HASH = "GENESIS_0000000000000000000000000000000000000000000000000000000000000000"


def _get_connection(db_path: str | None = None) -> sqlite3.Connection:
    target = db_path or DEFAULT_AUTH_DB_PATH
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_auth_db(db_path: str | None = None) -> None:
    """Initialize SQLite tables for users, API keys, and cryptographic audit records."""
    conn = _get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    username TEXT UNIQUE NOT NULL,
                    email TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS api_keys (
                    key_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    key_hash TEXT NOT NULL,
                    prefix TEXT NOT NULL,
                    role TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL,
                    is_revoked INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    log_id TEXT UNIQUE NOT NULL,
                    timestamp TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    role TEXT NOT NULL,
                    action TEXT NOT NULL,
                    target_type TEXT NOT NULL,
                    target_id TEXT NOT NULL,
                    details_json TEXT NOT NULL,
                    client_ip TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    current_hash TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_timestamp ON audit_logs(timestamp DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_actor ON audit_logs(actor)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_audit_action ON audit_logs(action)"
            )

        # Seed default enterprise accounts if empty
        _seed_default_users(conn)
    finally:
        conn.close()


def _seed_default_users(conn: sqlite3.Connection) -> None:
    cur = conn.cursor()
    cur.execute("SELECT COUNT(*) FROM users")
    count = cur.fetchone()[0]
    if count == 0:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        default_accounts = [
            (
                "usr-admin-01",
                "admin",
                "admin@modelautopsy.ai",
                hash_password("AdminPassword123!"),
                UserRole.ADMIN.value,
                "Platform Administrator",
                1,
                now,
            ),
            (
                "usr-mlops-01",
                "mlops_engineer",
                "mlops@modelautopsy.ai",
                hash_password("MLOpsPassword123!"),
                UserRole.MLOPS_ENGINEER.value,
                "Lead MLOps Engineer",
                1,
                now,
            ),
            (
                "usr-eval-01",
                "llm_evaluator",
                "evaluator@modelautopsy.ai",
                hash_password("EvaluatorPassword123!"),
                UserRole.LLM_EVALUATOR.value,
                "AI Evaluation Researcher",
                1,
                now,
            ),
            (
                "usr-view-01",
                "viewer",
                "viewer@modelautopsy.ai",
                hash_password("ViewerPassword123!"),
                UserRole.VIEWER.value,
                "Audit & Security Viewer",
                1,
                now,
            ),
        ]
        with conn:
            conn.executemany(
                """
                INSERT OR IGNORE INTO users
                (user_id, username, email, password_hash, role, full_name, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                default_accounts,
            )
        logger.info("Initialized default RBAC user accounts.")


# ---------------------------------------------------------------------------
# User Operations
# ---------------------------------------------------------------------------

def get_user_by_username(username: str, db_path: str | None = None) -> tuple[User, str] | None:
    """Retrieve user and password hash by username."""
    conn = _get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT user_id, username, email, password_hash, role, full_name, is_active, created_at
            FROM users WHERE username = ? AND is_active = 1
            """,
            (username,),
        )
        row = cur.fetchone()
        if not row:
            return None
        user = User(
            user_id=row["user_id"],
            username=row["username"],
            email=row["email"],
            role=UserRole(row["role"]),
            full_name=row["full_name"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )
        return user, row["password_hash"]
    finally:
        conn.close()


def get_user_by_id(user_id: str, db_path: str | None = None) -> User | None:
    """Retrieve user by user_id."""
    conn = _get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT user_id, username, email, role, full_name, is_active, created_at
            FROM users WHERE user_id = ? AND is_active = 1
            """,
            (user_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        return User(
            user_id=row["user_id"],
            username=row["username"],
            email=row["email"],
            role=UserRole(row["role"]),
            full_name=row["full_name"],
            is_active=bool(row["is_active"]),
            created_at=row["created_at"],
        )
    finally:
        conn.close()


def create_user(
    username: str,
    email: str,
    password: str,
    role: UserRole,
    full_name: str = "",
    db_path: str | None = None,
) -> User:
    """Create a new user account with hashed password."""
    user_id = f"usr-{secrets.token_hex(6)}"
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()
    pwd_hash = hash_password(password)

    conn = _get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO users (user_id, username, email, password_hash, role, full_name, is_active, created_at)
                VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (user_id, username, email, pwd_hash, role.value, full_name, now),
            )
        return User(
            user_id=user_id,
            username=username,
            email=email,
            role=role,
            full_name=full_name,
            is_active=True,
            created_at=now,
        )
    finally:
        conn.close()


def list_users(db_path: str | None = None) -> list[User]:
    """List all registered users."""
    conn = _get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT user_id, username, email, role, full_name, is_active, created_at FROM users ORDER BY created_at ASC"
        )
        return [
            User(
                user_id=r["user_id"],
                username=r["username"],
                email=r["email"],
                role=UserRole(r["role"]),
                full_name=r["full_name"],
                is_active=bool(r["is_active"]),
                created_at=r["created_at"],
            )
            for r in cur.fetchall()
        ]
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# API Key Operations
# ---------------------------------------------------------------------------

def create_api_key(
    name: str,
    role: UserRole,
    expires_in_days: int = 90,
    db_path: str | None = None,
) -> tuple[str, str]:
    """Issue a scoped API key; returns (full_api_key, key_id)."""
    raw_secret = secrets.token_urlsafe(32)
    key_prefix = f"ma_{role.value[:3]}_{raw_secret[:6]}"
    full_api_key = f"{key_prefix}.{raw_secret}"
    key_hash = hashlib.sha256(full_api_key.encode("utf-8")).hexdigest()
    key_id = f"key-{secrets.token_hex(6)}"

    now = datetime.datetime.now(datetime.timezone.utc)
    expires = now + datetime.timedelta(days=expires_in_days)

    conn = _get_connection(db_path)
    try:
        with conn:
            conn.execute(
                """
                INSERT INTO api_keys (key_id, name, key_hash, prefix, role, created_at, expires_at, is_revoked)
                VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (key_id, name, key_hash, key_prefix, role.value, now.isoformat(), expires.isoformat()),
            )
        return full_api_key, key_id
    finally:
        conn.close()


def verify_api_key(api_key: str, db_path: str | None = None) -> tuple[str, UserRole] | None:
    """Verify an API key and return (key_name, role) if active and unexpired."""
    key_hash = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()

    conn = _get_connection(db_path)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT name, role, expires_at, is_revoked
            FROM api_keys
            WHERE key_hash = ? AND is_revoked = 0
            """,
            (key_hash,),
        )
        row = cur.fetchone()
        if not row:
            return None
        if row["expires_at"] < now_iso:
            return None
        return row["name"], UserRole(row["role"])
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Cryptographic Chained Audit Ledger
# ---------------------------------------------------------------------------

def _calculate_audit_hash(
    prev_hash: str,
    timestamp: str,
    actor: str,
    role: str,
    action: str,
    target_type: str,
    target_id: str,
    details_json: str,
    client_ip: str,
) -> str:
    """Compute deterministic SHA-256 hash for audit record."""
    payload_str = f"{prev_hash}|{timestamp}|{actor}|{role}|{action}|{target_type}|{target_id}|{details_json}|{client_ip}"
    return hashlib.sha256(payload_str.encode("utf-8")).hexdigest()


def create_audit_entry(
    actor: str,
    role: str,
    action: str,
    target_type: str,
    target_id: str,
    details: dict[str, Any] | None = None,
    client_ip: str = "127.0.0.1",
    db_path: str | None = None,
) -> AuditLogRecord:
    """Append a tamper-evident, cryptographically chained audit log record."""
    log_id = f"aud-{secrets.token_hex(8)}"
    timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat()
    details_dict = details or {}
    details_json = json.dumps(details_dict, separators=(",", ":"), sort_keys=True)

    conn = _get_connection(db_path)
    try:
        cur = conn.cursor()
        # Find the previous entry's current_hash
        cur.execute("SELECT current_hash FROM audit_logs ORDER BY id DESC LIMIT 1")
        last_row = cur.fetchone()
        prev_hash = last_row["current_hash"] if last_row else GENESIS_HASH

        current_hash = _calculate_audit_hash(
            prev_hash=prev_hash,
            timestamp=timestamp,
            actor=actor,
            role=role,
            action=action,
            target_type=target_type,
            target_id=target_id,
            details_json=details_json,
            client_ip=client_ip,
        )

        with conn:
            conn.execute(
                """
                INSERT INTO audit_logs
                (log_id, timestamp, actor, role, action, target_type, target_id, details_json, client_ip, prev_hash, current_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (log_id, timestamp, actor, role, action, target_type, target_id, details_json, client_ip, prev_hash, current_hash),
            )

        return AuditLogRecord(
            log_id=log_id,
            timestamp=timestamp,
            actor=actor,
            role=role,
            action=action,
            target_type=target_type,
            target_id=target_id,
            details=details_dict,
            client_ip=client_ip,
            prev_hash=prev_hash,
            current_hash=current_hash,
        )
    finally:
        conn.close()


def query_audit_logs(
    actor: str | None = None,
    action: str | None = None,
    target_type: str | None = None,
    limit: int = 50,
    offset: int = 0,
    db_path: str | None = None,
) -> tuple[list[AuditLogRecord], int]:
    """Query audit logs with optional filters and total count."""
    conn = _get_connection(db_path)
    try:
        cur = conn.cursor()
        clauses = []
        params = []
        if actor:
            clauses.append("actor = ?")
            params.append(actor)
        if action:
            clauses.append("action = ?")
            params.append(action)
        if target_type:
            clauses.append("target_type = ?")
            params.append(target_type)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        cur.execute(f"SELECT COUNT(*) FROM audit_logs {where_sql}", params)
        total = cur.fetchone()[0]

        query_sql = f"""
            SELECT log_id, timestamp, actor, role, action, target_type, target_id, details_json, client_ip, prev_hash, current_hash
            FROM audit_logs
            {where_sql}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        cur.execute(query_sql, params + [limit, offset])
        records = []
        for r in cur.fetchall():
            records.append(
                AuditLogRecord(
                    log_id=r["log_id"],
                    timestamp=r["timestamp"],
                    actor=r["actor"],
                    role=r["role"],
                    action=r["action"],
                    target_type=r["target_type"],
                    target_id=r["target_id"],
                    details=json.loads(r["details_json"]),
                    client_ip=r["client_ip"],
                    prev_hash=r["prev_hash"],
                    current_hash=r["current_hash"],
                )
            )
        return records, total
    finally:
        conn.close()


def verify_audit_chain(db_path: str | None = None) -> AuditChainVerificationResult:
    """
    Cryptographically verify the entire audit ledger from Genesis to head.
    Detects any row modifications, deletions, or injected records.
    """
    conn = _get_connection(db_path)
    now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT id, log_id, timestamp, actor, role, action, target_type, target_id, details_json, client_ip, prev_hash, current_hash
            FROM audit_logs
            ORDER BY id ASC
            """
        )
        rows = cur.fetchall()
        total_records = len(rows)

        if total_records == 0:
            return AuditChainVerificationResult(
                is_valid=True,
                total_records=0,
                verified_at=now_iso,
                genesis_hash=GENESIS_HASH,
                latest_hash=GENESIS_HASH,
                tampered_indices=[],
                message="Audit ledger is empty. Chain is intact at Genesis.",
            )

        expected_prev = GENESIS_HASH
        tampered_indices: list[int] = []

        for idx, r in enumerate(rows):
            # Check 1: prev_hash links to expected previous current_hash
            if r["prev_hash"] != expected_prev:
                tampered_indices.append(idx)

            # Check 2: current_hash matches deterministic recalculation
            recomputed = _calculate_audit_hash(
                prev_hash=r["prev_hash"],
                timestamp=r["timestamp"],
                actor=r["actor"],
                role=r["role"],
                action=r["action"],
                target_type=r["target_type"],
                target_id=r["target_id"],
                details_json=r["details_json"],
                client_ip=r["client_ip"],
            )
            if recomputed != r["current_hash"]:
                tampered_indices.append(idx)

            expected_prev = r["current_hash"]

        is_valid = len(tampered_indices) == 0
        latest_hash = rows[-1]["current_hash"] if rows else GENESIS_HASH

        return AuditChainVerificationResult(
            is_valid=is_valid,
            total_records=total_records,
            verified_at=now_iso,
            genesis_hash=GENESIS_HASH,
            latest_hash=latest_hash,
            tampered_indices=sorted(list(set(tampered_indices))),
            message="Audit chain verification passed. All cryptographic signatures intact."
            if is_valid
            else f"Cryptographic tamper detected at records: {tampered_indices}",
        )
    finally:
        conn.close()
