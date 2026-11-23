"""
app/multi_agent/memory.py
Persistent storage for multi-agent workflows, checkpointing, telemetry, and approvals.
Uses SQLite for zero-configuration, robust local storage in `artifacts/multi_agent.db`.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ARTIFACTS_DIR

logger = logging.getLogger(__name__)

MULTI_AGENT_DB_PATH: Path = ARTIFACTS_DIR / "multi_agent.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS multi_agent_workflows (
    session_id          TEXT PRIMARY KEY,
    org_id              TEXT NOT NULL,
    task_type           TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    status              TEXT NOT NULL,
    state_json          TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_maw_org ON multi_agent_workflows(org_id);
CREATE INDEX IF NOT EXISTS idx_maw_status ON multi_agent_workflows(status);
CREATE INDEX IF NOT EXISTS idx_maw_created ON multi_agent_workflows(created_at);

CREATE TABLE IF NOT EXISTS multi_agent_logs (
    log_id              TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL,
    agent_role          TEXT NOT NULL,
    action              TEXT NOT NULL,
    message             TEXT NOT NULL,
    level               TEXT NOT NULL DEFAULT 'info',
    details_json        TEXT NOT NULL DEFAULT '{}',
    timestamp           TEXT NOT NULL,
    FOREIGN KEY(session_id) REFERENCES multi_agent_workflows(session_id)
);

CREATE INDEX IF NOT EXISTS idx_mal_session ON multi_agent_logs(session_id);

CREATE TABLE IF NOT EXISTS multi_agent_approvals (
    approval_id         TEXT PRIMARY KEY,
    session_id          TEXT NOT NULL,
    action              TEXT NOT NULL,
    target              TEXT NOT NULL,
    reason              TEXT NOT NULL,
    risk_level          TEXT NOT NULL,
    status              TEXT NOT NULL DEFAULT 'pending',
    requested_by        TEXT NOT NULL,
    requested_at        TEXT NOT NULL,
    decided_at          TEXT,
    decision_notes      TEXT,
    payload_json        TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY(session_id) REFERENCES multi_agent_workflows(session_id)
);

CREATE INDEX IF NOT EXISTS idx_maa_status ON multi_agent_approvals(status);

CREATE TABLE IF NOT EXISTS multi_agent_knowledge (
    id                  TEXT PRIMARY KEY,
    org_id              TEXT NOT NULL,
    key                 TEXT NOT NULL,
    value_json          TEXT NOT NULL,
    updated_at          TEXT NOT NULL,
    UNIQUE(org_id, key)
);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or MULTI_AGENT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def initialize_memory_db(db_path: Path | None = None) -> None:
    """Create tables and indexes if they do not exist."""
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA)


def save_workflow_state(
    session_id: str,
    state: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    """Save or update full agent state checkpoint."""
    initialize_memory_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    org_id = state.get("org_id", "default_org")
    task_type = state.get("task_type", "drift_investigation")
    model_name = state.get("model_name", "unknown")
    status = state.get("status", "running")

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO multi_agent_workflows (session_id, org_id, task_type, model_name, status, state_json, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                status = excluded.status,
                state_json = excluded.state_json,
                updated_at = excluded.updated_at
            """,
            (
                session_id,
                org_id,
                task_type,
                model_name,
                status,
                json.dumps(state, default=str),
                state.get("created_at", now),
                now,
            ),
        )


def get_workflow_state(
    session_id: str,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    """Retrieve the full workflow state by session_id."""
    initialize_memory_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT state_json FROM multi_agent_workflows WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        if not row:
            return None
        return json.loads(row["state_json"])


def list_workflows(
    limit: int = 50,
    offset: int = 0,
    org_id: str | None = None,
    status: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List workflows summary."""
    initialize_memory_db(db_path)
    clauses, params = [], []
    if org_id:
        clauses.append("org_id = ?")
        params.append(org_id)
    if status:
        clauses.append("status = ?")
        params.append(status)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.extend([limit, offset])

    with _connect(db_path) as conn:
        rows = conn.execute(
            f"""
            SELECT session_id, org_id, task_type, model_name, status, created_at, updated_at
            FROM multi_agent_workflows
            {where}
            ORDER BY created_at DESC
            LIMIT ? OFFSET ?
            """,
            params,
        ).fetchall()
        return [dict(r) for r in rows]


def add_approval_request(
    session_id: str,
    approval: dict[str, Any],
    db_path: Path | None = None,
) -> str:
    """Store an approval request."""
    initialize_memory_db(db_path)
    app_id = approval.get("approval_id") or f"appr-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO multi_agent_approvals
            (approval_id, session_id, action, target, reason, risk_level, status, requested_by, requested_at, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                app_id,
                session_id,
                approval.get("action", "unknown"),
                approval.get("target", "unknown"),
                approval.get("reason", ""),
                approval.get("risk_level", "medium"),
                approval.get("status", "pending"),
                approval.get("requested_by", "system"),
                approval.get("requested_at", now),
                json.dumps(approval.get("payload", {})),
            ),
        )
    return app_id


def resolve_approval(
    approval_id: str,
    decision: str,  # "approved" or "rejected"
    decision_notes: str = "",
    db_path: Path | None = None,
) -> bool:
    """Mark an approval request as approved or rejected."""
    initialize_memory_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            UPDATE multi_agent_approvals
            SET status = ?, decided_at = ?, decision_notes = ?
            WHERE approval_id = ?
            """,
            (decision, now, decision_notes, approval_id),
        )
        return cursor.rowcount > 0


def get_pending_approvals(
    org_id: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """List all approvals waiting for human decision."""
    initialize_memory_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT a.*, w.model_name
            FROM multi_agent_approvals a
            JOIN multi_agent_workflows w ON a.session_id = w.session_id
            WHERE a.status = 'pending'
            ORDER BY a.requested_at ASC
            """
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json", "{}"))
            results.append(d)
        return results


def append_execution_log(
    session_id: str,
    log: dict[str, Any],
    db_path: Path | None = None,
) -> None:
    """Append a structured log entry."""
    initialize_memory_db(db_path)
    log_id = log.get("log_id") or f"log-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO multi_agent_logs (log_id, session_id, agent_role, action, message, level, details_json, timestamp)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                log_id,
                session_id,
                log.get("agent_role", "system"),
                log.get("action", "step"),
                log.get("message", ""),
                log.get("level", "info"),
                json.dumps(log.get("details", {})),
                log.get("timestamp", now),
            ),
        )


def get_execution_logs(
    session_id: str,
    limit: int = 100,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Retrieve log entries for a workflow."""
    initialize_memory_db(db_path)
    with _connect(db_path) as conn:
        rows = conn.execute(
            """
            SELECT * FROM multi_agent_logs
            WHERE session_id = ?
            ORDER BY timestamp ASC
            LIMIT ?
            """,
            (session_id, limit),
        ).fetchall()
        logs = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json", "{}"))
            logs.append(d)
        return logs
