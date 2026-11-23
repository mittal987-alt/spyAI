"""
app/rca/store.py
SQLite-backed incident store for RCA Engine.
Uses raw sqlite3 for independence from the SQLAlchemy layer.
DB file: <project_root>/rca_incidents.db
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

RCA_DB_PATH: Path = Path(
    __import__("os").getenv("RCA_DB_PATH", str(PROJECT_ROOT / "rca_incidents.db"))
)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------
_DDL = """
CREATE TABLE IF NOT EXISTS incidents (
    incident_id      TEXT PRIMARY KEY,
    model_name       TEXT NOT NULL,
    model_version    TEXT,
    triggered_by     TEXT NOT NULL DEFAULT 'manual',
    status           TEXT NOT NULL DEFAULT 'open',
    severity         TEXT NOT NULL DEFAULT 'MEDIUM',
    created_at       TEXT NOT NULL,
    updated_at       TEXT NOT NULL,
    acknowledged_at  TEXT,
    resolved_at      TEXT,
    assigned_to      TEXT,
    resolution_summary TEXT,
    tags_json        TEXT NOT NULL DEFAULT '[]'
);

CREATE INDEX IF NOT EXISTS idx_incidents_model  ON incidents(model_name);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents(status);
CREATE INDEX IF NOT EXISTS idx_incidents_severity ON incidents(severity);
CREATE INDEX IF NOT EXISTS idx_incidents_created ON incidents(created_at);

CREATE TABLE IF NOT EXISTS rca_reports (
    report_id    TEXT PRIMARY KEY,
    incident_id  TEXT NOT NULL,
    report_json  TEXT NOT NULL,
    created_at   TEXT NOT NULL,
    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id)
);

CREATE INDEX IF NOT EXISTS idx_reports_incident ON rca_reports(incident_id);

CREATE TABLE IF NOT EXISTS timeline_events (
    event_id     TEXT PRIMARY KEY,
    incident_id  TEXT NOT NULL,
    timestamp    TEXT NOT NULL,
    event_type   TEXT NOT NULL,
    description  TEXT NOT NULL,
    source       TEXT NOT NULL DEFAULT 'system',
    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id)
);

CREATE INDEX IF NOT EXISTS idx_events_incident ON timeline_events(incident_id);

CREATE TABLE IF NOT EXISTS incident_dependencies (
    dep_id       TEXT PRIMARY KEY,
    incident_id  TEXT NOT NULL,
    upstream_json    TEXT NOT NULL DEFAULT '[]',
    downstream_json  TEXT NOT NULL DEFAULT '[]',
    related_incidents_json TEXT NOT NULL DEFAULT '[]',
    updated_at   TEXT NOT NULL,
    FOREIGN KEY (incident_id) REFERENCES incidents(incident_id)
);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or RCA_DB_PATH
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    return conn


def initialize_db(db_path: Path | None = None) -> None:
    """Create tables if they don't exist."""
    path = db_path or RCA_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(path) as conn:
        conn.executescript(_DDL)
    logger.info("RCA database initialized at %s", path)


# ---------------------------------------------------------------------------
# Incidents
# ---------------------------------------------------------------------------

def _row_to_incident(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["tags"] = json.loads(d.pop("tags_json", "[]"))
    return d


def create_incident(
    model_name: str,
    model_version: str | None = None,
    triggered_by: str = "manual",
    severity: str = "MEDIUM",
    tags: list[str] | None = None,
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Create and persist a new incident. Returns the incident dict."""
    incident_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT INTO incidents
               (incident_id, model_name, model_version, triggered_by, status,
                severity, created_at, updated_at, tags_json)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                incident_id, model_name, model_version, triggered_by,
                "open", severity, now, now,
                json.dumps(tags or []),
            ),
        )
        _add_event_conn(conn, incident_id, "incident_created",
                        f"Incident created for model '{model_name}' (severity={severity})",
                        source="system")
    logger.info("RCA incident created: %s model=%s", incident_id, model_name)
    return get_incident(incident_id, db_path)


def get_incident(incident_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM incidents WHERE incident_id=?", (incident_id,)
        ).fetchone()
    return _row_to_incident(row) if row else None


def list_incidents(
    limit: int = 50,
    offset: int = 0,
    status: str | None = None,
    severity: str | None = None,
    model_name: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    clauses, params = [], []
    if status:
        clauses.append("status=?"); params.append(status)
    if severity:
        clauses.append("severity=?"); params.append(severity)
    if model_name:
        clauses.append("model_name=?"); params.append(model_name)
    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params += [limit, offset]
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM incidents {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
            params,
        ).fetchall()
    return [_row_to_incident(r) for r in rows]


def count_incidents(
    status: str | None = None,
    db_path: Path | None = None,
) -> int:
    clause = "WHERE status=?" if status else ""
    params = [status] if status else []
    with _connect(db_path) as conn:
        return conn.execute(
            f"SELECT COUNT(*) FROM incidents {clause}", params
        ).fetchone()[0]


def update_incident_status(
    incident_id: str,
    status: str,
    resolution_summary: str | None = None,
    assigned_to: str | None = None,
    db_path: Path | None = None,
) -> dict[str, Any] | None:
    now = datetime.now(UTC).isoformat()
    sets = ["status=?", "updated_at=?"]
    params: list[Any] = [status, now]

    if resolution_summary is not None:
        sets.append("resolution_summary=?"); params.append(resolution_summary)
    if assigned_to is not None:
        sets.append("assigned_to=?"); params.append(assigned_to)
    if status == "acknowledged":
        sets.append("acknowledged_at=?"); params.append(now)
    if status == "resolved":
        sets.append("resolved_at=?"); params.append(now)

    params.append(incident_id)
    with _connect(db_path) as conn:
        conn.execute(
            f"UPDATE incidents SET {', '.join(sets)} WHERE incident_id=?", params
        )
        _add_event_conn(conn, incident_id, f"status_changed_to_{status}",
                        f"Incident status changed to '{status}'", source="user")
    return get_incident(incident_id, db_path)


# ---------------------------------------------------------------------------
# RCA Reports
# ---------------------------------------------------------------------------

def save_rca_report(
    incident_id: str,
    report: dict[str, Any],
    db_path: Path | None = None,
) -> str:
    """Persist serialised RCAReport. Returns report_id."""
    report_id = str(uuid.uuid4())
    now = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO rca_reports (report_id, incident_id, report_json, created_at) VALUES (?,?,?,?)",
            (report_id, incident_id, json.dumps(report), now),
        )
        # Keep only the latest report per incident (replace old one)
        conn.execute(
            """DELETE FROM rca_reports WHERE incident_id=? AND report_id!=?""",
            (incident_id, report_id),
        )
        _add_event_conn(conn, incident_id, "rca_analysis_completed",
                        f"RCA analysis completed (severity={report.get('overall_severity','?')})",
                        source="rca_engine")
    return report_id


def get_rca_report(
    incident_id: str, db_path: Path | None = None
) -> dict[str, Any] | None:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT report_json FROM rca_reports WHERE incident_id=? ORDER BY created_at DESC LIMIT 1",
            (incident_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None


# ---------------------------------------------------------------------------
# Timeline events
# ---------------------------------------------------------------------------

def _add_event_conn(
    conn: sqlite3.Connection,
    incident_id: str,
    event_type: str,
    description: str,
    source: str = "system",
) -> None:
    conn.execute(
        "INSERT INTO timeline_events (event_id, incident_id, timestamp, event_type, description, source) VALUES (?,?,?,?,?,?)",
        (str(uuid.uuid4()), incident_id, datetime.now(UTC).isoformat(), event_type, description, source),
    )


def add_timeline_event(
    incident_id: str,
    event_type: str,
    description: str,
    source: str = "system",
    db_path: Path | None = None,
) -> None:
    with _connect(db_path) as conn:
        _add_event_conn(conn, incident_id, event_type, description, source)


def list_timeline_events(
    incident_id: str, db_path: Path | None = None
) -> list[dict[str, Any]]:
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM timeline_events WHERE incident_id=? ORDER BY timestamp ASC",
            (incident_id,),
        ).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

def set_dependencies(
    incident_id: str,
    upstream: list[str],
    downstream: list[str],
    related_incidents: list[str],
    db_path: Path | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC).isoformat()
    dep_id = str(uuid.uuid4())
    with _connect(db_path) as conn:
        conn.execute(
            """INSERT OR REPLACE INTO incident_dependencies
               (dep_id, incident_id, upstream_json, downstream_json,
                related_incidents_json, updated_at)
               VALUES (?,?,?,?,?,?)""",
            (dep_id, incident_id, json.dumps(upstream), json.dumps(downstream),
             json.dumps(related_incidents), now),
        )
        _add_event_conn(conn, incident_id, "dependencies_updated",
                        f"Dependencies set: {len(upstream)} upstream, {len(downstream)} downstream",
                        source="user")
    return get_dependencies(incident_id, db_path)


def get_dependencies(
    incident_id: str, db_path: Path | None = None
) -> dict[str, Any]:
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM incident_dependencies WHERE incident_id=? ORDER BY updated_at DESC LIMIT 1",
            (incident_id,),
        ).fetchone()
    if not row:
        return {"incident_id": incident_id, "upstream": [], "downstream": [], "related_incidents": []}
    d = dict(row)
    return {
        "incident_id": incident_id,
        "upstream": json.loads(d["upstream_json"]),
        "downstream": json.loads(d["downstream_json"]),
        "related_incidents": json.loads(d["related_incidents_json"]),
        "updated_at": d["updated_at"],
    }


# ---------------------------------------------------------------------------
# Dashboard helpers
# ---------------------------------------------------------------------------

def get_dashboard_stats(db_path: Path | None = None) -> dict[str, Any]:
    with _connect(db_path) as conn:
        total = conn.execute("SELECT COUNT(*) FROM incidents").fetchone()[0]
        open_count = conn.execute("SELECT COUNT(*) FROM incidents WHERE status='open'").fetchone()[0]
        investigating = conn.execute("SELECT COUNT(*) FROM incidents WHERE status='investigating'").fetchone()[0]
        critical = conn.execute("SELECT COUNT(*) FROM incidents WHERE severity='CRITICAL'").fetchone()[0]
        high = conn.execute("SELECT COUNT(*) FROM incidents WHERE severity='HIGH'").fetchone()[0]
        top_models = conn.execute(
            "SELECT model_name, COUNT(*) as cnt FROM incidents GROUP BY model_name ORDER BY cnt DESC LIMIT 5"
        ).fetchall()
        recent = conn.execute(
            "SELECT * FROM incidents ORDER BY created_at DESC LIMIT 5"
        ).fetchall()
    return {
        "total_incidents": total,
        "open_incidents": open_count,
        "investigating_incidents": investigating,
        "critical_count": critical,
        "high_count": high,
        "top_affected_models": [{"model_name": r[0], "incident_count": r[1]} for r in top_models],
        "recent_incidents": [_row_to_incident(r) for r in recent],
    }
