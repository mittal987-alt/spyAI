"""
app/recovery/tracker.py
Experiment Tracking & Artifact Management Engine.
Interfaces with MLflow if installed, and maintains an authoritative SQLite store in `artifacts/experiments.db`.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import ARTIFACTS_DIR, MLFLOW_TRACKING_URI

logger = logging.getLogger(__name__)

EXPERIMENTS_DB_PATH: Path = ARTIFACTS_DIR / "experiments.db"

# Optional MLflow integration
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore[assignment]
    MLFLOW_AVAILABLE = False


_SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id       TEXT PRIMARY KEY,
    name                TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    task_type           TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    run_id              TEXT PRIMARY KEY,
    experiment_id       TEXT NOT NULL,
    model_name          TEXT NOT NULL,
    status              TEXT NOT NULL,
    config_json         TEXT NOT NULL,
    metrics_json        TEXT NOT NULL DEFAULT '{}',
    artifact_uri        TEXT,
    model_size_kb       REAL DEFAULT 0.0,
    duration_sec        REAL DEFAULT 0.0,
    error_message       TEXT,
    started_at          TEXT NOT NULL,
    completed_at        TEXT,
    FOREIGN KEY(experiment_id) REFERENCES experiments(experiment_id)
);

CREATE INDEX IF NOT EXISTS idx_expr_model ON experiment_runs(model_name);
CREATE INDEX IF NOT EXISTS idx_expr_status ON experiment_runs(status);

CREATE TABLE IF NOT EXISTS model_comparisons (
    comparison_id       TEXT PRIMARY KEY,
    model_name          TEXT NOT NULL,
    champion_id         TEXT NOT NULL,
    challenger_id       TEXT NOT NULL,
    result_json         TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS recovery_decisions (
    decision_id         TEXT PRIMARY KEY,
    model_name          TEXT NOT NULL,
    challenger_id       TEXT NOT NULL,
    status              TEXT NOT NULL,
    decision_json       TEXT NOT NULL,
    decided_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deployment_history (
    deployment_id       TEXT PRIMARY KEY,
    model_name          TEXT NOT NULL,
    model_id            TEXT NOT NULL,
    model_version       TEXT NOT NULL,
    target_stage        TEXT NOT NULL,
    previous_stage      TEXT NOT NULL,
    approved_by         TEXT,
    status              TEXT NOT NULL,
    deployed_at         TEXT NOT NULL,
    details_json        TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_deploy_model ON deployment_history(model_name);
"""


def _connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or EXPERIMENTS_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def initialize_experiments_db(db_path: Path | None = None) -> None:
    """Initialize experiments tables."""
    with _connect(db_path) as conn:
        conn.executescript(_SCHEMA)


def create_experiment(
    name: str,
    model_name: str,
    task_type: str = "classification",
    db_path: Path | None = None,
) -> str:
    """Create a new experiment record. Syncs with MLflow if available."""
    initialize_experiments_db(db_path)
    exp_id = f"exp-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO experiments (experiment_id, name, model_name, task_type, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (exp_id, name, model_name, task_type, now),
        )

    if MLFLOW_AVAILABLE:
        try:
            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment(name)
        except Exception as exc:
            logger.warning("MLflow set_experiment failed: %s", exc)

    return exp_id


def log_run_start(
    experiment_id: str,
    config: dict[str, Any],
    db_path: Path | None = None,
) -> str:
    """Record run initialization."""
    initialize_experiments_db(db_path)
    run_id = f"run-{uuid.uuid4().hex[:10]}"
    now = datetime.now(timezone.utc).isoformat()
    model_name = config.get("model_name", "unknown")

    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO experiments (experiment_id, name, model_name, task_type, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                experiment_id,
                config.get("experiment_name", "Default Experiment"),
                model_name,
                config.get("task_type", "classification"),
                now,
            ),
        )
        conn.execute(
            """
            INSERT INTO experiment_runs (run_id, experiment_id, model_name, status, config_json, started_at)
            VALUES (?, ?, ?, 'training', ?, ?)
            """,
            (run_id, experiment_id, model_name, json.dumps(config, default=str), now),
        )

    return run_id


def log_run_completion(
    run_id: str,
    metrics: dict[str, float],
    artifact_uri: str | None = None,
    model_size_kb: float = 0.0,
    duration_sec: float = 0.0,
    error_message: str | None = None,
    db_path: Path | None = None,
) -> None:
    """Mark run complete with metrics and artifacts."""
    initialize_experiments_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    status = "failed" if error_message else "completed"

    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE experiment_runs
            SET status = ?, metrics_json = ?, artifact_uri = ?,
                model_size_kb = ?, duration_sec = ?, error_message = ?, completed_at = ?
            WHERE run_id = ?
            """,
            (
                status,
                json.dumps(metrics),
                artifact_uri,
                model_size_kb,
                duration_sec,
                error_message,
                now,
                run_id,
            ),
        )


def get_run(run_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    """Retrieve run details."""
    initialize_experiments_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM experiment_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not row:
            return None
        d = dict(row)
        d["config"] = json.loads(d.pop("config_json", "{}"))
        d["metrics"] = json.loads(d.pop("metrics_json", "{}"))
        return d


get_experiment_run = get_run


def list_runs(
    experiment_id: str | None = None,
    model_name: str | None = None,
    limit: int = 50,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Query recent experiment runs."""
    initialize_experiments_db(db_path)
    clauses, params = [], []
    if experiment_id:
        clauses.append("experiment_id = ?")
        params.append(experiment_id)
    if model_name:
        clauses.append("model_name = ?")
        params.append(model_name)

    where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
    params.append(limit)

    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM experiment_runs {where} ORDER BY started_at DESC LIMIT ?",
            params,
        ).fetchall()
        runs = []
        for r in rows:
            d = dict(r)
            d["config"] = json.loads(d.pop("config_json", "{}"))
            d["metrics"] = json.loads(d.pop("metrics_json", "{}"))
            runs.append(d)
        return runs


def save_comparison(comp: dict[str, Any], db_path: Path | None = None) -> None:
    """Persist champion vs challenger evaluation comparison."""
    initialize_experiments_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO model_comparisons
            (comparison_id, model_name, champion_id, challenger_id, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                comp["comparison_id"],
                comp["model_name"],
                comp["champion_id"],
                comp["challenger_id"],
                json.dumps(comp, default=str),
                now,
            ),
        )


def get_comparison(comparison_id: str, db_path: Path | None = None) -> dict[str, Any] | None:
    initialize_experiments_db(db_path)
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT result_json FROM model_comparisons WHERE comparison_id = ?",
            (comparison_id,),
        ).fetchone()
        return json.loads(row["result_json"]) if row else None


def save_recovery_decision(dec: dict[str, Any], db_path: Path | None = None) -> None:
    initialize_experiments_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO recovery_decisions
            (decision_id, model_name, challenger_id, status, decision_json, decided_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                dec["decision_id"],
                dec["model_name"],
                dec["challenger_id"],
                dec["status"],
                json.dumps(dec, default=str),
                now,
            ),
        )


def save_deployment_record(dep: dict[str, Any], db_path: Path | None = None) -> None:
    initialize_experiments_db(db_path)
    now = datetime.now(timezone.utc).isoformat()
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO deployment_history
            (deployment_id, model_name, model_id, model_version, target_stage, previous_stage, approved_by, status, deployed_at, details_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dep["deployment_id"],
                dep["model_name"],
                dep["model_id"],
                dep["model_version"],
                dep["target_stage"],
                dep.get("previous_stage", "staging"),
                dep.get("approved_by"),
                dep["status"],
                now,
                json.dumps(dep, default=str),
            ),
        )


def list_deployments(model_name: str | None = None, limit: int = 50, db_path: Path | None = None) -> list[dict[str, Any]]:
    initialize_experiments_db(db_path)
    clause = "WHERE model_name = ?" if model_name else ""
    params = [model_name, limit] if model_name else [limit]

    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM deployment_history {clause} ORDER BY deployed_at DESC LIMIT ?",
            params,
        ).fetchall()
        results = []
        for r in rows:
            d = dict(r)
            d["details"] = json.loads(d.pop("details_json", "{}"))
            results.append(d)
        return results
