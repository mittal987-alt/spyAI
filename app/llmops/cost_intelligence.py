"""
app/llmops/cost_intelligence.py
LLM Cost Tracking, Budget Limits, Spending Threshold Alerts & Dynamic Pricing Registry.
"""
from __future__ import annotations

import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import PROJECT_ROOT
from app.llmops.models import BudgetConfig, CostSummary, ModelPricingConfig
from app.llmops.observability import _resolve_db_path, initialize_llmops_db

logger = logging.getLogger(__name__)


def initialize_cost_tables(db_path: str | Path | None = None) -> None:
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS project_budgets (
                budget_id TEXT PRIMARY KEY,
                project_id TEXT UNIQUE NOT NULL,
                monthly_limit_usd REAL NOT NULL,
                warning_threshold_pct REAL NOT NULL DEFAULT 75.0,
                critical_threshold_pct REAL NOT NULL DEFAULT 90.0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )

        # Seed global default budget ($100.00 / mo)
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            """
            INSERT OR IGNORE INTO project_budgets (
                budget_id, project_id, monthly_limit_usd, warning_threshold_pct, critical_threshold_pct, created_at, updated_at
            )
            VALUES ('global-budget', 'global', 100.0, 75.0, 90.0, ?, ?)
            """,
            (now, now),
        )


def set_project_budget(
    project_id: str,
    monthly_limit_usd: float,
    warning_threshold_pct: float = 75.0,
    critical_threshold_pct: float = 90.0,
    db_path: str | Path | None = None,
) -> BudgetConfig:
    """Create or update a budget limit for a project."""
    initialize_cost_tables(db_path)
    path = _resolve_db_path(db_path)

    now = datetime.now(timezone.utc).isoformat()
    clean_proj = project_id.strip()

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO project_budgets (
                budget_id, project_id, monthly_limit_usd, warning_threshold_pct, critical_threshold_pct, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(project_id) DO UPDATE SET
                monthly_limit_usd = excluded.monthly_limit_usd,
                warning_threshold_pct = excluded.warning_threshold_pct,
                critical_threshold_pct = excluded.critical_threshold_pct,
                updated_at = excluded.updated_at
            """,
            (
                f"budget-{clean_proj}",
                clean_proj,
                monthly_limit_usd,
                warning_threshold_pct,
                critical_threshold_pct,
                now,
                now,
            ),
        )

    return get_project_budget(clean_proj, db_path=path)


def get_project_budget(project_id: str = "global", db_path: str | Path | None = None) -> BudgetConfig:
    """Retrieve current budget and spend status."""
    initialize_cost_tables(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM project_budgets WHERE project_id = ?", (project_id,)).fetchone()
        if not row:
            row = conn.execute("SELECT * FROM project_budgets WHERE project_id = 'global'").fetchone()

        # Calculate current spend for this project
        query = "SELECT SUM(estimated_cost_usd) as total_spend FROM llm_traces"
        params = []
        if project_id != "global":
            query += " WHERE project_id = ?"
            params.append(project_id)
        spend_row = conn.execute(query, params).fetchone()
        current_spend = float(spend_row["total_spend"] or 0.0)

    limit = float(row["monthly_limit_usd"]) if row else 100.0
    warn_pct = float(row["warning_threshold_pct"]) if row else 75.0
    crit_pct = float(row["critical_threshold_pct"]) if row else 90.0

    pct = (current_spend / max(0.01, limit)) * 100.0
    if pct >= 100.0:
        status = "EXCEEDED"
    elif pct >= crit_pct:
        status = "CRITICAL"
    elif pct >= warn_pct:
        status = "WARNING"
    else:
        status = "OK"

    return BudgetConfig(
        budget_id=row["budget_id"] if row else "default",
        project_id=project_id,
        monthly_limit_usd=limit,
        warning_threshold_pct=warn_pct,
        critical_threshold_pct=crit_pct,
        current_spend_usd=round(current_spend, 4),
        status=status,
    )


def update_model_pricing(
    provider: str,
    model: str,
    input_cost_per_1k: float,
    output_cost_per_1k: float,
    active: bool = True,
    db_path: str | Path | None = None,
) -> ModelPricingConfig:
    """Configure custom runtime pricing per 1k tokens for a model."""
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)

    p_clean = provider.strip().lower()
    m_clean = model.strip().lower()

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO model_pricing (provider, model, input_cost_per_1k, output_cost_per_1k, active)
            VALUES (?, ?, ?, ?, ?)
            """,
            (p_clean, m_clean, input_cost_per_1k, output_cost_per_1k, 1 if active else 0),
        )

    return ModelPricingConfig(
        provider=p_clean,
        model=m_clean,
        input_cost_per_1k=input_cost_per_1k,
        output_cost_per_1k=output_cost_per_1k,
        active=active,
    )


def list_model_pricing(db_path: str | Path | None = None) -> list[ModelPricingConfig]:
    """Retrieve all model pricing records."""
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM model_pricing ORDER BY provider, model").fetchall()

    return [
        ModelPricingConfig(
            provider=r["provider"],
            model=r["model"],
            input_cost_per_1k=float(r["input_cost_per_1k"]),
            output_cost_per_1k=float(r["output_cost_per_1k"]),
            active=bool(r["active"]),
        )
        for r in rows
    ]


def get_cost_summary(project_id: str | None = None, db_path: str | Path | None = None) -> CostSummary:
    """Aggregate total spend, spend by model, spend by project, and budget alerts."""
    initialize_cost_tables(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT model, project_id, user_id, total_tokens, estimated_cost_usd FROM llm_traces"
        ).fetchall()

    total_spend = sum(float(r["estimated_cost_usd"]) for r in rows)
    spend_by_model: dict[str, float] = {}
    spend_by_project: dict[str, float] = {}
    spend_by_user: dict[str, float] = {}
    tokens_by_model: dict[str, int] = {}

    for r in rows:
        m = str(r["model"])
        p = str(r["project_id"])
        u = str(r["user_id"])
        c = float(r["estimated_cost_usd"])
        t = int(r["total_tokens"])

        spend_by_model[m] = round(spend_by_model.get(m, 0.0) + c, 6)
        spend_by_project[p] = round(spend_by_project.get(p, 0.0) + c, 6)
        spend_by_user[u] = round(spend_by_user.get(u, 0.0) + c, 6)
        tokens_by_model[m] = tokens_by_model.get(m, 0) + t

    budget = get_project_budget(project_id or "global", db_path=path)
    utilization_pct = round((total_spend / max(0.01, budget.monthly_limit_usd)) * 100.0, 2)

    alerts: list[str] = []
    if budget.status == "EXCEEDED":
        alerts.append(f"Budget EXCEEDED: Spend (${total_spend:.2f}) exceeds monthly limit (${budget.monthly_limit_usd:.2f})!")
    elif budget.status == "CRITICAL":
        alerts.append(f"Budget CRITICAL: Spend has reached {utilization_pct:.1f}% of ${budget.monthly_limit_usd:.2f} limit.")
    elif budget.status == "WARNING":
        alerts.append(f"Budget WARNING: Spend has reached {utilization_pct:.1f}% of ${budget.monthly_limit_usd:.2f} limit.")

    return CostSummary(
        total_spend_usd=round(total_spend, 6),
        monthly_budget_usd=budget.monthly_limit_usd,
        budget_utilization_pct=utilization_pct,
        spend_by_model=spend_by_model,
        spend_by_project=spend_by_project,
        spend_by_user=spend_by_user,
        token_usage_by_model=tokens_by_model,
        alerts=alerts,
    )
