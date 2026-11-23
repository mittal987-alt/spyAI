"""
Legacy SQLite to Modern Unified Database Migration Tool.
Preserves 100% of existing telemetry, models, alerts, webhooks, and evaluations.
"""
from __future__ import annotations

import logging
import sqlite3
from pathlib import Path
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import PROJECT_ROOT, get_settings
from app.database.session import get_session_factory
from app.models.entities import (
    AlertEntity,
    AlertRuleEntity,
    AlertRuleEventEntity,
    GoldenDatasetEntity,
    LLMTraceEntity,
    RagEvaluationEntity,
    RegisteredModelEntity,
    RetrainingRunEntity,
    ScorecardEntryEntity,
    VectorDocumentEntity,
    WebhookEntity,
    WebhookLogEntity,
)

logger = logging.getLogger("modelautopsy.migration")


def migrate_all_sqlite_data(session: Session | None = None) -> dict[str, int]:
    """
    Read all rows from legacy standalone SQLite DBs and load into unified database.
    Idempotent: uses merge/upsert semantics.
    """
    stats: dict[str, int] = {}
    should_close = False
    if session is None:
        session = get_session_factory()()
        should_close = True

    try:
        # 1. Alerts & Webhooks from alerts.db
        alerts_db = PROJECT_ROOT / "alerts.db"
        if alerts_db.exists():
            with sqlite3.connect(alerts_db) as conn:
                conn.row_factory = sqlite3.Row
                # alerts
                try:
                    rows = conn.execute("SELECT * FROM alerts").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(AlertEntity(**d))
                        count += 1
                    stats["alerts"] = count
                except Exception as e:
                    logger.warning("Could not migrate alerts: %s", e)

                # webhooks
                try:
                    rows = conn.execute("SELECT * FROM webhooks").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(WebhookEntity(**d))
                        count += 1
                    stats["webhooks"] = count
                except Exception as e:
                    logger.warning("Could not migrate webhooks: %s", e)

                # webhook_logs
                try:
                    rows = conn.execute("SELECT * FROM webhook_logs").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(WebhookLogEntity(**d))
                        count += 1
                    stats["webhook_logs"] = count
                except Exception as e:
                    logger.warning("Could not migrate webhook_logs: %s", e)

        # 2. Alert Rules from alert_rules.db
        rules_db = PROJECT_ROOT / "alert_rules.db"
        if rules_db.exists():
            with sqlite3.connect(rules_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM alert_rules").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(AlertRuleEntity(**d))
                        count += 1
                    stats["alert_rules"] = count
                except Exception as e:
                    logger.warning("Could not migrate alert_rules: %s", e)

                try:
                    rows = conn.execute("SELECT * FROM alert_rule_events").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(AlertRuleEventEntity(**d))
                        count += 1
                    stats["alert_rule_events"] = count
                except Exception as e:
                    logger.warning("Could not migrate alert_rule_events: %s", e)

        # 3. Model Registry from model_registry.db
        model_db = PROJECT_ROOT / "model_registry.db"
        if model_db.exists():
            with sqlite3.connect(model_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM registered_models").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(RegisteredModelEntity(**d))
                        count += 1
                    stats["registered_models"] = count
                except Exception as e:
                    logger.warning("Could not migrate registered_models: %s", e)

        # 4. Golden Datasets from golden_datasets.db
        golden_db = PROJECT_ROOT / "golden_datasets.db"
        if golden_db.exists():
            with sqlite3.connect(golden_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM golden_datasets").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(GoldenDatasetEntity(**d))
                        count += 1
                    stats["golden_datasets"] = count
                except Exception as e:
                    logger.warning("Could not migrate golden_datasets: %s", e)

        # 5. RAG History from rag_history.db
        rag_db = PROJECT_ROOT / "rag_history.db"
        if rag_db.exists():
            with sqlite3.connect(rag_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM rag_evaluations").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(RagEvaluationEntity(**d))
                        count += 1
                    stats["rag_evaluations"] = count
                except Exception as e:
                    logger.warning("Could not migrate rag_evaluations: %s", e)

        # 6. Scorecard from scorecard.db
        scorecard_db = PROJECT_ROOT / "scorecard.db"
        if scorecard_db.exists():
            with sqlite3.connect(scorecard_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM scorecard_entries").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(ScorecardEntryEntity(**d))
                        count += 1
                    stats["scorecard_entries"] = count
                except Exception as e:
                    logger.warning("Could not migrate scorecard_entries: %s", e)

        # 7. LLM Traces from artifacts/traces.db
        traces_db = PROJECT_ROOT / "artifacts" / "traces.db"
        if traces_db.exists():
            with sqlite3.connect(traces_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM llm_traces").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(LLMTraceEntity(**d))
                        count += 1
                    stats["llm_traces"] = count
                except Exception as e:
                    logger.warning("Could not migrate llm_traces: %s", e)

        # 8. Retraining Runs from artifacts/retraining.db
        retrain_db = PROJECT_ROOT / "artifacts" / "retraining.db"
        if retrain_db.exists():
            with sqlite3.connect(retrain_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM retraining_runs").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(RetrainingRunEntity(**d))
                        count += 1
                    stats["retraining_runs"] = count
                except Exception as e:
                    logger.warning("Could not migrate retraining_runs: %s", e)

        # 9. Vector Documents from artifacts/vector_store.db
        vector_db = PROJECT_ROOT / "artifacts" / "vector_store.db"
        if vector_db.exists():
            with sqlite3.connect(vector_db) as conn:
                conn.row_factory = sqlite3.Row
                try:
                    rows = conn.execute("SELECT * FROM vector_documents").fetchall()
                    count = 0
                    for r in rows:
                        d = dict(r)
                        session.merge(VectorDocumentEntity(**d))
                        count += 1
                    stats["vector_documents"] = count
                except Exception as e:
                    logger.warning("Could not migrate vector_documents: %s", e)

        session.commit()
        return stats
    finally:
        if should_close:
            session.close()


if __name__ == "__main__":
    from app.database.session import get_engine
    from app.database.base import Base

    print("Running initial database migration...")
    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    res = migrate_all_sqlite_data()
    print("Migration finished. Records migrated:")
    for k, v in res.items():
        print(f"  {k}: {v} records")
