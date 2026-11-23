"""Initial enterprise unified schema for ModelAutopsy AI.

Revision ID: 001_initial_schema
Revises:
Create Date: 2026-11-18 14:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "001_initial_schema"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # 1. Alerts
    op.create_table(
        "alerts",
        sa.Column("alert_id", sa.String(64), primary_key=True),
        sa.Column("experiment", sa.String(128), index=True, default=""),
        sa.Column("run_id", sa.String(128), default=""),
        sa.Column("feature", sa.String(128), default=""),
        sa.Column("severity", sa.String(32), index=True, default="INFO"),
        sa.Column("title", sa.String(256), default=""),
        sa.Column("message", sa.Text(), default=""),
        sa.Column("effect_size", sa.Float(), default=0.0),
        sa.Column("adjusted_p_value", sa.Float(), default=1.0),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
        sa.Column("details_json", sa.Text(), default="{}"),
    )
    op.create_index("ix_alerts_severity_created", "alerts", ["severity", "created_at"])

    # 2. Webhooks
    op.create_table(
        "webhooks",
        sa.Column("webhook_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("url", sa.String(512), nullable=False),
        sa.Column("service_type", sa.String(32), default="slack"),
        sa.Column("min_severity", sa.String(32), default="WARNING"),
        sa.Column("is_enabled", sa.Integer(), default=1),
        sa.Column("created_at", sa.String(64), nullable=False),
    )

    # 3. Webhook Logs
    op.create_table(
        "webhook_logs",
        sa.Column("log_id", sa.String(64), primary_key=True),
        sa.Column("webhook_id", sa.String(64), sa.ForeignKey("webhooks.webhook_id", ondelete="CASCADE"), index=True),
        sa.Column("webhook_name", sa.String(128), default=""),
        sa.Column("event_type", sa.String(64), default="ALERT"),
        sa.Column("severity", sa.String(32), default="INFO"),
        sa.Column("status_code", sa.Integer(), default=0),
        sa.Column("success", sa.Integer(), default=1),
        sa.Column("message", sa.Text(), default=""),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
    )

    # 4. Alert Rules
    op.create_table(
        "alert_rules",
        sa.Column("rule_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), default=""),
        sa.Column("logic", sa.String(16), default="ALL"),
        sa.Column("conditions", sa.Text(), default="[]"),
        sa.Column("severity", sa.String(32), default="WARNING"),
        sa.Column("is_enabled", sa.Integer(), default=1),
        sa.Column("fire_count", sa.Integer(), default=0),
        sa.Column("created_at", sa.String(64), nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
    )

    # 5. Alert Rule Events
    op.create_table(
        "alert_rule_events",
        sa.Column("event_id", sa.String(64), primary_key=True),
        sa.Column("rule_id", sa.String(64), sa.ForeignKey("alert_rules.rule_id", ondelete="CASCADE"), index=True),
        sa.Column("rule_name", sa.String(128), default=""),
        sa.Column("matched_at", sa.String(64), index=True, nullable=False),
        sa.Column("event_type", sa.String(64), default="RULE_TRIGGERED"),
        sa.Column("payload_json", sa.Text(), default="{}"),
    )

    # 6. Registered Models
    op.create_table(
        "registered_models",
        sa.Column("model_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(128), index=True, nullable=False),
        sa.Column("version", sa.String(64), index=True, nullable=False),
        sa.Column("stage", sa.String(32), index=True, default="Development"),
        sa.Column("framework", sa.String(64), default="PyTorch"),
        sa.Column("description", sa.Text(), default=""),
        sa.Column("artifact_uri", sa.String(512), default=""),
        sa.Column("metrics_json", sa.Text(), default="{}"),
        sa.Column("parameters_json", sa.Text(), default="{}"),
        sa.Column("tags_json", sa.Text(), default="[]"),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
        sa.Column("updated_at", sa.String(64), nullable=False),
    )
    op.create_index("ix_model_name_version", "registered_models", ["name", "version"], unique=True)

    # 7. Golden Datasets
    op.create_table(
        "golden_datasets",
        sa.Column("dataset_id", sa.String(64), primary_key=True),
        sa.Column("name", sa.String(128), nullable=False),
        sa.Column("description", sa.Text(), default=""),
        sa.Column("case_count", sa.Integer(), default=0),
        sa.Column("cases_json", sa.Text(), default="[]"),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
    )

    # 8. RAG Evaluations
    op.create_table(
        "rag_evaluations",
        sa.Column("run_id", sa.String(64), primary_key=True),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
        sa.Column("query", sa.Text(), default=""),
        sa.Column("report_json", sa.Text(), default="{}"),
    )

    # 9. Scorecard Entries
    op.create_table(
        "scorecard_entries",
        sa.Column("entry_id", sa.String(64), primary_key=True),
        sa.Column("model_name", sa.String(128), default=""),
        sa.Column("model_version", sa.String(64), default=""),
        sa.Column("source", sa.String(64), default="offline_eval"),
        sa.Column("composite_score", sa.Float(), default=0.0),
        sa.Column("metrics_json", sa.Text(), default="{}"),
        sa.Column("notes", sa.Text(), default=""),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
    )

    # 10. LLM Traces
    op.create_table(
        "llm_traces",
        sa.Column("trace_id", sa.String(64), primary_key=True),
        sa.Column("request_id", sa.String(64), index=True, default=""),
        sa.Column("provider", sa.String(64), index=True, default="unknown"),
        sa.Column("model", sa.String(128), index=True, default="unknown"),
        sa.Column("prompt", sa.Text(), default=""),
        sa.Column("prompt_tokens", sa.Integer(), default=0),
        sa.Column("completion_tokens", sa.Integer(), default=0),
        sa.Column("total_tokens", sa.Integer(), default=0),
        sa.Column("latency_ms", sa.Float(), default=0.0),
        sa.Column("estimated_cost_usd", sa.Float(), default=0.0),
        sa.Column("spans", sa.Text(), default="[]"),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
        sa.Column("success", sa.Integer(), default=1),
        sa.Column("error", sa.Text(), default=""),
    )

    # 11. Retraining Runs
    op.create_table(
        "retraining_runs",
        sa.Column("run_id", sa.String(64), primary_key=True),
        sa.Column("triggered_at", sa.String(64), index=True, nullable=False),
        sa.Column("reason", sa.Text(), default=""),
        sa.Column("status", sa.String(32), default="QUEUED"),
        sa.Column("metrics_snapshot", sa.Text(), default="{}"),
        sa.Column("candidate_model_id", sa.String(128), default=""),
        sa.Column("completion_time", sa.String(64), default=""),
        sa.Column("notes", sa.Text(), default=""),
    )

    # 12. Vector Documents
    op.create_table(
        "vector_documents",
        sa.Column("doc_id", sa.String(64), primary_key=True),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.Text(), default="{}"),
        sa.Column("vector_json", sa.Text(), default="[]"),
        sa.Column("created_at", sa.String(64), index=True, nullable=False),
    )


def downgrade() -> None:
    op.drop_table("vector_documents")
    op.drop_table("retraining_runs")
    op.drop_table("llm_traces")
    op.drop_table("scorecard_entries")
    op.drop_table("rag_evaluations")
    op.drop_table("golden_datasets")
    op.drop_table("registered_models")
    op.drop_table("alert_rule_events")
    op.drop_table("alert_rules")
    op.drop_table("webhook_logs")
    op.drop_table("webhooks")
    op.drop_table("alerts")
