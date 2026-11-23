"""
SQLAlchemy 2.x Declarative Database Entities.
Maps the complete diagnostic, RAG, alert, and telemetry domain to relational tables.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


# ---------------------------------------------------------------------------
# Monitoring & Alert Entities
# ---------------------------------------------------------------------------
class AlertEntity(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment: Mapped[str] = mapped_column(String(128), index=True, default="")
    run_id: Mapped[str] = mapped_column(String(128), default="")
    feature: Mapped[str] = mapped_column(String(128), default="")
    severity: Mapped[str] = mapped_column(String(32), index=True, default="INFO")
    title: Mapped[str] = mapped_column(String(256), default="")
    message: Mapped[str] = mapped_column(Text, default="")
    effect_size: Mapped[float] = mapped_column(Float, default=0.0)
    adjusted_p_value: Mapped[float] = mapped_column(Float, default=1.0)
    created_at: Mapped[str] = mapped_column(
        String(64),
        index=True,
        default=lambda: datetime.now(timezone.utc).isoformat(),
    )
    details_json: Mapped[str] = mapped_column(Text, default="{}")

    __table_args__ = (
        Index("ix_alerts_severity_created", "severity", "created_at"),
    )


class WebhookEntity(Base):
    __tablename__ = "webhooks"

    webhook_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    url: Mapped[str] = mapped_column(String(512), nullable=False)
    service_type: Mapped[str] = mapped_column(String(32), default="slack")  # slack, discord, generic
    min_severity: Mapped[str] = mapped_column(String(32), default="WARNING")
    is_enabled: Mapped[int] = mapped_column(Integer, default=1)
    created_at: Mapped[str] = mapped_column(
        String(64), default=lambda: datetime.now(timezone.utc).isoformat()
    )

    logs: Mapped[list[WebhookLogEntity]] = relationship(
        "WebhookLogEntity", back_populates="webhook", cascade="all, delete-orphan"
    )


class WebhookLogEntity(Base):
    __tablename__ = "webhook_logs"

    log_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    webhook_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("webhooks.webhook_id", ondelete="CASCADE"), index=True
    )
    webhook_name: Mapped[str] = mapped_column(String(128), default="")
    event_type: Mapped[str] = mapped_column(String(64), default="ALERT")
    severity: Mapped[str] = mapped_column(String(32), default="INFO")
    status_code: Mapped[int] = mapped_column(Integer, default=0)
    success: Mapped[int] = mapped_column(Integer, default=1)
    message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )

    webhook: Mapped[WebhookEntity] = relationship("WebhookEntity", back_populates="logs")


class AlertRuleEntity(Base):
    __tablename__ = "alert_rules"

    rule_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    logic: Mapped[str] = mapped_column(String(16), default="ALL")  # ALL (AND) or ANY (OR)
    conditions: Mapped[str] = mapped_column(Text, default="[]")  # JSON list
    severity: Mapped[str] = mapped_column(String(32), default="WARNING")
    is_enabled: Mapped[int] = mapped_column(Integer, default=1)
    fire_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[str] = mapped_column(
        String(64), default=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: Mapped[str] = mapped_column(
        String(64), default=lambda: datetime.now(timezone.utc).isoformat()
    )

    events: Mapped[list[AlertRuleEventEntity]] = relationship(
        "AlertRuleEventEntity", back_populates="rule", cascade="all, delete-orphan"
    )


class AlertRuleEventEntity(Base):
    __tablename__ = "alert_rule_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    rule_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("alert_rules.rule_id", ondelete="CASCADE"), index=True
    )
    rule_name: Mapped[str] = mapped_column(String(128), default="")
    matched_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )
    event_type: Mapped[str] = mapped_column(String(64), default="RULE_TRIGGERED")
    payload_json: Mapped[str] = mapped_column(Text, default="{}")

    rule: Mapped[AlertRuleEntity] = relationship("AlertRuleEntity", back_populates="events")


# ---------------------------------------------------------------------------
# Model Registry Entities
# ---------------------------------------------------------------------------
class RegisteredModelEntity(Base):
    __tablename__ = "registered_models"

    model_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), index=True, nullable=False)
    version: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    stage: Mapped[str] = mapped_column(String(32), index=True, default="Development")  # Development, Staging, Production, Archived
    framework: Mapped[str] = mapped_column(String(64), default="PyTorch")
    description: Mapped[str] = mapped_column(Text, default="")
    artifact_uri: Mapped[str] = mapped_column(String(512), default="")
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    parameters_json: Mapped[str] = mapped_column(Text, default="{}")
    tags_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )
    updated_at: Mapped[str] = mapped_column(
        String(64), default=lambda: datetime.now(timezone.utc).isoformat()
    )

    __table_args__ = (
        Index("ix_model_name_version", "name", "version", unique=True),
    )


# ---------------------------------------------------------------------------
# RAG, Golden Datasets & Scorecard
# ---------------------------------------------------------------------------
class GoldenDatasetEntity(Base):
    __tablename__ = "golden_datasets"

    dataset_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    case_count: Mapped[int] = mapped_column(Integer, default=0)
    cases_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )


class RagEvaluationEntity(Base):
    __tablename__ = "rag_evaluations"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )
    query: Mapped[str] = mapped_column(Text, default="")
    report_json: Mapped[str] = mapped_column(Text, default="{}")


class ScorecardEntryEntity(Base):
    __tablename__ = "scorecard_entries"

    entry_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_name: Mapped[str] = mapped_column(String(128), default="")
    model_version: Mapped[str] = mapped_column(String(64), default="")
    source: Mapped[str] = mapped_column(String(64), default="offline_eval")
    composite_score: Mapped[float] = mapped_column(Float, default=0.0)
    metrics_json: Mapped[str] = mapped_column(Text, default="{}")
    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )


# ---------------------------------------------------------------------------
# LLM Telemetry & Traces
# ---------------------------------------------------------------------------
class LLMTraceEntity(Base):
    __tablename__ = "llm_traces"

    trace_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    request_id: Mapped[str] = mapped_column(String(64), index=True, default="")
    provider: Mapped[str] = mapped_column(String(64), index=True, default="unknown")
    model: Mapped[str] = mapped_column(String(128), index=True, default="unknown")
    prompt: Mapped[str] = mapped_column(Text, default="")
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    total_tokens: Mapped[int] = mapped_column(Integer, default=0)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    spans: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )
    success: Mapped[int] = mapped_column(Integer, default=1)
    error: Mapped[str] = mapped_column(Text, default="")


# ---------------------------------------------------------------------------
# Autonomous Retraining & Vector Documents
# ---------------------------------------------------------------------------
class RetrainingRunEntity(Base):
    __tablename__ = "retraining_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    triggered_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )
    reason: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(32), default="QUEUED")  # QUEUED, RUNNING, COMPLETED, FAILED
    metrics_snapshot: Mapped[str] = mapped_column(Text, default="{}")
    candidate_model_id: Mapped[str] = mapped_column(String(128), default="")
    completion_time: Mapped[str] = mapped_column(String(64), default="")
    notes: Mapped[str] = mapped_column(Text, default="")


class VectorDocumentEntity(Base):
    __tablename__ = "vector_documents"

    doc_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    metadata_json: Mapped[str] = mapped_column(Text, default="{}")
    vector_json: Mapped[str] = mapped_column(Text, default="[]")
    created_at: Mapped[str] = mapped_column(
        String(64), index=True, default=lambda: datetime.now(timezone.utc).isoformat()
    )
