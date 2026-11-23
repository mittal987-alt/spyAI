"""
LLM Trace & Telemetry Repository Implementation.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, func, select
from sqlalchemy.orm import Session

from app.models.entities import LLMTraceEntity
from app.repositories.base import BaseRepository


class LLMTraceRepository(BaseRepository[LLMTraceEntity]):
    def __init__(self, session: Session):
        super().__init__(LLMTraceEntity, session)

    def list_traces(self, limit: int = 50, provider: str | None = None) -> Sequence[LLMTraceEntity]:
        stmt = select(LLMTraceEntity)
        if provider:
            stmt = stmt.where(LLMTraceEntity.provider == provider)
        stmt = stmt.order_by(desc(LLMTraceEntity.created_at)).limit(limit)
        return self.session.scalars(stmt).all()

    def get_aggregated_stats(self) -> dict[str, Any]:
        total_calls = self.count()
        if total_calls == 0:
            return {
                "total_calls": 0,
                "total_tokens": 0,
                "total_cost_usd": 0.0,
                "avg_latency_ms": 0.0,
                "min_latency_ms": 0.0,
                "max_latency_ms": 0.0,
                "success_rate": 100.0,
                "by_provider": [],
            }

        stmt = select(
            func.sum(LLMTraceEntity.total_tokens),
            func.sum(LLMTraceEntity.estimated_cost_usd),
            func.avg(LLMTraceEntity.latency_ms),
            func.min(LLMTraceEntity.latency_ms),
            func.max(LLMTraceEntity.latency_ms),
            func.sum(LLMTraceEntity.success),
        )
        row = self.session.execute(stmt).fetchone()

        provider_stmt = select(
            LLMTraceEntity.provider,
            func.count(LLMTraceEntity.trace_id),
            func.sum(LLMTraceEntity.estimated_cost_usd),
        ).group_by(LLMTraceEntity.provider)
        by_provider_rows = self.session.execute(provider_stmt).all()

        total_tokens = row[0] or 0
        total_cost = round(row[1] or 0.0, 6)
        avg_latency = round(row[2] or 0.0, 2)
        min_latency = round(row[3] or 0.0, 2)
        max_latency = round(row[4] or 0.0, 2)
        successes = row[5] or 0
        success_rate = round((successes / total_calls) * 100, 1)

        by_provider = [
            {"provider": r[0], "calls": r[1], "total_cost_usd": round(r[2] or 0.0, 6)}
            for r in by_provider_rows
        ]

        return {
            "total_calls": total_calls,
            "total_tokens": total_tokens,
            "total_cost_usd": total_cost,
            "avg_latency_ms": avg_latency,
            "min_latency_ms": min_latency,
            "max_latency_ms": max_latency,
            "success_rate": success_rate,
            "by_provider": by_provider,
        }
