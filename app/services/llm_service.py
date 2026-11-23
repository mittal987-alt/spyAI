"""
app/services/llm_service.py
Unified LLM generation service with trace persistence.
"""
from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.orm import Session

from app.repositories.trace_repo import LLMTraceRepository

logger = logging.getLogger(__name__)


class LLMService:
    """
    Wraps LLM provider calls and persists traces via LLMTraceRepository.
    Does NOT call OpenAI directly — delegates to app.models.llm_provider.
    """

    def __init__(self, db: Session) -> None:
        self._trace_repo = LLMTraceRepository(db)

    def record_trace(
        self,
        *,
        provider: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        cost_usd: float | None = None,
        status: str = "success",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        """Persist an LLM call trace and return its DB id."""
        trace = self._trace_repo.create(
            {
                "provider": provider,
                "model": model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
                "latency_ms": latency_ms,
                "cost_usd": cost_usd,
                "status": status,
                "metadata_json": metadata or {},
                "created_at": datetime.now(UTC),
            }
        )
        logger.debug(
            "Trace recorded: provider=%s model=%s tokens=%d latency=%.1fms",
            provider,
            model,
            prompt_tokens + completion_tokens,
            latency_ms,
        )
        return trace.id

    def get_stats(self) -> dict[str, Any]:
        return self._trace_repo.get_aggregated_stats()

    def list_traces(
        self,
        *,
        limit: int = 50,
        offset: int = 0,
        provider: str | None = None,
        model: str | None = None,
    ) -> list[Any]:
        return self._trace_repo.list_traces(
            limit=limit, offset=offset, provider=provider, model=model
        )
