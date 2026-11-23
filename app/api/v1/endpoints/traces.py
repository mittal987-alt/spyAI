"""
app/api/v1/endpoints/traces.py
LLM trace endpoints — read-only views over LLMTraceRepository.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Query

from app.api.deps import DbSession
from app.repositories.trace_repo import LLMTraceRepository

router = APIRouter(prefix="/traces", tags=["llm-traces"])


def _repo(db: DbSession) -> LLMTraceRepository:
    return LLMTraceRepository(db)


@router.get("", summary="List LLM traces")
async def list_traces(
    db: DbSession,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    provider: str | None = Query(None),
    model: str | None = Query(None),
) -> dict[str, Any]:
    repo = _repo(db)
    traces = repo.list_traces(limit=limit, offset=offset, provider=provider, model=model)
    return {
        "traces": [
            {
                "id": t.id,
                "provider": t.provider,
                "model": t.model,
                "prompt_tokens": t.prompt_tokens,
                "completion_tokens": t.completion_tokens,
                "total_tokens": t.total_tokens,
                "latency_ms": t.latency_ms,
                "cost_usd": t.cost_usd,
                "status": t.status,
                "created_at": t.created_at.isoformat() if t.created_at else None,
            }
            for t in traces
        ],
        "total": repo.count(),
    }


@router.get("/stats", summary="Aggregated LLM usage statistics")
async def get_trace_stats(db: DbSession) -> dict[str, Any]:
    repo = _repo(db)
    return repo.get_aggregated_stats()
