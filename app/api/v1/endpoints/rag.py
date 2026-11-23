"""
app/api/v1/endpoints/rag.py
RAG / golden-dataset / scorecard / LLM-judge endpoints.
Wraps RAGRepository, GoldenDatasetRepository, ScorecardRepository.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import DbSession
from app.repositories.rag_repo import (
    GoldenDatasetRepository,
    RAGRepository,
    ScorecardRepository,
)
from app.schemas.rag import GoldenDatasetSaveRequest, RAGEvaluationRequest

router = APIRouter(prefix="/rag", tags=["rag"])


@router.get("/history", summary="RAG evaluation history")
async def rag_history(
    db: DbSession,
    limit: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    repo = RAGRepository(db)
    evals = repo.list(limit=limit)
    return {
        "evaluations": [
            {
                "id": e.id,
                "question": e.question,
                "answer": e.answer,
                "context": e.context,
                "faithfulness": e.faithfulness,
                "relevancy": e.relevancy,
                "created_at": e.created_at.isoformat() if e.created_at else None,
            }
            for e in evals
        ],
        "total": repo.count(),
    }


@router.get("/datasets", summary="List golden datasets")
async def list_datasets(
    db: DbSession,
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    repo = GoldenDatasetRepository(db)
    datasets = repo.list(limit=limit)
    return {
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "description": d.description,
                "row_count": d.row_count,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in datasets
        ]
    }


@router.post("/datasets", summary="Save a golden dataset", status_code=201)
async def save_dataset(
    payload: GoldenDatasetSaveRequest,
    db: DbSession,
) -> dict[str, Any]:
    repo = GoldenDatasetRepository(db)
    dataset = repo.create(
        {
            "name": payload.name,
            "description": payload.description,
            "data_json": payload.data,
            "row_count": len(payload.data) if payload.data else 0,
        }
    )
    return {"id": dataset.id, "message": "Dataset saved."}


@router.get("/scorecard", summary="Scorecard entries")
async def get_scorecard(
    db: DbSession,
    limit: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    repo = ScorecardRepository(db)
    entries = repo.list(limit=limit)
    return {
        "entries": [
            {
                "id": e.id,
                "model_name": e.model_name,
                "metric_name": e.metric_name,
                "metric_value": e.metric_value,
                "recorded_at": e.recorded_at.isoformat() if e.recorded_at else None,
            }
            for e in entries
        ],
        "total": repo.count(),
    }
