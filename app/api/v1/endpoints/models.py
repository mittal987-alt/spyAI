"""
app/api/v1/endpoints/models.py
Model registry endpoints — wraps ModelRepository + existing logic.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import DbSession
from app.repositories.model_repo import ModelRepository
from app.schemas.models import RegisterModelRequest, PromoteStageRequest

router = APIRouter(prefix="/models", tags=["models"])


def _repo(db: DbSession) -> ModelRepository:
    return ModelRepository(db)


@router.get("", summary="List registered models")
async def list_models(
    db: DbSession,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> dict[str, Any]:
    repo = _repo(db)
    models = repo.list_models(limit=limit, offset=offset)
    return {
        "models": [
            {
                "id": m.id,
                "name": m.name,
                "version": m.version,
                "stage": m.stage,
                "framework": m.framework,
                "accuracy": m.accuracy,
                "registered_at": m.registered_at.isoformat() if m.registered_at else None,
                "tags": m.tags,
            }
            for m in models
        ],
        "total": repo.count(),
    }


@router.post("", summary="Register a model", status_code=201)
async def register_model(
    payload: RegisterModelRequest,
    db: DbSession,
) -> dict[str, Any]:
    repo = _repo(db)
    existing = repo.get_by_name_and_version(payload.name, payload.version)
    if existing:
        raise HTTPException(
            status_code=409,
            detail=f"Model '{payload.name}' v{payload.version} is already registered.",
        )
    model = repo.create(
        {
            "name": payload.name,
            "version": payload.version,
            "stage": payload.stage,
            "framework": payload.framework,
            "accuracy": payload.accuracy,
            "tags": payload.tags,
            "metadata_json": payload.metadata,
        }
    )
    return {"id": model.id, "message": "Model registered successfully."}


@router.post("/{model_id}/promote", summary="Promote model stage")
async def promote_model(
    model_id: int,
    payload: PromoteStageRequest,
    db: DbSession,
) -> dict[str, Any]:
    repo = _repo(db)
    model = repo.get_by_id(model_id)
    if not model:
        raise HTTPException(status_code=404, detail="Model not found.")
    updated = repo.promote_stage(model_id, payload.stage)
    return {
        "id": updated.id,
        "name": updated.name,
        "stage": updated.stage,
        "message": f"Model promoted to '{payload.stage}'.",
    }
