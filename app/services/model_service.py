"""
app/services/model_service.py
Business logic for model registry operations.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.orm import Session

from app.repositories.model_repo import ModelRepository

logger = logging.getLogger(__name__)

_VALID_STAGES = {"staging", "production", "archived", "development"}


class ModelService:
    """Validates and coordinates model registration and promotion."""

    def __init__(self, db: Session) -> None:
        self._repo = ModelRepository(db)

    def register(
        self,
        *,
        name: str,
        version: str,
        stage: str = "staging",
        framework: str | None = None,
        accuracy: float | None = None,
        tags: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if stage not in _VALID_STAGES:
            raise ValueError(
                f"Invalid stage '{stage}'. Must be one of: {sorted(_VALID_STAGES)}"
            )
        existing = self._repo.get_by_name_and_version(name, version)
        if existing:
            raise ValueError(f"Model '{name}' v{version} already registered.")

        model = self._repo.create(
            {
                "name": name,
                "version": version,
                "stage": stage,
                "framework": framework,
                "accuracy": accuracy,
                "tags": tags or {},
                "metadata_json": metadata or {},
            }
        )
        logger.info("Model registered: %s v%s stage=%s", name, version, stage)
        return {"id": model.id, "name": name, "version": version, "stage": stage}

    def promote(self, model_id: int, target_stage: str) -> dict[str, Any]:
        if target_stage not in _VALID_STAGES:
            raise ValueError(
                f"Invalid stage '{target_stage}'. Must be one of: {sorted(_VALID_STAGES)}"
            )
        model = self._repo.get_by_id(model_id)
        if not model:
            raise LookupError(f"Model id={model_id} not found.")
        updated = self._repo.promote_stage(model_id, target_stage)
        logger.info(
            "Model promoted: %s v%s %s -> %s",
            updated.name,
            updated.version,
            model.stage,
            target_stage,
        )
        return {"id": updated.id, "stage": updated.stage}

    def list_models(self, *, limit: int = 50, offset: int = 0) -> list[Any]:
        return self._repo.list_models(limit=limit, offset=offset)
