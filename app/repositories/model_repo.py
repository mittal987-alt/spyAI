"""
Model Registry Repository Implementation.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models.entities import RegisteredModelEntity
from app.repositories.base import BaseRepository


class ModelRepository(BaseRepository[RegisteredModelEntity]):
    def __init__(self, session: Session):
        super().__init__(RegisteredModelEntity, session)

    def list_models(self, limit: int = 50, stage: str | None = None) -> Sequence[RegisteredModelEntity]:
        stmt = select(RegisteredModelEntity)
        if stage:
            stmt = stmt.where(RegisteredModelEntity.stage == stage)
        stmt = stmt.order_by(desc(RegisteredModelEntity.created_at)).limit(limit)
        return self.session.scalars(stmt).all()

    def get_by_name_and_version(self, name: str, version: str) -> RegisteredModelEntity | None:
        stmt = select(RegisteredModelEntity).where(
            RegisteredModelEntity.name == name,
            RegisteredModelEntity.version == version,
        )
        return self.session.scalars(stmt).first()

    def promote_stage(self, model_id: str, new_stage: str) -> RegisteredModelEntity | None:
        model = self.get_by_id(model_id)
        if model is None:
            return None
        model.stage = new_stage
        model.updated_at = datetime.now(timezone.utc).isoformat()
        self.session.flush()
        return model
