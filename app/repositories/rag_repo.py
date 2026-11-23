"""
RAG History and Golden Dataset Repository Implementation.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models.entities import GoldenDatasetEntity, RagEvaluationEntity, ScorecardEntryEntity
from app.repositories.base import BaseRepository


class RAGRepository(BaseRepository[RagEvaluationEntity]):
    def __init__(self, session: Session):
        super().__init__(RagEvaluationEntity, session)

    def list_history(self, limit: int = 50) -> Sequence[RagEvaluationEntity]:
        stmt = select(RagEvaluationEntity).order_by(desc(RagEvaluationEntity.created_at)).limit(limit)
        return self.session.scalars(stmt).all()

    def save_evaluation(self, run_id: str, query: str, report: dict[str, Any]) -> RagEvaluationEntity:
        entity = RagEvaluationEntity(
            run_id=run_id,
            query=query,
            report_json=json.dumps(report),
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.session.add(entity)
        self.session.flush()
        return entity


class GoldenDatasetRepository(BaseRepository[GoldenDatasetEntity]):
    def __init__(self, session: Session):
        super().__init__(GoldenDatasetEntity, session)

    def list_datasets(self, limit: int = 50) -> Sequence[GoldenDatasetEntity]:
        stmt = select(GoldenDatasetEntity).order_by(desc(GoldenDatasetEntity.created_at)).limit(limit)
        return self.session.scalars(stmt).all()


class ScorecardRepository(BaseRepository[ScorecardEntryEntity]):
    def __init__(self, session: Session):
        super().__init__(ScorecardEntryEntity, session)

    def list_entries(self, limit: int = 50) -> Sequence[ScorecardEntryEntity]:
        stmt = select(ScorecardEntryEntity).order_by(desc(ScorecardEntryEntity.created_at)).limit(limit)
        return self.session.scalars(stmt).all()
