"""
Generic SQLAlchemy 2.x Repository Base Class.
"""
from __future__ import annotations

from typing import Any, Generic, Sequence, TypeVar

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.database.base import Base

ModelType = TypeVar("ModelType", bound=Base)


class BaseRepository(Generic[ModelType]):
    """Generic repository providing standardized CRUD operations."""

    def __init__(self, model_cls: type[ModelType], session: Session):
        self.model_cls = model_cls
        self.session = session

    def get_by_id(self, ident: Any) -> ModelType | None:
        return self.session.get(self.model_cls, ident)

    def list(self, limit: int = 100, offset: int = 0) -> Sequence[ModelType]:
        stmt = select(self.model_cls).limit(limit).offset(offset)
        return self.session.scalars(stmt).all()

    def count(self) -> int:
        stmt = select(func.count()).select_from(self.model_cls)
        return self.session.scalar(stmt) or 0

    def create(self, entity: ModelType) -> ModelType:
        self.session.add(entity)
        self.session.flush()
        return entity

    def update(self, entity: ModelType) -> ModelType:
        merged = self.session.merge(entity)
        self.session.flush()
        return merged

    def delete(self, ident: Any) -> bool:
        entity = self.get_by_id(ident)
        if entity is None:
            return False
        self.session.delete(entity)
        self.session.flush()
        return True
