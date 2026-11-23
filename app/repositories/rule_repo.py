"""
Smart Alert Rules Repository Implementation.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import desc, select
from sqlalchemy.orm import Session

from app.models.entities import AlertRuleEntity, AlertRuleEventEntity
from app.repositories.base import BaseRepository


class RuleRepository(BaseRepository[AlertRuleEntity]):
    def __init__(self, session: Session):
        super().__init__(AlertRuleEntity, session)

    def list_rules(self, is_enabled: bool | None = None) -> Sequence[AlertRuleEntity]:
        stmt = select(AlertRuleEntity)
        if is_enabled is not None:
            stmt = stmt.where(AlertRuleEntity.is_enabled == (1 if is_enabled else 0))
        stmt = stmt.order_by(desc(AlertRuleEntity.created_at))
        return self.session.scalars(stmt).all()

    def log_event(
        self,
        event_id: str,
        rule_id: str,
        rule_name: str,
        event_type: str = "RULE_TRIGGERED",
        payload: dict[str, Any] | None = None,
    ) -> AlertRuleEventEntity:
        event = AlertRuleEventEntity(
            event_id=event_id,
            rule_id=rule_id,
            rule_name=rule_name,
            event_type=event_type,
            payload_json=json.dumps(payload or {}),
            matched_at=datetime.now(timezone.utc).isoformat(),
        )
        self.session.add(event)
        self.session.flush()
        return event

    def list_events(self, limit: int = 50) -> Sequence[AlertRuleEventEntity]:
        stmt = select(AlertRuleEventEntity).order_by(desc(AlertRuleEventEntity.matched_at)).limit(limit)
        return self.session.scalars(stmt).all()
