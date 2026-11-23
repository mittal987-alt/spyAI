"""
Alert and Webhook Repository Implementation.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import delete, desc, func, select
from sqlalchemy.orm import Session

from app.models.entities import AlertEntity, WebhookEntity, WebhookLogEntity
from app.repositories.base import BaseRepository


class AlertRepository(BaseRepository[AlertEntity]):
    def __init__(self, session: Session):
        super().__init__(AlertEntity, session)

    def list_alerts(
        self,
        limit: int = 50,
        offset: int = 0,
        severity: str | None = None,
        experiment: str | None = None,
    ) -> Sequence[AlertEntity]:
        stmt = select(AlertEntity)
        if severity:
            stmt = stmt.where(AlertEntity.severity == severity.upper())
        if experiment:
            stmt = stmt.where(AlertEntity.experiment == experiment)
        stmt = stmt.order_by(desc(AlertEntity.created_at)).limit(limit).offset(offset)
        return self.session.scalars(stmt).all()

    def get_summary(self) -> dict[str, Any]:
        total = self.count()
        stmt = (
            select(AlertEntity.severity, func.count(AlertEntity.alert_id))
            .group_by(AlertEntity.severity)
        )
        counts = dict(self.session.execute(stmt).all())
        return {
            "total_alerts": total,
            "critical_count": counts.get("CRITICAL", 0),
            "high_count": counts.get("HIGH", 0),
            "warning_count": counts.get("WARNING", 0),
            "info_count": counts.get("INFO", 0),
        }

    def clear_all(self) -> int:
        count = self.count()
        self.session.execute(delete(AlertEntity))
        self.session.flush()
        return count


class WebhookRepository(BaseRepository[WebhookEntity]):
    def __init__(self, session: Session):
        super().__init__(WebhookEntity, session)

    def list_active(self) -> Sequence[WebhookEntity]:
        stmt = select(WebhookEntity).where(WebhookEntity.is_enabled == 1)
        return self.session.scalars(stmt).all()

    def log_dispatch(
        self,
        log_id: str,
        webhook_id: str,
        webhook_name: str,
        status_code: int,
        success: bool,
        message: str = "",
        severity: str = "INFO",
    ) -> WebhookLogEntity:
        log_entry = WebhookLogEntity(
            log_id=log_id,
            webhook_id=webhook_id,
            webhook_name=webhook_name,
            status_code=status_code,
            success=1 if success else 0,
            message=message,
            severity=severity,
            created_at=datetime.now(timezone.utc).isoformat(),
        )
        self.session.add(log_entry)
        self.session.flush()
        return log_entry
