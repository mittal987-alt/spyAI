"""
app/services/alert_service.py
Business logic for alert management.
Deduplication, severity classification, and dispatch coordination.
"""
from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy.orm import Session

from app.repositories.alert_repo import AlertRepository

logger = logging.getLogger(__name__)

# Dedup window: suppress identical alerts within this window
_DEDUP_WINDOW_MINUTES = 10


def _alert_fingerprint(model_name: str, metric: str, severity: str) -> str:
    """Stable fingerprint for deduplication purposes."""
    raw = f"{model_name}:{metric}:{severity}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]


def classify_severity(value: float, threshold: float) -> str:
    """Classify alert severity based on deviation from threshold."""
    if threshold == 0:
        return "HIGH"
    ratio = abs(value - threshold) / abs(threshold)
    if ratio >= 0.5:
        return "HIGH"
    if ratio >= 0.2:
        return "MEDIUM"
    return "LOW"


class AlertService:
    """
    Encapsulates alert business logic.
    Uses AlertRepository for persistence; does NOT contain SQL.
    """

    def __init__(self, db: Session) -> None:
        self._repo = AlertRepository(db)

    def trigger_alert(
        self,
        *,
        model_name: str,
        metric: str,
        value: float,
        threshold: float,
        message: str,
        severity: str | None = None,
    ) -> dict[str, Any]:
        """
        Persist a new alert if not deduplicated within the dedup window.
        Returns the created alert dict or a 'deduplicated' notice.
        """
        if severity is None:
            severity = classify_severity(value, threshold)

        # Check for recent identical alert
        recent = self._repo.list_alerts(limit=1, severity=severity)
        for a in recent:
            if (
                a.model_name == model_name
                and a.metric == metric
                and a.triggered_at
                and datetime.now(UTC) - a.triggered_at.replace(tzinfo=UTC)
                < timedelta(minutes=_DEDUP_WINDOW_MINUTES)
            ):
                logger.debug(
                    "Deduplicating alert for %s/%s within %d-minute window",
                    model_name,
                    metric,
                    _DEDUP_WINDOW_MINUTES,
                )
                return {"deduplicated": True, "alert_id": a.id}

        alert = self._repo.create(
            {
                "model_name": model_name,
                "metric": metric,
                "value": value,
                "threshold": threshold,
                "severity": severity,
                "message": message,
                "triggered_at": datetime.now(UTC),
            }
        )
        logger.info(
            "Alert triggered: model=%s metric=%s severity=%s value=%s",
            model_name,
            metric,
            severity,
            value,
        )
        return {"deduplicated": False, "alert_id": alert.id, "severity": severity}

    def get_summary(self) -> dict[str, Any]:
        return self._repo.get_summary()

    def clear_all(self) -> int:
        return self._repo.clear_all()
