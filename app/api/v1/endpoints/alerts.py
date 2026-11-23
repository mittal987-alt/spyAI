"""
app/api/v1/endpoints/alerts.py
Alert management endpoints — wraps existing AlertRepository.
All existing /api/alerts/* routes are mirrored here under /api/v1/alerts/*.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.deps import DbSession
from app.repositories.alert_repo import AlertRepository, WebhookRepository

router = APIRouter(prefix="/alerts", tags=["alerts"])


def _alert_repo(db: DbSession) -> AlertRepository:
    return AlertRepository(db)


def _webhook_repo(db: DbSession) -> WebhookRepository:
    return WebhookRepository(db)


@router.get("/summary", summary="Alert summary statistics")
async def get_alert_summary(db: DbSession) -> dict[str, Any]:
    repo = _alert_repo(db)
    return repo.get_summary()


@router.get("", summary="List drift alerts")
async def list_alerts(
    db: DbSession,
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    severity: str | None = Query(None),
) -> dict[str, Any]:
    repo = _alert_repo(db)
    alerts = repo.list_alerts(limit=limit, offset=offset, severity=severity)
    total = repo.count()
    return {
        "alerts": [
            {
                "id": a.id,
                "model_name": a.model_name,
                "metric": a.metric,
                "value": a.value,
                "threshold": a.threshold,
                "severity": a.severity,
                "message": a.message,
                "triggered_at": a.triggered_at.isoformat() if a.triggered_at else None,
            }
            for a in alerts
        ],
        "total": total,
        "limit": limit,
        "offset": offset,
    }


@router.delete("", summary="Clear all alerts")
async def clear_alerts(db: DbSession) -> dict[str, Any]:
    repo = _alert_repo(db)
    deleted = repo.clear_all()
    return {"deleted": deleted, "message": f"Cleared {deleted} alerts."}


@router.get("/webhooks", summary="List configured webhooks")
async def list_webhooks(db: DbSession) -> dict[str, Any]:
    repo = _webhook_repo(db)
    webhooks = repo.list(limit=200)
    return {
        "webhooks": [
            {
                "id": w.id,
                "url": w.url,
                "name": w.name,
                "is_active": w.is_active,
                "secret_hash": w.secret_hash,
                "created_at": w.created_at.isoformat() if w.created_at else None,
            }
            for w in webhooks
        ]
    }
