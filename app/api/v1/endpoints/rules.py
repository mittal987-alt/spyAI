"""
app/api/v1/endpoints/rules.py
Alert rules endpoints — wraps RuleRepository.
"""
from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from app.api.deps import DbSession
from app.repositories.rule_repo import RuleRepository

router = APIRouter(prefix="/rules", tags=["alert-rules"])


def _repo(db: DbSession) -> RuleRepository:
    return RuleRepository(db)


@router.get("", summary="List alert rules")
async def list_rules(
    db: DbSession,
    limit: int = Query(100, ge=1, le=500),
) -> dict[str, Any]:
    repo = _repo(db)
    rules = repo.list_rules(limit=limit)
    return {
        "rules": [
            {
                "id": r.id,
                "name": r.name,
                "description": r.description,
                "is_active": r.is_active,
                "conditions": r.conditions_json,
                "created_at": r.created_at.isoformat() if r.created_at else None,
            }
            for r in rules
        ],
        "total": repo.count(),
    }


@router.get("/{rule_id}/events", summary="Events for a rule")
async def list_rule_events(
    rule_id: int,
    db: DbSession,
    limit: int = Query(50, ge=1, le=500),
) -> dict[str, Any]:
    repo = _repo(db)
    rule = repo.get_by_id(rule_id)
    if not rule:
        raise HTTPException(status_code=404, detail="Rule not found.")
    events = repo.list_events(rule_id=rule_id, limit=limit)
    return {
        "rule_id": rule_id,
        "events": [
            {
                "id": e.id,
                "triggered_at": e.triggered_at.isoformat() if e.triggered_at else None,
                "details": e.details_json,
            }
            for e in events
        ],
    }
