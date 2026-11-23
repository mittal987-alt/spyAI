"""
app/rca/router.py
FastAPI router for the RCA Engine — all endpoints under /api/v1/rca/
"""
from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.rca import store
from app.rca.engine import run_rca

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/rca", tags=["rca"])

# Ensure DB is initialised on first import
store.initialize_db()


# ── Pydantic Schemas ─────────────────────────────────────────────────────────

class CreateIncidentRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str = Field(..., min_length=1)
    model_version: str | None = None
    triggered_by: str = Field(default="manual")
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    tags: list[str] = Field(default_factory=list)


class UpdateStatusRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    status: Literal["open", "investigating", "acknowledged", "resolved"]
    resolution_summary: str | None = None
    assigned_to: str | None = None


class ResolveRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    resolution_summary: str = Field(..., min_length=1)


class AnalyzeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    reference_data: dict[str, list[float]] = Field(
        ..., description="Reference feature distributions {feature_name: [values]}"
    )
    current_data: dict[str, list[float]] = Field(
        ..., description="Current feature distributions {feature_name: [values]}"
    )
    feature_importance: dict[str, float] | None = Field(
        default=None,
        description="Optional feature importance scores {feature_name: score}",
    )
    provider: str = Field(
        default="heuristic",
        description="LLM provider: 'heuristic' | 'ollama' | 'openai' | 'auto'",
    )
    model: str | None = None


class QuickAnalyzeRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str = Field(..., min_length=1)
    model_version: str | None = None
    triggered_by: str = "manual"
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"] = "MEDIUM"
    tags: list[str] = Field(default_factory=list)
    reference_data: dict[str, list[float]] = Field(...)
    current_data: dict[str, list[float]] = Field(...)
    feature_importance: dict[str, float] | None = None
    provider: str = "heuristic"
    model: str | None = None


class SetDependenciesRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    upstream: list[str] = Field(default_factory=list)
    downstream: list[str] = Field(default_factory=list)
    related_incidents: list[str] = Field(default_factory=list)


# ── Incidents ─────────────────────────────────────────────────────────────────

@router.post("/incidents", status_code=201, summary="Create a new RCA incident")
def create_incident(req: CreateIncidentRequest) -> dict[str, Any]:
    """Create an incident record. Use this when a drift or performance alert fires."""
    incident = store.create_incident(
        model_name=req.model_name,
        model_version=req.model_version,
        triggered_by=req.triggered_by,
        severity=req.severity,
        tags=req.tags,
    )
    return incident


@router.get("/incidents", summary="List RCA incidents")
def list_incidents(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    status: str | None = Query(None),
    severity: str | None = Query(None),
    model_name: str | None = Query(None),
) -> dict[str, Any]:
    incidents = store.list_incidents(
        limit=limit, offset=offset,
        status=status, severity=severity, model_name=model_name,
    )
    total = store.count_incidents(status=status)
    return {"incidents": incidents, "total": total, "limit": limit, "offset": offset}


@router.get("/incidents/{incident_id}", summary="Get incident by ID")
def get_incident(incident_id: str) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return incident


@router.patch("/incidents/{incident_id}/status", summary="Update incident status")
def update_status(incident_id: str, req: UpdateStatusRequest) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    updated = store.update_incident_status(
        incident_id,
        status=req.status,
        resolution_summary=req.resolution_summary,
        assigned_to=req.assigned_to,
    )
    return updated


@router.post("/incidents/{incident_id}/acknowledge", summary="Acknowledge an incident")
def acknowledge_incident(incident_id: str, assigned_to: str | None = None) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return store.update_incident_status(
        incident_id, status="acknowledged", assigned_to=assigned_to
    )


@router.post("/incidents/{incident_id}/resolve", summary="Resolve an incident")
def resolve_incident(incident_id: str, req: ResolveRequest) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return store.update_incident_status(
        incident_id,
        status="resolved",
        resolution_summary=req.resolution_summary,
    )


# ── Analysis ──────────────────────────────────────────────────────────────────

@router.post(
    "/incidents/{incident_id}/analyze",
    summary="Run RCA analysis for an incident",
)
def analyze_incident(incident_id: str, req: AnalyzeRequest) -> dict[str, Any]:
    """
    Run the full RCA pipeline on the provided feature distributions.
    Returns a complete RCAReport including hypotheses and LLM narrative.
    """
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    try:
        report = run_rca(
            incident_id=incident_id,
            reference_data=req.reference_data,
            current_data=req.current_data,
            feature_importance=req.feature_importance,
            provider=req.provider,
            model=req.model,
        )
        return report
    except Exception as exc:
        logger.exception("RCA analysis failed for incident %s", incident_id)
        raise HTTPException(status_code=500, detail=f"RCA analysis failed: {exc}") from exc


@router.get("/incidents/{incident_id}/report", summary="Get the latest RCA report")
def get_report(incident_id: str) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    report = store.get_rca_report(incident_id)
    if not report:
        raise HTTPException(
            status_code=404,
            detail=f"No RCA report found for incident '{incident_id}'. Run /analyze first.",
        )
    return report


@router.get("/incidents/{incident_id}/timeline", summary="Investigation timeline")
def get_timeline(incident_id: str) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    events = store.list_timeline_events(incident_id)
    return {"incident_id": incident_id, "events": events, "count": len(events)}


@router.post("/analyze", summary="Quick RCA: create incident + run analysis in one call")
def quick_analyze(req: QuickAnalyzeRequest) -> dict[str, Any]:
    """
    Convenience endpoint: creates an incident, runs analysis, returns the full RCAReport.
    Useful for automated pipelines triggered by drift alerts.
    """
    incident = store.create_incident(
        model_name=req.model_name,
        model_version=req.model_version,
        triggered_by=req.triggered_by,
        severity=req.severity,
        tags=req.tags,
    )
    incident_id = incident["incident_id"]
    try:
        report = run_rca(
            incident_id=incident_id,
            reference_data=req.reference_data,
            current_data=req.current_data,
            feature_importance=req.feature_importance,
            provider=req.provider,
            model=req.model,
        )
        return {"incident": incident, "report": report}
    except Exception as exc:
        logger.exception("Quick-analyze failed for incident %s", incident_id)
        raise HTTPException(status_code=500, detail=f"RCA analysis failed: {exc}") from exc


# ── Dashboard ─────────────────────────────────────────────────────────────────

@router.get("/dashboard", summary="RCA dashboard statistics")
def dashboard() -> dict[str, Any]:
    return store.get_dashboard_stats()


# ── Dependencies ──────────────────────────────────────────────────────────────

@router.post(
    "/incidents/{incident_id}/dependencies",
    summary="Set upstream/downstream dependencies for an incident",
)
def set_dependencies(incident_id: str, req: SetDependenciesRequest) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return store.set_dependencies(
        incident_id,
        upstream=req.upstream,
        downstream=req.downstream,
        related_incidents=req.related_incidents,
    )


@router.get(
    "/incidents/{incident_id}/dependencies",
    summary="Get dependency graph for an incident",
)
def get_dependencies(incident_id: str) -> dict[str, Any]:
    incident = store.get_incident(incident_id)
    if not incident:
        raise HTTPException(status_code=404, detail=f"Incident '{incident_id}' not found.")
    return store.get_dependencies(incident_id)
