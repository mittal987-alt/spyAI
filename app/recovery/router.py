"""
app/recovery/router.py
FastAPI router for Autonomous Model Recovery, Experimentation & Lifecycle Engine.
Endpoints under `/api/v1/recovery`.
"""
from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.recovery.comparator import compare_champion_vs_challenger
from app.recovery.decision import evaluate_recovery_decision
from app.recovery.lifecycle import (
    promote_model_lifecycle,
    rollback_production_model,
    run_model_smoke_test,
)
from app.recovery.models import (
    AcceptanceThresholds,
    ExperimentConfig,
    LifecycleStage,
)
from app.recovery.tracker import (
    create_experiment,
    get_run,
    list_deployments,
    list_runs,
)
from app.recovery.trainer import train_candidate_model

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/recovery", tags=["model-recovery"])


# ── Schemas ──────────────────────────────────────────────────────────────────

class CreateExperimentRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    name: str = Field(..., min_length=1)
    model_name: str = Field(..., min_length=1)
    task_type: Literal["classification", "regression", "deep_learning"] = "classification"


class RunTrainingRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    config: ExperimentConfig


class CompareRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str
    champion_id: str
    champion_version: str
    champion_metrics: dict[str, float]
    challenger_id: str
    challenger_version: str
    challenger_metrics: dict[str, float]
    thresholds: AcceptanceThresholds | None = None


class PromoteRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_id: str
    target_stage: LifecycleStage
    approved_by: str | None = None
    notes: str = ""


class RollbackRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str
    reason: str = Field(..., min_length=1)
    operator: str = "human_operator"


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/experiments", summary="Create a Recovery Experiment")
def api_create_experiment(req: CreateExperimentRequest) -> dict[str, Any]:
    exp_id = create_experiment(name=req.name, model_name=req.model_name, task_type=req.task_type)
    return {"experiment_id": exp_id, "name": req.name, "model_name": req.model_name}


@router.post("/experiments/train", summary="Execute Candidate Model Training")
def api_train_model(req: RunTrainingRequest) -> dict[str, Any]:
    """Train candidate model with reproducible random seed and tracked parameters/metrics."""
    result = train_candidate_model(req.config)
    if result["status"] == "failed":
        raise HTTPException(status_code=400, detail=result.get("error_message", "Training failed"))
    return result


@router.get("/experiments/runs", summary="List Experiment Runs")
def api_list_runs(
    experiment_id: str | None = Query(None),
    model_name: str | None = Query(None),
    limit: int = Query(50, ge=1, le=200),
) -> dict[str, Any]:
    runs = list_runs(experiment_id=experiment_id, model_name=model_name, limit=limit)
    return {"runs": runs, "count": len(runs)}


@router.get("/experiments/runs/{run_id}", summary="Get Experiment Run Detail")
def api_get_run(run_id: str) -> dict[str, Any]:
    run = get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return run


@router.post("/compare", summary="Champion vs Challenger Head-to-Head Comparison")
def api_compare(req: CompareRequest) -> dict[str, Any]:
    comparison = compare_champion_vs_challenger(
        model_name=req.model_name,
        champion_id=req.champion_id,
        champion_version=req.champion_version,
        champion_metrics=req.champion_metrics,
        challenger_id=req.challenger_id,
        challenger_version=req.challenger_version,
        challenger_metrics=req.challenger_metrics,
    )
    decision = evaluate_recovery_decision(comparison, req.thresholds)
    return {
        "comparison": comparison.model_dump(),
        "decision": decision.model_dump(),
    }


@router.post("/lifecycle/promote", summary="Promote Model Stage with Verification")
def api_promote(req: PromoteRequest) -> dict[str, Any]:
    try:
        record = promote_model_lifecycle(
            model_id=req.model_id,
            target_stage=req.target_stage,
            approved_by=req.approved_by,
            notes=req.notes,
        )
        return record.model_dump()
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/lifecycle/smoke-test", summary="Run Model Smoke Tests")
def api_smoke_test(artifact_uri: str | None = None) -> dict[str, Any]:
    res = run_model_smoke_test(artifact_uri)
    return res.model_dump()


@router.post("/lifecycle/rollback", summary="Emergency Rollback to Previous Champion")
def api_rollback(req: RollbackRequest) -> dict[str, Any]:
    try:
        record = rollback_production_model(
            model_name=req.model_name,
            reason=req.reason,
            operator=req.operator,
        )
        return record.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Rollback failed: {exc}") from exc


@router.get("/deployments", summary="List Deployment & Rollback History")
def api_list_deployments(model_name: str | None = Query(None), limit: int = Query(50)) -> dict[str, Any]:
    history = list_deployments(model_name=model_name, limit=limit)
    return {"deployments": history, "count": len(history)}
