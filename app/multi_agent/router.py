"""
app/multi_agent/router.py
FastAPI router for Multi-Agent Reliability System endpoints under `/api/v1/multi-agent`.
"""
from __future__ import annotations

import logging
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.multi_agent.graph import (
    approve_and_resume_workflow,
    create_and_run_workflow,
)
from app.multi_agent.memory import (
    get_execution_logs,
    get_pending_approvals,
    get_workflow_state,
    list_workflows,
)
from app.multi_agent.state import TaskType

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/multi-agent", tags=["multi-agent"])


# ── Request / Response Schemas ───────────────────────────────────────────────

class StartWorkflowRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    model_name: str = Field(..., min_length=1, description="Target model name")
    task_type: TaskType = Field(default="drift_investigation")
    user_request: str = Field(default="", description="Specific diagnostic question or request")
    model_version: str | None = Field(default=None)
    incident_id: str | None = Field(default=None)
    org_id: str = Field(default="default_org")


class ResolveApprovalRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    approval_id: str = Field(..., min_length=1)
    decision: Literal["approved", "rejected"] = Field(...)
    decision_notes: str = Field(default="")


# ── Endpoints ────────────────────────────────────────────────────────────────

@router.post("/workflows/run", summary="Launch a Multi-Agent Reliability Workflow")
def start_workflow(req: StartWorkflowRequest) -> dict[str, Any]:
    """
    Launch an orchestrated LangGraph workflow across specialized reliability agents.
    """
    try:
        result = create_and_run_workflow(
            model_name=req.model_name,
            task_type=req.task_type,
            user_request=req.user_request,
            org_id=req.org_id,
            model_version=req.model_version,
            incident_id=req.incident_id,
        )
        return {
            "session_id": result["session_id"],
            "status": result["status"],
            "task_type": result["task_type"],
            "model_name": result["model_name"],
            "plan": result["plan"],
            "completed_steps": result["completed_steps"],
            "is_interrupted": result.get("is_interrupted", False),
            "pending_approval": result.get("pending_approval"),
            "final_report": result.get("final_report"),
        }
    except Exception as exc:
        logger.exception("Failed to launch workflow")
        raise HTTPException(status_code=500, detail=f"Failed to start workflow: {exc}") from exc


@router.get("/workflows", summary="List Multi-Agent Workflows")
def get_workflows(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    org_id: str | None = Query(None),
    status: str | None = Query(None),
) -> dict[str, Any]:
    items = list_workflows(limit=limit, offset=offset, org_id=org_id, status=status)
    return {"workflows": items, "count": len(items)}


@router.get("/workflows/{session_id}", summary="Get Full Workflow State")
def get_workflow(session_id: str) -> dict[str, Any]:
    state = get_workflow_state(session_id)
    if not state:
        raise HTTPException(status_code=404, detail=f"Workflow '{session_id}' not found.")
    return state


@router.post("/workflows/{session_id}/approve", summary="Human-in-the-Loop Decision")
def approve_workflow(session_id: str, req: ResolveApprovalRequest) -> dict[str, Any]:
    """
    Approve or reject a consequential action paused at an approval gate.
    """
    try:
        updated_state = approve_and_resume_workflow(
            session_id=session_id,
            approval_id=req.approval_id,
            decision=req.decision,
            decision_notes=req.decision_notes,
        )
        return {
            "session_id": session_id,
            "status": updated_state.get("status"),
            "decision": req.decision,
            "final_report": updated_state.get("final_report"),
        }
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Approval failed")
        raise HTTPException(status_code=500, detail=f"Approval resolution error: {exc}") from exc


@router.get("/workflows/{session_id}/logs", summary="Workflow Execution Logs")
def get_workflow_logs(session_id: str, limit: int = Query(100, ge=1, le=500)) -> dict[str, Any]:
    logs = get_execution_logs(session_id, limit=limit)
    return {"session_id": session_id, "logs": logs, "count": len(logs)}


@router.get("/approvals/pending", summary="List Pending Approvals Across All Workflows")
def list_pending_approvals() -> dict[str, Any]:
    pending = get_pending_approvals()
    return {"pending_approvals": pending, "count": len(pending)}


@router.get("/agents", summary="List All Specialized Agents and Capabilities")
def list_agents() -> dict[str, Any]:
    """Retrieve metadata and capabilities of all 7 specialized reliability agents."""
    agents = [
        {
            "role": "supervisor",
            "name": "Supervisor Agent",
            "description": "Receives user requests, formulates execution plans, coordinates routing, and handles failures.",
            "capabilities": ["Task classification", "Dynamic plan formulation", "Deterministic routing", "Final synthesis"],
            "icon": "Network",
        },
        {
            "role": "monitoring",
            "name": "Monitoring Agent",
            "description": "Observes model metrics, latency, and throughput to detect operational degradation.",
            "capabilities": ["Metric retrieval", "Threshold alerting", "Statistical anomaly detection"],
            "icon": "Activity",
        },
        {
            "role": "diagnostic",
            "name": "Diagnostic Agent",
            "description": "Conducts KS-test and PSI drift analysis on feature distributions to hypothesize root causes.",
            "capabilities": ["Feature-level drift tests", "Outlier detection", "RCA incident triggering"],
            "icon": "Stethoscope",
        },
        {
            "role": "rag_eval",
            "name": "RAG Evaluation Agent",
            "description": "Evaluates retrieval quality, checks hallucination risks, and assesses factual consistency.",
            "capabilities": ["Hallucination risk scoring", "Precision@k", "Context recall verification"],
            "icon": "BookOpen",
        },
        {
            "role": "security",
            "name": "Security Agent",
            "description": "Scans prompts for prompt injection, jailbreaks, PII leakage, and synthesizes defense patches.",
            "capabilities": ["Prompt injection scanning", "PII redaction audit", "Autonomous prompt hardening"],
            "icon": "ShieldAlert",
        },
        {
            "role": "experiment",
            "name": "Experiment Agent",
            "description": "Formulates retraining configurations and mitigation experiments with safety approval gates.",
            "capabilities": ["Retraining job configuration", "Hyperparameter proposal", "Human-in-the-loop gating"],
            "icon": "FlaskConical",
        },
        {
            "role": "reporting",
            "name": "Reporting Agent",
            "description": "Collates evidence and findings from all worker agents into an executive audit report.",
            "capabilities": ["Evidence aggregation", "Recommendation prioritization", "Executive summary generation"],
            "icon": "FileText",
        },
    ]
    return {"agents": agents, "count": len(agents)}


@router.get("/topology", summary="LangGraph Workflow DAG Topology")
def get_graph_topology() -> dict[str, Any]:
    """Returns the visual DAG nodes and edges of the LangGraph multi-agent architecture."""
    return {
        "nodes": [
            {"id": "START", "label": "Start", "type": "input"},
            {"id": "supervisor", "label": "Supervisor Agent", "type": "orchestrator"},
            {"id": "monitoring", "label": "Monitoring Agent", "type": "worker"},
            {"id": "diagnostic", "label": "Diagnostic Agent", "type": "worker"},
            {"id": "rag_eval", "label": "RAG Evaluation Agent", "type": "worker"},
            {"id": "security", "label": "Security Agent", "type": "worker"},
            {"id": "experiment", "label": "Experiment Agent", "type": "worker"},
            {"id": "reporting", "label": "Reporting Agent", "type": "worker"},
            {"id": "approval_gate", "label": "Human Approval Gate", "type": "gate"},
            {"id": "END", "label": "Complete", "type": "output"},
        ],
        "edges": [
            {"from": "START", "to": "supervisor"},
            {"from": "supervisor", "to": "monitoring", "conditional": True},
            {"from": "supervisor", "to": "diagnostic", "conditional": True},
            {"from": "supervisor", "to": "rag_eval", "conditional": True},
            {"from": "supervisor", "to": "security", "conditional": True},
            {"from": "supervisor", "to": "experiment", "conditional": True},
            {"from": "supervisor", "to": "reporting", "conditional": True},
            {"from": "monitoring", "to": "supervisor"},
            {"from": "diagnostic", "to": "supervisor"},
            {"from": "rag_eval", "to": "supervisor"},
            {"from": "security", "to": "supervisor"},
            {"from": "experiment", "to": "approval_gate"},
            {"from": "approval_gate", "to": "supervisor"},
            {"from": "reporting", "to": "supervisor"},
            {"from": "supervisor", "to": "END", "conditional": True},
        ],
    }
