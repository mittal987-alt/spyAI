"""
app/multi_agent/agents/experiment.py
Experiment Agent — Mitigation Strategy, Retraining Proposal & Human Approval Gate.

Responsibilities:
- Formulates remediation experiments based on prior agent findings.
- Generates experiment configurations (retraining, hyperparameter tuning).
- Enforces strict human-in-the-loop approval before executing consequential operations.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from app.multi_agent.state import AgentState, ApprovalRequest
from app.multi_agent.tools import execute_tool


def experiment_node(state: AgentState) -> dict[str, Any]:
    """Propose retraining or recalibration experiments with safety gates."""
    now = datetime.now(timezone.utc).isoformat()
    model_name = state.get("model_name", "credit_risk_model")
    org_id = state.get("org_id", "default_org")
    tool_calls = list(state.get("tool_calls", []))
    logs = list(state.get("execution_logs", []))
    evidence = list(state.get("evidence", []))
    recommendations = list(state.get("recommendations", []))
    approvals = list(state.get("approvals", []))

    # 1. Propose Retraining Experiment
    exp_record = execute_tool(
        tool_name="create_experiment",
        args={
            "model_name": model_name,
            "experiment_type": "retraining_on_drifted_window",
            "parameters": {"learning_rate": 0.0005, "epochs": 35, "regularization": 0.01},
        },
        caller_role="experiment",
        org_id=org_id,
    )
    tool_calls.append(exp_record.model_dump())

    exp_out = exp_record.output
    exp_id = exp_out.get("experiment_id")

    # 2. Check if this is a high-risk action requiring Human Approval
    # Consequential operations (retraining trigger, model deployment) MUST gate on human approval.
    approval = ApprovalRequest(
        approval_id=f"appr-{uuid.uuid4().hex[:8]}",
        action="trigger_model_retraining",
        target=model_name,
        reason=f"Covariate shift detected on {model_name}. Retraining job {exp_id} prepared.",
        risk_level="high",
        status="pending",
        requested_by="experiment",
        requested_at=now,
        payload=exp_out,
    )
    approvals.append(approval.model_dump())

    recommendations.append({
        "agent": "experiment",
        "action": f"Execute retraining experiment '{exp_id}' on latest 30-day production window.",
        "priority": "HIGH",
    })

    findings = {
        "proposed_experiment_id": exp_id,
        "experiment_type": "retraining_on_drifted_window",
        "requires_human_approval": True,
        "approval_id": approval.approval_id,
    }

    logs.append({
        "log_id": f"log-{uuid.uuid4().hex[:8]}",
        "agent_role": "experiment",
        "action": "experiment_proposed",
        "message": f"Proposed retraining experiment '{exp_id}'. Pausing for human approval (Risk=HIGH).",
        "level": "warning",
        "timestamp": now,
    })

    completed = list(state.get("completed_steps", []))
    completed.append("experiment")

    return {
        "experiment_findings": findings,
        "approvals": approvals,
        "pending_approval": approval.model_dump(),
        "is_interrupted": True,  # Signals LangGraph to pause for human decision
        "status": "waiting_approval",
        "recommendations": recommendations,
        "tool_calls": tool_calls,
        "execution_logs": logs,
        "completed_steps": completed,
        "current_step_index": state.get("current_step_index", 0) + 1,
        "updated_at": now,
    }
