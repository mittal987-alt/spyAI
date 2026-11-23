"""
app/multi_agent/agents/supervisor.py
Supervisor Agent — LangGraph Master Orchestrator.

Responsibilities:
- Classifies user requests and incidents.
- Formulates structured execution plans.
- Coordinates deterministic routing across specialized agents.
- Enforces human-in-the-loop safety gates for high-risk operations.
- Tracks workflow lifecycle, errors, retries, and step transitions.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.multi_agent.state import AgentRole, AgentState, TaskType

logger = logging.getLogger(__name__)

# Deterministic plans for specific task types
TASK_EXECUTION_PLANS: dict[TaskType, list[str]] = {
    "drift_investigation": ["monitoring", "diagnostic", "reporting"],
    "rag_evaluation": ["rag_eval", "security", "reporting"],
    "security_audit": ["security", "reporting"],
    "experiment_analysis": ["monitoring", "diagnostic", "experiment", "reporting"],
    "full_reliability_audit": [
        "monitoring",
        "diagnostic",
        "rag_eval",
        "security",
        "experiment",
        "reporting",
    ],
}


def supervisor_node(state: AgentState) -> dict[str, Any]:
    """
    Supervisor Agent node in the LangGraph StateGraph.
    Acts as the central coordinator: plans steps, monitors progress, and selects next agent.
    """
    now = datetime.now(timezone.utc).isoformat()
    session_id = state.get("session_id", str(uuid.uuid4()))
    task_type = state.get("task_type", "drift_investigation")
    plan = list(state.get("plan", []))
    completed_steps = list(state.get("completed_steps", []))
    current_index = state.get("current_step_index", 0)
    logs = list(state.get("execution_logs", []))

    # 1. Initialize plan if starting fresh
    if not plan:
        plan = list(TASK_EXECUTION_PLANS.get(task_type, ["monitoring", "diagnostic", "reporting"]))
        current_index = 0
        logs.append({
            "log_id": f"log-{uuid.uuid4().hex[:8]}",
            "agent_role": "supervisor",
            "action": "plan_formulated",
            "message": f"Formulated execution plan for '{task_type}': {' -> '.join(plan)}",
            "level": "info",
            "timestamp": now,
        })

    # 2. Check if waiting on human approval
    if state.get("pending_approval") and state.get("is_interrupted"):
        return {
            "status": "waiting_approval",
            "next_step": "approval_gate",
            "current_agent": "supervisor",
            "execution_logs": logs,
        }

    # 3. Determine next agent in plan
    if current_index < len(plan):
        target_agent = plan[current_index]
        logs.append({
            "log_id": f"log-{uuid.uuid4().hex[:8]}",
            "agent_role": "supervisor",
            "action": "delegation",
            "message": f"Delegating step {current_index + 1}/{len(plan)} to '{target_agent}'",
            "level": "info",
            "timestamp": now,
        })
        return {
            "plan": plan,
            "current_step_index": current_index,
            "next_step": target_agent,
            "current_agent": "supervisor",
            "status": "running",
            "execution_logs": logs,
            "updated_at": now,
        }

    # 4. All steps completed
    logs.append({
        "log_id": f"log-{uuid.uuid4().hex[:8]}",
        "agent_role": "supervisor",
        "action": "workflow_completed",
        "message": f"All {len(plan)} steps completed successfully.",
        "level": "success",
        "timestamp": now,
    })
    return {
        "status": "completed",
        "next_step": None,
        "current_agent": "supervisor",
        "execution_logs": logs,
        "updated_at": now,
    }
