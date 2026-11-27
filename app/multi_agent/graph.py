"""
app/multi_agent/graph.py
LangGraph Orchestration Graph for Multi-Agent Reliability System.

Builds a compiled StateGraph with:
- Supervisor routing
- Specialized worker agent nodes
- Memory checkpointing
- Human-in-the-loop interruption gates
- Persistence via `app.multi_agent.memory`
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.multi_agent.agents.diagnostic import diagnostic_node
from app.multi_agent.agents.experiment import experiment_node
from app.multi_agent.agents.monitoring import monitoring_node
from app.multi_agent.agents.rag_eval import rag_eval_node
from app.multi_agent.agents.reporting import reporting_node
from app.multi_agent.agents.security import security_node
from app.multi_agent.agents.supervisor import supervisor_node
from app.multi_agent.memory import (
    add_approval_request,
    append_execution_log,
    get_workflow_state,
    resolve_approval,
    save_workflow_state,
)
from app.multi_agent.state import AgentState

logger = logging.getLogger(__name__)


def supervisor_router(state: AgentState) -> str:
    """
    Deterministic router function for supervisor decisions.
    Directs flow to the assigned worker agent, pauses for approvals, or concludes at END.
    """
    # 1. Check if paused for human approval
    if state.get("is_interrupted") or state.get("status") == "waiting_approval":
        return END

    # 2. Check if completed or errored
    if state.get("status") in ("completed", "failed", "rejected"):
        return END

    # 3. Route to designated next step
    next_step = state.get("next_step")
    if next_step in ("monitoring", "diagnostic", "rag_eval", "security", "experiment", "reporting"):
        return next_step

    return END


def build_multi_agent_graph() -> Any:
    """Construct and compile the LangGraph multi-agent reliability workflow."""
    workflow = StateGraph(AgentState)

    # Register nodes
    workflow.add_node("supervisor", supervisor_node)
    workflow.add_node("monitoring", monitoring_node)
    workflow.add_node("diagnostic", diagnostic_node)
    workflow.add_node("rag_eval", rag_eval_node)
    workflow.add_node("security", security_node)
    workflow.add_node("experiment", experiment_node)
    workflow.add_node("reporting", reporting_node)

    # Register edges
    workflow.add_edge(START, "supervisor")

    # Supervisor conditional routing
    workflow.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "monitoring": "monitoring",
            "diagnostic": "diagnostic",
            "rag_eval": "rag_eval",
            "security": "security",
            "experiment": "experiment",
            "reporting": "reporting",
            END: END,
        },
    )

    # Worker feedback loops back to supervisor
    workflow.add_edge("monitoring", "supervisor")
    workflow.add_edge("diagnostic", "supervisor")
    workflow.add_edge("rag_eval", "supervisor")
    workflow.add_edge("security", "supervisor")
    workflow.add_edge("experiment", "supervisor")
    workflow.add_edge("reporting", "supervisor")

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)


# Global compiled workflow graph instance
_COMPILED_GRAPH = None


def get_compiled_graph():
    global _COMPILED_GRAPH
    if _COMPILED_GRAPH is None:
        _COMPILED_GRAPH = build_multi_agent_graph()
    return _COMPILED_GRAPH


def create_and_run_workflow(
    model_name: str,
    task_type: str = "drift_investigation",
    user_request: str = "",
    org_id: str = "default_org",
    model_version: str | None = None,
    incident_id: str | None = None,
) -> dict[str, Any]:
    """
    Initialize a new workflow session and run until completion or human approval interruption.
    """
    now = datetime.now(timezone.utc).isoformat()
    session_id = f"wf-{uuid.uuid4().hex[:10]}"

    initial_state: AgentState = {
        "session_id": session_id,
        "org_id": org_id,
        "user_request": user_request or f"Run {task_type} for model {model_name}",
        "task_type": task_type,  # type: ignore[typeddict-item]
        "model_name": model_name,
        "model_version": model_version,
        "incident_id": incident_id,
        "plan": [],
        "current_step_index": 0,
        "current_agent": "supervisor",
        "completed_steps": [],
        "next_step": None,
        "monitoring_findings": {},
        "diagnostic_findings": {},
        "rag_findings": {},
        "security_findings": {},
        "experiment_findings": {},
        "evidence": [],
        "hypotheses": [],
        "recommendations": [],
        "final_report": None,
        "tool_calls": [],
        "execution_logs": [
            {
                "log_id": f"log-{uuid.uuid4().hex[:8]}",
                "agent_role": "supervisor",
                "action": "workflow_initialized",
                "message": f"Initialized workflow '{session_id}' for model '{model_name}'.",
                "level": "info",
                "timestamp": now,
            }
        ],
        "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "estimated_cost_usd": 0.0},
        "approvals": [],
        "pending_approval": None,
        "is_interrupted": False,
        "status": "planning",
        "error": None,
        "retry_count": 0,
        "max_retries": 3,
        "created_at": now,
        "updated_at": now,
    }

    # Save initial state in persistent store
    save_workflow_state(session_id, initial_state)

    try:
        from app.realtime.events import emit_agent_state_update, emit_agent_thought
        emit_agent_state_update(session_id, "planning", "supervisor", plan=initial_state.get("plan"))
    except Exception:
        pass

    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": session_id}}

    try:
        final_state = graph.invoke(initial_state, config=config)
        # Check if an approval was queued
        if final_state.get("pending_approval"):
            add_approval_request(session_id, final_state["pending_approval"])

        # Persist logs and state
        for log in final_state.get("execution_logs", []):
            append_execution_log(session_id, log)

        save_workflow_state(session_id, final_state)

        try:
            emit_agent_state_update(
                session_id,
                final_state.get("status", "completed"),
                final_state.get("current_agent", "supervisor"),
                plan=final_state.get("plan"),
                human_approval_required=bool(final_state.get("pending_approval")),
                approval_details=final_state.get("pending_approval"),
            )
            for log in final_state.get("execution_logs", []):
                emit_agent_thought(
                    session_id,
                    log.get("agent_role", "supervisor"),
                    log.get("message", ""),
                    node=log.get("action"),
                )
        except Exception:
            pass

        return final_state
    except Exception as exc:
        logger.exception("Error during multi-agent graph execution for session %s", session_id)
        initial_state["status"] = "failed"
        initial_state["error"] = str(exc)
        save_workflow_state(session_id, initial_state)
        try:
            emit_agent_state_update(session_id, "failed", "supervisor")
        except Exception:
            pass
        return initial_state


def approve_and_resume_workflow(
    session_id: str,
    approval_id: str,
    decision: str,  # "approved" or "rejected"
    decision_notes: str = "",
) -> dict[str, Any]:
    """
    Resume an interrupted workflow after human decision on an approval request.
    """
    current_state = get_workflow_state(session_id)
    if not current_state:
        raise ValueError(f"Workflow '{session_id}' not found.")

    resolve_approval(approval_id, decision, decision_notes)
    now = datetime.now(timezone.utc).isoformat()

    # Update state
    current_state["is_interrupted"] = False
    current_state["pending_approval"] = None
    logs = list(current_state.get("execution_logs", []))

    if decision == "approved":
        current_state["status"] = "running"
        logs.append({
            "log_id": f"log-{uuid.uuid4().hex[:8]}",
            "agent_role": "supervisor",
            "action": "human_approved",
            "message": f"Human supervisor approved action '{approval_id}': {decision_notes or 'Proceeding'}",
            "level": "success",
            "timestamp": now,
        })
    else:
        current_state["status"] = "rejected"
        logs.append({
            "log_id": f"log-{uuid.uuid4().hex[:8]}",
            "agent_role": "supervisor",
            "action": "human_rejected",
            "message": f"Human supervisor rejected action '{approval_id}': {decision_notes or 'Halted'}",
            "level": "warning",
            "timestamp": now,
        })

    current_state["execution_logs"] = logs
    save_workflow_state(session_id, current_state)

    if decision == "rejected":
        return current_state

    # Resume graph execution
    graph = get_compiled_graph()
    config = {"configurable": {"thread_id": session_id}}

    try:
        resumed_state = graph.invoke(current_state, config=config)
        save_workflow_state(session_id, resumed_state)
        try:
            from app.realtime.events import emit_agent_state_update, emit_agent_thought
            emit_agent_state_update(
                session_id,
                resumed_state.get("status", "completed"),
                resumed_state.get("current_agent", "supervisor"),
            )
            for log in resumed_state.get("execution_logs", []):
                emit_agent_thought(
                    session_id,
                    log.get("agent_role", "supervisor"),
                    log.get("message", ""),
                    node=log.get("action"),
                )
        except Exception:
            pass
        return resumed_state
    except Exception as exc:
        logger.exception("Error resuming workflow %s", session_id)
        current_state["status"] = "failed"
        current_state["error"] = str(exc)
        save_workflow_state(session_id, current_state)
        return current_state
