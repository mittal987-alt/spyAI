"""
app/multi_agent/state.py
Typed shared state for LangGraph multi-agent orchestration.
Defines agent roles, state schemas, tool records, and approval requests.
"""
from __future__ import annotations

from typing import Any, Literal, TypedDict
from pydantic import BaseModel, Field

AgentRole = Literal[
    "supervisor",
    "monitoring",
    "diagnostic",
    "rag_eval",
    "security",
    "experiment",
    "reporting",
]

TaskType = Literal[
    "drift_investigation",
    "rag_evaluation",
    "security_audit",
    "experiment_analysis",
    "full_reliability_audit",
]

WorkflowStatus = Literal[
    "idle",
    "planning",
    "running",
    "waiting_approval",
    "completed",
    "failed",
    "rejected",
]

RiskLevel = Literal["low", "medium", "high", "critical"]
ApprovalDecision = Literal["pending", "approved", "rejected", "auto_approved"]


class ToolCallRecord(BaseModel):
    """Telemetry record for a single tool execution."""
    call_id: str
    tool_name: str
    agent_role: AgentRole
    arguments: dict[str, Any]
    output: dict[str, Any]
    status: Literal["success", "error"]
    duration_ms: float
    error_message: str | None = None
    created_at: str


class AgentExecutionLog(BaseModel):
    """Structured log entry emitted by an agent during execution."""
    log_id: str
    agent_role: AgentRole
    action: str
    message: str
    level: Literal["info", "warning", "error", "success"] = "info"
    timestamp: str
    details: dict[str, Any] = Field(default_factory=dict)


class ApprovalRequest(BaseModel):
    """Human-in-the-loop approval request for consequential actions."""
    approval_id: str
    action: str
    target: str
    reason: str
    risk_level: RiskLevel
    status: ApprovalDecision = "pending"
    requested_by: AgentRole
    requested_at: str
    decided_at: str | None = None
    decision_notes: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


class AgentState(TypedDict, total=False):
    """
    Typed shared state passed through the LangGraph StateGraph.
    Every agent reads from and mutates specific fields in this state.
    """
    # Identification & Multi-Tenancy
    session_id: str
    org_id: str
    user_request: str
    task_type: TaskType
    model_name: str
    model_version: str | None
    incident_id: str | None

    # Plan & Execution Coordination
    plan: list[str]                  # E.g. ["monitoring", "diagnostic", "reporting"]
    current_step_index: int
    current_agent: AgentRole
    completed_steps: list[str]
    next_step: str | None

    # Agent Findings
    monitoring_findings: dict[str, Any]
    diagnostic_findings: dict[str, Any]
    rag_findings: dict[str, Any]
    security_findings: dict[str, Any]
    experiment_findings: dict[str, Any]

    # Accumulated Structured Evidence & Hypotheses
    evidence: list[dict[str, Any]]
    hypotheses: list[dict[str, Any]]
    recommendations: list[dict[str, Any]]
    final_report: dict[str, Any] | None

    # Telemetry, Logs & Auditing
    tool_calls: list[dict[str, Any]]
    execution_logs: list[dict[str, Any]]
    token_usage: dict[str, Any]     # {prompt_tokens, completion_tokens, total_tokens, estimated_cost_usd}

    # Safety & Approvals (Human-in-the-loop)
    approvals: list[dict[str, Any]]
    pending_approval: dict[str, Any] | None
    is_interrupted: bool

    # Workflow Status & Error Handling
    status: WorkflowStatus
    error: str | None
    retry_count: int
    max_retries: int
    created_at: str
    updated_at: str
