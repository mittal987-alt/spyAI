"""
app/multi_agent/agents/monitoring.py
Monitoring Agent — Observability & Anomaly Detection.

Responsibilities:
- Inspects real-time and historical model metrics.
- Flags performance drops, latency anomalies, and traffic fluctuations.
- Emits structured telemetry findings into shared agent state.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from app.multi_agent.state import AgentState
from app.multi_agent.tools import execute_tool


def monitoring_node(state: AgentState) -> dict[str, Any]:
    """Execute monitoring telemetry inspection."""
    now = datetime.now(timezone.utc).isoformat()
    model_name = state.get("model_name", "credit_risk_model")
    org_id = state.get("org_id", "default_org")
    tool_calls = list(state.get("tool_calls", []))
    logs = list(state.get("execution_logs", []))
    evidence = list(state.get("evidence", []))

    # 1. Query model metrics
    metrics_record = execute_tool(
        tool_name="get_model_metrics",
        args={"model_name": model_name, "metric_types": ["accuracy", "f1", "latency", "drift"]},
        caller_role="monitoring",
        org_id=org_id,
    )
    tool_calls.append(metrics_record.model_dump())

    # 2. Query feature statistics
    features_record = execute_tool(
        tool_name="get_feature_statistics",
        args={"model_name": model_name},
        caller_role="monitoring",
        org_id=org_id,
    )
    tool_calls.append(features_record.model_dump())

    metrics_out = metrics_record.output
    health_status = metrics_out.get("health_status", "healthy")
    psi_score = metrics_out.get("drift_score_psi", 0.0)

    # 3. Formulate findings
    findings = {
        "model_name": model_name,
        "health_status": health_status,
        "accuracy": metrics_out.get("accuracy"),
        "drift_score_psi": psi_score,
        "latency_p95_ms": metrics_out.get("latency_p95_ms"),
        "anomalies_detected": [
            f"PSI drift score ({psi_score}) exceeds warning threshold (0.25)"
        ] if psi_score >= 0.25 else [],
    }

    if psi_score >= 0.25:
        evidence.append({
            "source": "monitoring_agent",
            "type": "statistical_drift_warning",
            "description": f"Aggregate PSI drift score ({psi_score:.2f}) indicates covariate shift.",
            "severity": "HIGH",
        })

    logs.append({
        "log_id": f"log-{uuid.uuid4().hex[:8]}",
        "agent_role": "monitoring",
        "action": "metrics_inspected",
        "message": f"Model health status is '{health_status}' (PSI={psi_score:.2f}, Accuracy={metrics_out.get('accuracy', 0):.3f})",
        "level": "warning" if health_status == "degraded" else "info",
        "timestamp": now,
    })

    completed = list(state.get("completed_steps", []))
    completed.append("monitoring")

    return {
        "monitoring_findings": findings,
        "evidence": evidence,
        "tool_calls": tool_calls,
        "execution_logs": logs,
        "completed_steps": completed,
        "current_step_index": state.get("current_step_index", 0) + 1,
        "updated_at": now,
    }
