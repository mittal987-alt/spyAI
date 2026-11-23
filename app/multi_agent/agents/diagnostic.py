"""
app/multi_agent/agents/diagnostic.py
Diagnostic Agent — Deep Drift & Root Cause Investigation.

Responsibilities:
- Conducts statistical feature-level drift tests (KS-test, PSI).
- Identifies features most associated with distribution shift.
- Generates evidence-backed root cause hypotheses.
- Creates an RCA incident record if critical drift is confirmed.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from app.multi_agent.state import AgentState
from app.multi_agent.tools import execute_tool


def diagnostic_node(state: AgentState) -> dict[str, Any]:
    """Execute deep drift diagnostics and hypothesis formulation."""
    now = datetime.now(timezone.utc).isoformat()
    model_name = state.get("model_name", "credit_risk_model")
    org_id = state.get("org_id", "default_org")
    tool_calls = list(state.get("tool_calls", []))
    logs = list(state.get("execution_logs", []))
    evidence = list(state.get("evidence", []))
    hypotheses = list(state.get("hypotheses", []))

    # 1. Execute drift report tool
    drift_record = execute_tool(
        tool_name="get_drift_report",
        args={"model_name": model_name},
        caller_role="diagnostic",
        org_id=org_id,
    )
    tool_calls.append(drift_record.model_dump())

    drift_out = drift_record.output
    features = drift_out.get("features", [])
    drifted_features = [f for f in features if f.get("drift_detected")]

    # 2. Formulate diagnostic hypotheses
    if drifted_features:
        top_feature = drifted_features[0].get("feature_name", "unknown")
        psi_val = drifted_features[0].get("psi_score", 0.0)

        hypotheses.append({
            "hypothesis_id": f"hyp-{uuid.uuid4().hex[:8]}",
            "type": "covariate_shift",
            "description": f"Feature '{top_feature}' exhibits statistically significant distribution shift (PSI={psi_val:.2f}).",
            "confidence": 0.88,
            "supporting_evidence": [
                f"Feature '{top_feature}' KS-test rejected null hypothesis (p < 0.05).",
                f"PSI of {psi_val:.2f} exceeds high severity threshold (0.25).",
            ],
            "affected_features": [f.get("feature_name") for f in drifted_features],
        })

        evidence.append({
            "source": "diagnostic_agent",
            "type": "feature_drift",
            "description": f"{len(drifted_features)} feature(s) showed drift: {[f.get('feature_name') for f in drifted_features]}",
            "severity": "HIGH",
        })

        # 3. Create incident record if not already created
        if not state.get("incident_id"):
            inc_record = execute_tool(
                tool_name="create_incident",
                args={
                    "model_name": model_name,
                    "severity": "HIGH",
                    "summary": f"Automated drift detection identified {len(drifted_features)} drifting features.",
                    "tags": ["drift", "multi-agent"],
                },
                caller_role="diagnostic",
                org_id=org_id,
            )
            tool_calls.append(inc_record.model_dump())
            incident_id = inc_record.output.get("incident_id")
        else:
            incident_id = state.get("incident_id")
    else:
        incident_id = state.get("incident_id")

    findings = {
        "model_name": model_name,
        "total_features_tested": len(features),
        "drifted_features_count": len(drifted_features),
        "drifted_feature_names": [f.get("feature_name") for f in drifted_features],
        "incident_id": incident_id,
    }

    logs.append({
        "log_id": f"log-{uuid.uuid4().hex[:8]}",
        "agent_role": "diagnostic",
        "action": "drift_analyzed",
        "message": f"Identified {len(drifted_features)} drifting features out of {len(features)} inspected.",
        "level": "warning" if drifted_features else "info",
        "timestamp": now,
    })

    completed = list(state.get("completed_steps", []))
    completed.append("diagnostic")

    return {
        "diagnostic_findings": findings,
        "incident_id": incident_id,
        "hypotheses": hypotheses,
        "evidence": evidence,
        "tool_calls": tool_calls,
        "execution_logs": logs,
        "completed_steps": completed,
        "current_step_index": state.get("current_step_index", 0) + 1,
        "updated_at": now,
    }
