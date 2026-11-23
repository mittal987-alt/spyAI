"""
app/multi_agent/agents/reporting.py
Reporting Agent — Executive Synthesis & Evidence-Backed Technical Reports.

Responsibilities:
- Collates structured findings across monitoring, diagnostic, RAG, security, and experiment agents.
- Generates an executive summary with clear evidence citations.
- Emits prioritized engineering remediation steps.
- Formulates the final immutable RCAReport / Audit document.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from app.models.llm_provider import unified_generate
from app.multi_agent.state import AgentState
from app.multi_agent.tools import execute_tool


def reporting_node(state: AgentState) -> dict[str, Any]:
    """Synthesize comprehensive multi-agent reliability report."""
    now = datetime.now(timezone.utc).isoformat()
    model_name = state.get("model_name", "credit_risk_model")
    org_id = state.get("org_id", "default_org")
    tool_calls = list(state.get("tool_calls", []))
    logs = list(state.get("execution_logs", []))

    monitoring = state.get("monitoring_findings", {})
    diagnostic = state.get("diagnostic_findings", {})
    rag = state.get("rag_findings", {})
    security = state.get("security_findings", {})
    experiment = state.get("experiment_findings", {})
    evidence = state.get("evidence", [])
    recommendations = state.get("recommendations", [])
    hypotheses = state.get("hypotheses", [])

    # Synthesize title and summary
    title = f"Multi-Agent Reliability Audit: {model_name}"

    summary_findings = {
        "health_status": monitoring.get("health_status", "unknown"),
        "accuracy": monitoring.get("accuracy"),
        "drifted_features": diagnostic.get("drifted_feature_names", []),
        "hallucination_score": rag.get("hallucination_score"),
        "security_threats": security.get("threats_detected", 0),
        "proposed_experiments": [experiment.get("proposed_experiment_id")] if experiment else [],
    }

    # Generate narrative using unified LLM or deterministic fallback
    llm_prompt = (
        f"You are the Reporting Agent for ModelAutopsy AI. Synthesize these multi-agent audit findings:\n"
        f"- Model: {model_name}\n"
        f"- Monitoring: Health={monitoring.get('health_status')}, PSI={monitoring.get('drift_score_psi')}\n"
        f"- Diagnostic Drift: {diagnostic.get('drifted_features_count', 0)} drifted features.\n"
        f"- Security: {security.get('threats_detected', 0)} threats detected.\n"
        f"Produce a 3-paragraph executive brief detailing the situation, evidence, and next steps."
    )

    try:
        gen = unified_generate(
            prompt=llm_prompt,
            system_prompt="You are a senior AI diagnostics reporting agent. Be factual, concise, and cite evidence.",
            provider="heuristic",
        )
        executive_summary = gen.get("text", "")
    except Exception:
        executive_summary = (
            f"Executive Summary for {model_name}: Multi-agent inspection identified "
            f"health status '{monitoring.get('health_status', 'degraded')}'. "
            f"{diagnostic.get('drifted_features_count', 0)} feature(s) showed significant drift. "
            f"Remediation experiment '{experiment.get('proposed_experiment_id', 'N/A')}' formulated."
        )

    # 1. Format report via tool
    report_record = execute_tool(
        tool_name="generate_report",
        args={
            "title": title,
            "findings": summary_findings,
            "recommendations": [r.get("action", "") for r in recommendations],
        },
        caller_role="reporting",
        org_id=org_id,
    )
    tool_calls.append(report_record.model_dump())

    final_report = {
        "report_id": report_record.output.get("report_id"),
        "title": title,
        "model_name": model_name,
        "executive_summary": executive_summary,
        "completed_at": now,
        "findings": summary_findings,
        "evidence": evidence,
        "hypotheses": hypotheses,
        "recommendations": recommendations,
        "status": "published",
    }

    logs.append({
        "log_id": f"log-{uuid.uuid4().hex[:8]}",
        "agent_role": "reporting",
        "action": "report_generated",
        "message": f"Final multi-agent report '{title}' generated with {len(evidence)} evidence points.",
        "level": "success",
        "timestamp": now,
    })

    completed = list(state.get("completed_steps", []))
    completed.append("reporting")

    return {
        "final_report": final_report,
        "tool_calls": tool_calls,
        "execution_logs": logs,
        "completed_steps": completed,
        "current_step_index": state.get("current_step_index", 0) + 1,
        "status": "completed",
        "updated_at": now,
    }
