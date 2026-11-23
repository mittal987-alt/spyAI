"""
app/rca/engine.py
Top-level orchestrator — ties together store, analyzer, and llm_explainer
to produce a complete RCAReport for an incident.
"""
from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from app.rca.analyzer import (
    analyze_feature_drift,
    compute_overall_severity,
    generate_hypotheses,
)
from app.rca.llm_explainer import CONFIDENCE_NOTE, generate_rca_explanation
from app.rca.models import RCAReport
from app.rca.store import (
    get_incident,
    save_rca_report,
    update_incident_status,
)

logger = logging.getLogger(__name__)


def run_rca(
    incident_id: str,
    reference_data: dict[str, list[float]],
    current_data: dict[str, list[float]],
    feature_importance: dict[str, float] | None = None,
    provider: str = "heuristic",
    model: str | None = None,
) -> dict[str, Any]:
    """
    Full RCA pipeline:
    1. Load incident from store.
    2. Analyse feature drift.
    3. Generate hypotheses.
    4. Generate LLM explanation.
    5. Determine severity.
    6. Persist report.
    7. Update incident status to 'investigating'.

    Returns the serialised RCAReport dict.
    """
    incident = get_incident(incident_id)
    if not incident:
        raise ValueError(f"Incident '{incident_id}' not found.")

    # Determine evidence completeness
    total_features = len(set(reference_data) | set(current_data))
    if total_features == 0:
        evidence_completeness = "minimal"
    elif total_features < 3:
        evidence_completeness = "partial"
    else:
        evidence_completeness = "full"

    # 1. Feature-level analysis
    feature_evidence = analyze_feature_drift(
        reference_data, current_data, feature_importance
    )

    # 2. Hypothesis generation
    incident_context = {
        **incident,
        "_ref_keys": set(reference_data.keys()),
        "_cur_keys": set(current_data.keys()),
    }
    hypotheses = generate_hypotheses(feature_evidence, incident_context)

    # 3. Overall severity
    severity = compute_overall_severity(feature_evidence)

    # 4. LLM narrative
    llm_result = generate_rca_explanation(
        incident_context, feature_evidence, hypotheses,
        provider=provider, model=model,
    )

    # 5. Collect aggregate stats
    drifted = [e for e in feature_evidence if e.drift_detected]
    drift_summary = {
        "total_features": len(feature_evidence),
        "drifted_features": len(drifted),
        "high_severity": sum(1 for e in feature_evidence if e.drift_severity == "high"),
        "medium_severity": sum(1 for e in feature_evidence if e.drift_severity == "medium"),
        "low_severity": sum(1 for e in feature_evidence if e.drift_severity == "low"),
        "drift_ratio": round(len(drifted) / max(len(feature_evidence), 1), 3),
        "evidence_completeness": evidence_completeness,
    }

    # 6. Build report
    affected_features = list({f for h in hypotheses for f in h.affected_features})
    all_investigations = list({inv for h in hypotheses for inv in h.recommended_investigations})
    all_actions = list({act for h in hypotheses for act in h.recommended_actions})
    all_contradicting = list({c for h in hypotheses for c in h.contradicting_evidence})

    if not feature_evidence:
        incident_summary = (
            f"No feature data was provided for model '{incident['model_name']}'. "
            "Insufficient evidence to perform distribution analysis."
        )
    elif not drifted:
        incident_summary = (
            f"Analysis of {len(feature_evidence)} feature(s) for model "
            f"'{incident['model_name']}' found no statistically significant drift. "
            "The triggered alert may warrant further investigation of non-distribution factors."
        )
    else:
        top = drifted[0].feature_name
        incident_summary = (
            f"Model '{incident['model_name']}' shows distribution drift in "
            f"{len(drifted)}/{len(feature_evidence)} features. "
            f"Most-affected feature: '{top}'. "
            f"Overall severity: {severity}. "
            f"{len(hypotheses)} hypothesis(es) generated from statistical evidence."
        )

    report = RCAReport(
        incident_id=incident_id,
        model_name=incident["model_name"],
        model_version=incident.get("model_version"),
        analysis_timestamp=datetime.now(UTC),
        incident_summary=incident_summary,
        overall_severity=severity,
        suspected_root_causes=hypotheses,
        feature_evidence=feature_evidence,
        llm_explanation=llm_result["explanation"],
        llm_provider=llm_result["provider"],
        llm_model=llm_result["model"],
        confidence_note=CONFIDENCE_NOTE,
        affected_features=affected_features,
        recommended_investigations=all_investigations,
        recommended_actions=all_actions,
        evidence_completeness=evidence_completeness,
        contradicting_evidence=all_contradicting,
        timeline_events=[],  # filled from store after save
        drift_summary=drift_summary,
    )

    report_dict = report.to_dict()

    # 7. Persist and update incident
    save_rca_report(incident_id, report_dict)
    update_incident_status(incident_id, "investigating")

    return report_dict
