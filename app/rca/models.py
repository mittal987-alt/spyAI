"""
app/rca/models.py
Pure-Python dataclasses for the RCA domain. No ORM dependencies.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass
class FeatureEvidence:
    """Statistical evidence for a single feature."""

    feature_name: str
    ks_statistic: float | None = None
    ks_p_value: float | None = None
    psi_score: float | None = None
    wasserstein_distance: float | None = None
    reference_mean: float | None = None
    current_mean: float | None = None
    reference_std: float | None = None
    current_std: float | None = None
    missing_rate_reference: float | None = None
    missing_rate_current: float | None = None
    reference_n: int = 0
    current_n: int = 0
    drift_detected: bool = False
    drift_severity: str = "none"       # none | low | medium | high
    importance_rank: int | None = None  # 1 = most important

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "ks_statistic": self.ks_statistic,
            "ks_p_value": self.ks_p_value,
            "psi_score": self.psi_score,
            "wasserstein_distance": self.wasserstein_distance,
            "reference_mean": self.reference_mean,
            "current_mean": self.current_mean,
            "reference_std": self.reference_std,
            "current_std": self.current_std,
            "missing_rate_reference": self.missing_rate_reference,
            "missing_rate_current": self.missing_rate_current,
            "reference_n": self.reference_n,
            "current_n": self.current_n,
            "drift_detected": self.drift_detected,
            "drift_severity": self.drift_severity,
            "importance_rank": self.importance_rank,
        }


@dataclass
class RootCauseHypothesis:
    """A structured, evidence-backed hypothesis about root cause."""

    hypothesis_id: str
    hypothesis_type: str           # e.g. 'feature_distribution_changed'
    description: str
    confidence: float              # 0.0–1.0, based on evidence weight only
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    affected_features: list[str] = field(default_factory=list)
    recommended_investigations: list[str] = field(default_factory=list)
    recommended_actions: list[str] = field(default_factory=list)
    # Epistemic disclaimer always present
    causation_disclaimer: str = (
        "This is a statistical association, not proven causation. "
        "Further investigation is required to establish causal relationships."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "hypothesis_type": self.hypothesis_type,
            "description": self.description,
            "confidence": round(self.confidence, 3),
            "supporting_evidence": self.supporting_evidence,
            "contradicting_evidence": self.contradicting_evidence,
            "affected_features": self.affected_features,
            "recommended_investigations": self.recommended_investigations,
            "recommended_actions": self.recommended_actions,
            "causation_disclaimer": self.causation_disclaimer,
        }


@dataclass
class RCAReport:
    """Full root cause analysis report for an incident."""

    incident_id: str
    model_name: str
    model_version: str | None
    analysis_timestamp: datetime
    incident_summary: str
    overall_severity: str                              # LOW | MEDIUM | HIGH | CRITICAL
    suspected_root_causes: list[RootCauseHypothesis]
    feature_evidence: list[FeatureEvidence]
    llm_explanation: str                               # AI narrative — always labeled
    llm_provider: str
    llm_model: str
    confidence_note: str                               # Epistemic disclaimer
    affected_features: list[str]
    recommended_investigations: list[str]
    recommended_actions: list[str]
    evidence_completeness: str                         # full | partial | minimal
    contradicting_evidence: list[str]
    timeline_events: list[dict[str, Any]]
    drift_summary: dict[str, Any]                     # aggregate stats

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "analysis_timestamp": self.analysis_timestamp.isoformat(),
            "incident_summary": self.incident_summary,
            "overall_severity": self.overall_severity,
            "suspected_root_causes": [h.to_dict() for h in self.suspected_root_causes],
            "feature_evidence": [e.to_dict() for e in self.feature_evidence],
            "llm_explanation": self.llm_explanation,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "confidence_note": self.confidence_note,
            "affected_features": self.affected_features,
            "recommended_investigations": self.recommended_investigations,
            "recommended_actions": self.recommended_actions,
            "evidence_completeness": self.evidence_completeness,
            "contradicting_evidence": self.contradicting_evidence,
            "timeline_events": self.timeline_events,
            "drift_summary": self.drift_summary,
        }
