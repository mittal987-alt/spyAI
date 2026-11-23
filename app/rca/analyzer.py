"""
app/rca/analyzer.py
Feature-level statistical analysis and hypothesis generation for the RCA engine.
Uses real statistical tests — no synthetic results.
"""
from __future__ import annotations

import logging
import math
import uuid
from typing import Any

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance

from app.diagnostics.drift import calculate_psi
from app.rca.models import FeatureEvidence, RootCauseHypothesis

logger = logging.getLogger(__name__)

# PSI severity thresholds (industry standard)
_PSI_LOW = 0.1
_PSI_MEDIUM = 0.2
_PSI_HIGH = 0.25

# KS p-value threshold for drift detection
_KS_ALPHA = 0.05

# Missing-value increase threshold that triggers a hypothesis
_MISSING_DELTA_THRESHOLD = 0.05


def _safe_float(val: Any) -> float | None:
    """Return float or None; never raises."""
    try:
        f = float(val)
        return None if not math.isfinite(f) else f
    except (TypeError, ValueError):
        return None


def _drift_severity(psi: float | None, ks_stat: float | None) -> str:
    """Map PSI + KS statistic to a severity label."""
    if psi is not None:
        if psi >= _PSI_HIGH:
            return "high"
        if psi >= _PSI_MEDIUM:
            return "medium"
        if psi >= _PSI_LOW:
            return "low"
        return "none"
    # Fallback to KS statistic only
    if ks_stat is not None:
        if ks_stat >= 0.4:
            return "high"
        if ks_stat >= 0.2:
            return "medium"
        if ks_stat >= 0.1:
            return "low"
    return "none"


def analyze_feature_drift(
    reference_data: dict[str, list[float]],
    current_data: dict[str, list[float]],
    feature_importance: dict[str, float] | None = None,
) -> list[FeatureEvidence]:
    """
    Compute statistical drift evidence for each feature present in both datasets.

    Returns a list of FeatureEvidence sorted by drift severity (high → none)
    with importance_rank set according to feature_importance (if provided).
    """
    all_features = set(reference_data) | set(current_data)
    if not all_features:
        return []

    evidence_list: list[FeatureEvidence] = []

    for feat in sorted(all_features):
        ref_raw = reference_data.get(feat, [])
        cur_raw = current_data.get(feat, [])

        ref_arr = np.array([v for v in ref_raw if v is not None and math.isfinite(float(v))], dtype=float)
        cur_arr = np.array([v for v in cur_raw if v is not None and math.isfinite(float(v))], dtype=float)

        ref_n = len(ref_raw)
        cur_n = len(cur_raw)
        missing_ref = (ref_n - len(ref_arr)) / max(ref_n, 1)
        missing_cur = (cur_n - len(cur_arr)) / max(cur_n, 1)

        ev = FeatureEvidence(
            feature_name=feat,
            reference_n=ref_n,
            current_n=cur_n,
            missing_rate_reference=round(missing_ref, 4),
            missing_rate_current=round(missing_cur, 4),
        )

        if len(ref_arr) >= 2 and len(cur_arr) >= 2:
            # KS test
            ks_stat, ks_p = ks_2samp(ref_arr, cur_arr)
            ev.ks_statistic = round(float(ks_stat), 4)
            ev.ks_p_value = round(float(ks_p), 6)

            # Wasserstein distance
            try:
                wd = wasserstein_distance(ref_arr, cur_arr)
                ev.wasserstein_distance = round(float(wd), 4)
            except Exception:
                pass

            # PSI
            try:
                psi_result = calculate_psi(ref_arr, cur_arr)
                # calculate_psi returns {'psi_score': float, 'risk_level': str, 'bins': [...]}
                raw_psi = psi_result.get("psi_score", psi_result.get("psi", 0.0))
                ev.psi_score = round(float(raw_psi), 4)
            except Exception:
                pass

            # Descriptive stats
            ev.reference_mean = round(float(np.mean(ref_arr)), 4)
            ev.current_mean = round(float(np.mean(cur_arr)), 4)
            ev.reference_std = round(float(np.std(ref_arr)), 4)
            ev.current_std = round(float(np.std(cur_arr)), 4)

            # Drift detection
            ev.drift_detected = (ev.ks_p_value is not None and ev.ks_p_value < _KS_ALPHA) or \
                                 (ev.psi_score is not None and ev.psi_score >= _PSI_LOW)
            ev.drift_severity = _drift_severity(ev.psi_score, ev.ks_statistic)
        else:
            # Insufficient data — flag as minimal evidence
            if ref_n == 0 and cur_n == 0:
                ev.drift_severity = "none"
            else:
                ev.drift_severity = "none"
            logger.debug("Insufficient data for feature '%s' (ref=%d, cur=%d)", feat, ref_n, cur_n)

        evidence_list.append(ev)

    # Sort by severity level (high → medium → low → none)
    _sev_order = {"high": 3, "medium": 2, "low": 1, "none": 0}
    evidence_list.sort(key=lambda e: _sev_order.get(e.drift_severity, 0), reverse=True)

    # Assign importance-weighted ranks
    if feature_importance:
        # Features with known importance get extra weight in ranking
        evidence_list.sort(
            key=lambda e: (
                _sev_order.get(e.drift_severity, 0) * 10
                + feature_importance.get(e.feature_name, 0.0)
            ),
            reverse=True,
        )

    for idx, ev in enumerate(evidence_list, start=1):
        ev.importance_rank = idx

    return evidence_list


def generate_hypotheses(
    feature_evidence: list[FeatureEvidence],
    incident_context: dict[str, Any],
) -> list[RootCauseHypothesis]:
    """
    Generate structured, evidence-backed hypotheses from feature analysis.

    Every hypothesis includes:
    - supporting_evidence: specific metrics that support it
    - contradicting_evidence: metrics that argue against it
    - confidence: derived from evidence count + strength (not from an LLM)
    - causation_disclaimer always present
    """
    hypotheses: list[RootCauseHypothesis] = []
    model_name = incident_context.get("model_name", "unknown")
    triggered_by = incident_context.get("triggered_by", "unknown")

    drifted = [e for e in feature_evidence if e.drift_detected]
    high_drift = [e for e in drifted if e.drift_severity == "high"]
    medium_drift = [e for e in drifted if e.drift_severity == "medium"]
    stable = [e for e in feature_evidence if not e.drift_detected]
    total = len(feature_evidence)
    drift_ratio = len(drifted) / max(total, 1)

    # ── Hypothesis 1: Feature distribution changed ──────────────────────────
    if drifted:
        affected = [e.feature_name for e in drifted[:5]]
        support = []
        for e in drifted[:3]:
            if e.psi_score is not None:
                support.append(f"{e.feature_name}: PSI={e.psi_score:.3f} (threshold {_PSI_LOW})")
            if e.ks_p_value is not None:
                support.append(f"{e.feature_name}: KS p-value={e.ks_p_value:.4f} (threshold {_KS_ALPHA})")
        contra = []
        if stable:
            contra.append(
                f"{len(stable)}/{total} features show no statistically significant drift"
            )
        confidence = min(0.95, 0.4 + drift_ratio * 0.5 + len(high_drift) * 0.05)
        hypotheses.append(RootCauseHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type="feature_distribution_changed",
            description=(
                f"{len(drifted)} of {total} features exhibit statistically significant "
                f"distribution shift (PSI/KS test, α={_KS_ALPHA}). "
                f"Highest-impact features: {', '.join(affected[:3])}."
            ),
            confidence=round(confidence, 3),
            supporting_evidence=support,
            contradicting_evidence=contra,
            affected_features=affected,
            recommended_investigations=[
                "Compare raw data distributions for affected features across time windows.",
                "Inspect data ingestion pipeline for schema or encoding changes.",
                "Check whether reference window is still representative of production traffic.",
            ],
            recommended_actions=[
                "Recalibrate feature normalization/scaling statistics.",
                "Trigger targeted retraining on affected features if distribution shift persists.",
                "Alert data engineering team to verify upstream data quality.",
            ],
        ))

    # ── Hypothesis 2: Missing values increased ───────────────────────────────
    missing_increased = [
        e for e in feature_evidence
        if e.missing_rate_reference is not None
        and e.missing_rate_current is not None
        and (e.missing_rate_current - e.missing_rate_reference) >= _MISSING_DELTA_THRESHOLD
    ]
    if missing_increased:
        support = [
            f"{e.feature_name}: missing rate {e.missing_rate_reference:.1%} → {e.missing_rate_current:.1%}"
            for e in missing_increased[:4]
        ]
        confidence = min(0.9, 0.5 + len(missing_increased) * 0.08)
        hypotheses.append(RootCauseHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type="missing_values_increased",
            description=(
                f"{len(missing_increased)} feature(s) show a ≥{_MISSING_DELTA_THRESHOLD:.0%} increase "
                "in missing value rate compared to the reference window, which may impair model predictions."
            ),
            confidence=round(confidence, 3),
            supporting_evidence=support,
            contradicting_evidence=[],
            affected_features=[e.feature_name for e in missing_increased],
            recommended_investigations=[
                "Audit data collection pipeline for recent failures or nullification errors.",
                "Compare missing-value profiles across data sources and ingestion stages.",
            ],
            recommended_actions=[
                "Implement imputation strategy for newly null features.",
                "Add data-quality gate to block records with critical features null.",
            ],
        ))

    # ── Hypothesis 3: Widespread data pipeline anomaly ───────────────────────
    if drift_ratio >= 0.5 and total >= 3:
        support = [
            f"Drift detected in {len(drifted)}/{total} features ({drift_ratio:.0%}) simultaneously",
            "Widespread simultaneous drift is more consistent with an upstream pipeline change than "
            "organic distribution shift of individual features.",
        ]
        contra = [
            "No direct evidence of a pipeline change is available in the provided context.",
            "Simultaneous drift can also occur during genuine population shift events.",
        ]
        confidence = min(0.75, 0.35 + drift_ratio * 0.4)
        hypotheses.append(RootCauseHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type="data_pipeline_anomaly",
            description=(
                f"Simultaneous drift in {len(drifted)}/{total} features ({drift_ratio:.0%}) "
                "is consistent with an upstream data pipeline change, schema migration, or "
                "bulk preprocessing error rather than organic distribution shift."
            ),
            confidence=round(confidence, 3),
            supporting_evidence=support,
            contradicting_evidence=contra,
            affected_features=[e.feature_name for e in drifted[:5]],
            recommended_investigations=[
                "Review data pipeline change logs, ETL job history, and schema version history.",
                "Compare data from alternative ingestion paths or backup sources.",
            ],
            recommended_actions=[
                "Engage data engineering team to audit recent pipeline deployments.",
                "Roll back or shadow-test with pre-change pipeline if reproducible.",
            ],
        ))

    # ── Hypothesis 4: Model staleness / concept drift ────────────────────────
    model_version = incident_context.get("model_version")
    if high_drift and model_version:
        support = [
            f"Model version '{model_version}' is deployed while {len(high_drift)} feature(s) show high PSI drift.",
            "High-severity drift suggests the training distribution no longer matches production.",
        ]
        contra = [
            "Model version alone does not establish staleness — retraining timing and performance metrics are needed.",
        ]
        confidence = round(min(0.65, 0.3 + len(high_drift) * 0.07), 3)
        hypotheses.append(RootCauseHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type="model_staleness",
            description=(
                f"Model '{model_name}' (version: {model_version}) may be suffering from concept drift. "
                f"{len(high_drift)} feature(s) exhibit high-severity distribution shift relative to training data."
            ),
            confidence=confidence,
            supporting_evidence=support,
            contradicting_evidence=contra,
            affected_features=[e.feature_name for e in high_drift[:5]],
            recommended_investigations=[
                "Compare current feature distributions against model's original training data distributions.",
                "Evaluate model accuracy, AUC, or RMSE on recently labelled production samples.",
            ],
            recommended_actions=[
                "Schedule retraining with a refreshed training window covering recent production data.",
                "Consider online learning or periodic fine-tuning if distribution evolves continuously.",
            ],
        ))

    # ── Hypothesis 5: Prediction distribution shifted ────────────────────────
    if "performance" in triggered_by.lower() or "prediction" in triggered_by.lower():
        hypotheses.append(RootCauseHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type="prediction_distribution_shifted",
            description=(
                "Alert was triggered by a performance or prediction-related signal. "
                "The model's output distribution may have shifted independently of input features, "
                "possibly due to label shift, threshold miscalibration, or class imbalance changes."
            ),
            confidence=0.45,
            supporting_evidence=[
                f"Incident triggered_by='{triggered_by}' indicates a prediction or performance signal.",
            ],
            contradicting_evidence=[
                "Without ground-truth labels or prediction logs, this remains speculative.",
            ],
            affected_features=[],
            recommended_investigations=[
                "Collect ground-truth labels and compare predicted vs. actual label distributions.",
                "Inspect model calibration plots (reliability diagrams) on recent data.",
            ],
            recommended_actions=[
                "Recalibrate prediction thresholds based on recent labeled samples.",
                "If class imbalance shifted, retrain with reweighted or resampled data.",
            ],
        ))

    # ── Hypothesis 6: Input schema changed ───────────────────────────────────
    ref_features = set(reference_data.keys()) if isinstance(incident_context.get("reference_features"), set) else set()
    cur_features = set(current_data.keys()) if isinstance(incident_context.get("current_features"), set) else set()
    new_features = cur_features - ref_features
    missing_features = ref_features - cur_features
    reference_data = incident_context.get("_ref_keys", set())
    current_data_keys = incident_context.get("_cur_keys", set())
    new_features2 = current_data_keys - reference_data  # type: ignore[operator]
    missing_features2 = reference_data - current_data_keys  # type: ignore[operator]

    if new_features2 or missing_features2:
        support = []
        if new_features2:
            support.append(f"New features present in current data not in reference: {list(new_features2)[:5]}")
        if missing_features2:
            support.append(f"Features in reference missing from current data: {list(missing_features2)[:5]}")
        hypotheses.append(RootCauseHypothesis(
            hypothesis_id=str(uuid.uuid4()),
            hypothesis_type="schema_change",
            description=(
                "The feature schema appears to have changed between the reference and current windows. "
                f"{len(new_features2)} new feature(s) and {len(missing_features2)} missing feature(s) detected."
            ),
            confidence=0.85,
            supporting_evidence=support,
            contradicting_evidence=[],
            affected_features=list(new_features2 | missing_features2)[:5],
            recommended_investigations=[
                "Confirm intentional schema migration vs. accidental column drop/rename.",
                "Review data contract documentation and versioning.",
            ],
            recommended_actions=[
                "Update model serving layer to handle new schema.",
                "If unintentional, roll back upstream producer to previous schema.",
            ],
        ))

    # Sort by confidence descending
    hypotheses.sort(key=lambda h: h.confidence, reverse=True)
    return hypotheses


def compute_overall_severity(feature_evidence: list[FeatureEvidence]) -> str:
    """Derive overall incident severity from feature evidence."""
    if not feature_evidence:
        return "LOW"
    high = sum(1 for e in feature_evidence if e.drift_severity == "high")
    medium = sum(1 for e in feature_evidence if e.drift_severity == "medium")
    total = len(feature_evidence)
    drift_ratio = (high + medium) / max(total, 1)

    if high >= 3 or drift_ratio >= 0.6:
        return "CRITICAL"
    if high >= 1 or drift_ratio >= 0.3:
        return "HIGH"
    if medium >= 1 or drift_ratio >= 0.1:
        return "MEDIUM"
    return "LOW"
