"""
tests/test_rca_engine.py
Phase 3 — Root Cause Analysis Engine tests.

Tests:
- Incident CRUD lifecycle
- Feature-level statistical analysis (known drift injection)
- Hypothesis generation (correct types detected)
- LLM explainer heuristic fallback
- Full quick_analyze pipeline via API
- False-positive / insufficient-data edge cases
- Timeline event recording
- Dependencies management
"""
from __future__ import annotations

import math
import uuid
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.rca import store as rca_store
from app.rca.analyzer import analyze_feature_drift, compute_overall_severity, generate_hypotheses
from app.rca.llm_explainer import generate_rca_explanation
from app.rca.models import FeatureEvidence

client = TestClient(app)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """
    Point the RCA store at a fresh temp DB for every test by patching
    the module-level RCA_DB_PATH. All store functions default to RCA_DB_PATH
    so patching it once is sufficient — no lambda wrapping needed.
    """
    db_path = tmp_path / "test_rca.db"
    monkeypatch.setattr(rca_store, "RCA_DB_PATH", db_path)
    rca_store.initialize_db(db_path)
    yield db_path


def _make_incident(model="fraud_model", severity="HIGH"):
    r = client.post("/api/v1/rca/incidents", json={
        "model_name": model, "severity": severity, "triggered_by": "drift_alert",
    })
    assert r.status_code == 201
    return r.json()


# ── Incident CRUD ─────────────────────────────────────────────────────────────

def test_create_incident():
    r = client.post("/api/v1/rca/incidents", json={
        "model_name": "credit_model",
        "model_version": "v2.1",
        "severity": "HIGH",
        "triggered_by": "drift_alert",
        "tags": ["production", "feature-drift"],
    })
    assert r.status_code == 201
    data = r.json()
    assert data["model_name"] == "credit_model"
    assert data["status"] == "open"
    assert data["severity"] == "HIGH"
    assert "incident_id" in data
    assert "production" in data["tags"]


def test_list_incidents_empty():
    r = client.get("/api/v1/rca/incidents")
    assert r.status_code == 200
    assert r.json()["total"] == 0
    assert r.json()["incidents"] == []


def test_list_incidents_filtering():
    _make_incident("model_a", "HIGH")
    _make_incident("model_b", "LOW")
    r = client.get("/api/v1/rca/incidents?severity=HIGH")
    assert r.status_code == 200
    incidents = r.json()["incidents"]
    assert all(i["severity"] == "HIGH" for i in incidents)


def test_get_incident_not_found():
    r = client.get("/api/v1/rca/incidents/nonexistent-id")
    assert r.status_code == 404


def test_acknowledge_incident():
    inc = _make_incident()
    r = client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/acknowledge",
                    params={"assigned_to": "alice@example.com"})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "acknowledged"
    assert data["assigned_to"] == "alice@example.com"


def test_resolve_incident():
    inc = _make_incident()
    r = client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/resolve",
                    json={"resolution_summary": "Retrained model with refreshed data."})
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "resolved"
    assert "Retrained" in data["resolution_summary"]
    assert data["resolved_at"] is not None


def test_update_status_invalid():
    inc = _make_incident()
    r = client.patch(f"/api/v1/rca/incidents/{inc['incident_id']}/status",
                     json={"status": "flying"})
    assert r.status_code == 422


# ── Feature Analysis ──────────────────────────────────────────────────────────

def test_analyze_known_drift():
    """Feature 'age' has strong injected drift; 'income' is stable."""
    rng = np.random.default_rng(42)
    reference = {
        "age": rng.normal(35, 5, 500).tolist(),
        "income": rng.normal(50000, 10000, 500).tolist(),
    }
    current = {
        "age": rng.normal(55, 8, 500).tolist(),   # large shift
        "income": rng.normal(50500, 10200, 500).tolist(),  # stable
    }
    evidence = analyze_feature_drift(reference, current)
    age_ev = next(e for e in evidence if e.feature_name == "age")
    income_ev = next(e for e in evidence if e.feature_name == "income")

    assert age_ev.drift_detected is True
    assert age_ev.drift_severity in ("medium", "high")
    assert age_ev.ks_statistic is not None and age_ev.ks_statistic > 0.3
    assert income_ev.drift_detected is False or income_ev.drift_severity in ("none", "low")


def test_analyze_missing_values():
    """Missing value rate increase should be captured."""
    reference = {"score": [1.0, 2.0, 3.0, 4.0, 5.0]}
    current = {"score": [None, None, None, 4.0, 5.0]}  # 60% missing now
    evidence = analyze_feature_drift(reference, current)
    ev = next(e for e in evidence if e.feature_name == "score")
    assert ev.missing_rate_current >= 0.5
    assert ev.missing_rate_reference == 0.0


def test_analyze_empty_data():
    """Empty datasets should return empty evidence without crashing."""
    evidence = analyze_feature_drift({}, {})
    assert evidence == []


def test_analyze_insufficient_data():
    """Single-value arrays should not crash — returns evidence with drift_severity='none'."""
    reference = {"x": [1.0]}
    current = {"x": [100.0]}
    evidence = analyze_feature_drift(reference, current)
    assert len(evidence) == 1
    # No crash — insufficient data handled gracefully
    assert evidence[0].feature_name == "x"


def test_importance_ranking():
    """Feature importance should influence ranking even if PSI is equal."""
    rng = np.random.default_rng(1)
    reference = {f: rng.normal(0, 1, 200).tolist() for f in ["a", "b", "c"]}
    current = {f: rng.normal(1, 1, 200).tolist() for f in ["a", "b", "c"]}
    importance = {"c": 0.9, "a": 0.1, "b": 0.5}
    evidence = analyze_feature_drift(reference, current, importance)
    # 'c' should be ranked 1 due to high importance
    assert evidence[0].feature_name == "c"
    assert evidence[0].importance_rank == 1


# ── Hypothesis Generation ─────────────────────────────────────────────────────

def test_hypothesis_feature_distribution_changed():
    rng = np.random.default_rng(99)
    reference = {"feat_a": rng.normal(10, 1, 300).tolist()}
    current = {"feat_a": rng.normal(20, 2, 300).tolist()}
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "test", "triggered_by": "drift_alert"})
    types = [h.hypothesis_type for h in hyps]
    assert "feature_distribution_changed" in types


def test_hypothesis_missing_values():
    reference = {"feat": [1.0] * 100}
    current = {"feat": [None] * 20 + [1.0] * 80}  # 20% missing increase
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "m", "triggered_by": "manual"})
    types = [h.hypothesis_type for h in hyps]
    assert "missing_values_increased" in types


def test_hypothesis_widespread_drift_pipeline():
    """≥50% features drifting should trigger pipeline_anomaly hypothesis."""
    rng = np.random.default_rng(7)
    reference = {f"f{i}": rng.normal(0, 1, 100).tolist() for i in range(6)}
    current = {f"f{i}": rng.normal(5, 1, 100).tolist() for i in range(6)}
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "m", "triggered_by": "drift_alert"})
    types = [h.hypothesis_type for h in hyps]
    assert "data_pipeline_anomaly" in types


def test_hypothesis_no_drift_no_feature_distribution_hyp():
    """Stable features should not trigger feature_distribution_changed."""
    rng = np.random.default_rng(42)
    reference = {"stable": rng.normal(0, 1, 500).tolist()}
    current = {"stable": rng.normal(0, 1, 500).tolist()}
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "m", "triggered_by": "manual"})
    types = [h.hypothesis_type for h in hyps]
    assert "feature_distribution_changed" not in types


def test_hypothesis_confidence_between_0_and_1():
    rng = np.random.default_rng(42)
    reference = {f"f{i}": rng.normal(0, 1, 100).tolist() for i in range(4)}
    current = {f"f{i}": rng.normal(3, 1, 100).tolist() for i in range(4)}
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "m", "triggered_by": "alert"})
    for h in hyps:
        assert 0.0 <= h.confidence <= 1.0, f"Confidence out of range: {h.confidence}"
        assert h.causation_disclaimer  # always present


def test_hypothesis_always_has_disclaimer():
    rng = np.random.default_rng(1)
    reference = {"x": rng.normal(0, 1, 100).tolist()}
    current = {"x": rng.normal(5, 1, 100).tolist()}
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "m", "triggered_by": "manual"})
    for h in hyps:
        assert "causation" in h.causation_disclaimer.lower()


# ── Severity Classification ───────────────────────────────────────────────────

def test_severity_critical_many_high_features():
    evidence = [
        FeatureEvidence("a", drift_detected=True, drift_severity="high"),
        FeatureEvidence("b", drift_detected=True, drift_severity="high"),
        FeatureEvidence("c", drift_detected=True, drift_severity="high"),
        FeatureEvidence("d", drift_detected=False, drift_severity="none"),
    ]
    assert compute_overall_severity(evidence) == "CRITICAL"


def test_severity_low_no_drift():
    evidence = [FeatureEvidence("a", drift_detected=False, drift_severity="none")]
    assert compute_overall_severity(evidence) == "LOW"


def test_severity_empty_evidence():
    assert compute_overall_severity([]) == "LOW"


# ── LLM Explainer ─────────────────────────────────────────────────────────────

def test_heuristic_explainer_no_drift():
    result = generate_rca_explanation(
        {"model_name": "m", "triggered_by": "manual"},
        [],
        [],
        provider="heuristic",
    )
    assert "explanation" in result
    assert result["provider"] == "heuristic"
    assert "confidence_note" in result
    # Disclaimer must be in the explanation
    assert "association" in result["explanation"].lower() or "causation" in result["explanation"].lower()


def test_heuristic_explainer_with_drift():
    rng = np.random.default_rng(5)
    reference = {"age": rng.normal(30, 5, 200).tolist()}
    current = {"age": rng.normal(55, 8, 200).tolist()}
    evidence = analyze_feature_drift(reference, current)
    hyps = generate_hypotheses(evidence, {"model_name": "m", "triggered_by": "drift_alert"})
    result = generate_rca_explanation(
        {"model_name": "loan_model", "triggered_by": "drift_alert"},
        evidence, hyps, provider="heuristic",
    )
    assert "loan_model" in result["explanation"]
    assert result["provider"] == "heuristic"


# ── Full API Pipeline ─────────────────────────────────────────────────────────

def _drift_payload():
    rng = np.random.default_rng(42)
    return {
        "model_name": "risk_scorer",
        "model_version": "v3.0",
        "triggered_by": "drift_alert",
        "severity": "HIGH",
        "reference_data": {
            "age": rng.normal(35, 5, 300).tolist(),
            "credit_score": rng.normal(700, 50, 300).tolist(),
            "income": rng.normal(60000, 10000, 300).tolist(),
        },
        "current_data": {
            "age": rng.normal(55, 10, 300).tolist(),
            "credit_score": rng.normal(600, 80, 300).tolist(),
            "income": rng.normal(61000, 10200, 300).tolist(),
        },
        "provider": "heuristic",
    }


def test_quick_analyze_full_pipeline():
    r = client.post("/api/v1/rca/analyze", json=_drift_payload())
    assert r.status_code == 200
    data = r.json()
    assert "incident" in data
    assert "report" in data
    report = data["report"]
    assert report["model_name"] == "risk_scorer"
    assert report["overall_severity"] in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    assert isinstance(report["suspected_root_causes"], list)
    assert isinstance(report["feature_evidence"], list)
    assert len(report["feature_evidence"]) == 3
    assert report["evidence_completeness"] == "full"
    assert "explanation" in report or "llm_explanation" in report


def test_quick_analyze_drifted_features_detected():
    r = client.post("/api/v1/rca/analyze", json=_drift_payload())
    report = r.json()["report"]
    # age and credit_score were injected with strong drift
    drifted_names = [e["feature_name"] for e in report["feature_evidence"] if e["drift_detected"]]
    assert "age" in drifted_names or "credit_score" in drifted_names


def test_quick_analyze_has_hypotheses():
    r = client.post("/api/v1/rca/analyze", json=_drift_payload())
    report = r.json()["report"]
    causes = report["suspected_root_causes"]
    assert len(causes) >= 1
    for cause in causes:
        assert "confidence" in cause
        assert 0.0 <= cause["confidence"] <= 1.0
        assert "causation_disclaimer" in cause
        assert "supporting_evidence" in cause


def test_analyze_incident_endpoint():
    inc = _make_incident("fraud_detector", "MEDIUM")
    rng = np.random.default_rng(10)
    payload = {
        "reference_data": {"x": rng.normal(0, 1, 200).tolist()},
        "current_data": {"x": rng.normal(5, 1, 200).tolist()},
        "provider": "heuristic",
    }
    r = client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/analyze", json=payload)
    assert r.status_code == 200
    report = r.json()
    assert report["incident_id"] == inc["incident_id"]


def test_get_report_after_analyze():
    inc = _make_incident()
    rng = np.random.default_rng(1)
    client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/analyze", json={
        "reference_data": {"v": rng.normal(0, 1, 100).tolist()},
        "current_data": {"v": rng.normal(5, 1, 100).tolist()},
        "provider": "heuristic",
    })
    r = client.get(f"/api/v1/rca/incidents/{inc['incident_id']}/report")
    assert r.status_code == 200
    assert r.json()["incident_id"] == inc["incident_id"]


def test_get_report_before_analyze_returns_404():
    inc = _make_incident()
    r = client.get(f"/api/v1/rca/incidents/{inc['incident_id']}/report")
    assert r.status_code == 404


def test_analyze_empty_data_minimal_completeness():
    r = client.post("/api/v1/rca/analyze", json={
        "model_name": "minimal_model",
        "reference_data": {},
        "current_data": {},
        "provider": "heuristic",
    })
    assert r.status_code == 200
    report = r.json()["report"]
    assert report["evidence_completeness"] == "minimal"
    assert report["feature_evidence"] == []


# ── Timeline ──────────────────────────────────────────────────────────────────

def test_timeline_records_events():
    inc = _make_incident()
    r = client.get(f"/api/v1/rca/incidents/{inc['incident_id']}/timeline")
    assert r.status_code == 200
    events = r.json()["events"]
    # At minimum, incident_created event should be there
    assert any(e["event_type"] == "incident_created" for e in events)


def test_timeline_grows_with_lifecycle():
    inc = _make_incident()
    client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/acknowledge")
    r = client.get(f"/api/v1/rca/incidents/{inc['incident_id']}/timeline")
    types = [e["event_type"] for e in r.json()["events"]]
    assert "incident_created" in types
    assert any("acknowledged" in t for t in types)


# ── Dependencies ──────────────────────────────────────────────────────────────

def test_set_and_get_dependencies():
    inc = _make_incident()
    payload = {
        "upstream": ["data_pipeline_v2", "feature_store_prod"],
        "downstream": ["risk_api", "fraud_dashboard"],
        "related_incidents": [],
    }
    r = client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/dependencies", json=payload)
    assert r.status_code == 200
    deps = r.json()
    assert deps["upstream"] == ["data_pipeline_v2", "feature_store_prod"]
    assert "risk_api" in deps["downstream"]


def test_get_dependencies_empty():
    inc = _make_incident()
    r = client.get(f"/api/v1/rca/incidents/{inc['incident_id']}/dependencies")
    assert r.status_code == 200
    assert r.json()["upstream"] == []


# ── Dashboard ─────────────────────────────────────────────────────────────────

def test_dashboard_stats():
    _make_incident("model_a", "CRITICAL")
    _make_incident("model_b", "HIGH")
    r = client.get("/api/v1/rca/dashboard")
    assert r.status_code == 200
    data = r.json()
    assert data["total_incidents"] == 2
    assert data["open_incidents"] == 2
    assert data["critical_count"] == 1
    assert isinstance(data["top_affected_models"], list)
    assert isinstance(data["recent_incidents"], list)


# ── Error cases ───────────────────────────────────────────────────────────────

def test_analyze_nonexistent_incident():
    r = client.post("/api/v1/rca/incidents/does-not-exist/analyze", json={
        "reference_data": {"x": [1.0]},
        "current_data": {"x": [2.0]},
    })
    assert r.status_code == 404


def test_acknowledge_nonexistent_incident():
    r = client.post("/api/v1/rca/incidents/does-not-exist/acknowledge")
    assert r.status_code == 404


def test_resolve_missing_summary_validation():
    inc = _make_incident()
    r = client.post(f"/api/v1/rca/incidents/{inc['incident_id']}/resolve",
                    json={"resolution_summary": ""})
    assert r.status_code == 422  # min_length=1 violated
