"""
tests/test_recovery_engine.py
Tests for Phase 5 — Autonomous Model Recovery and Experimentation Engine.

Verifies:
1. Experiment creation and tracking.
2. Reproducibility across runs with identical random seeds.
3. Multi-model training (Logistic Regression, Random Forest, PyTorch MLP).
4. Corrupted dataset rejection.
5. Champion vs Challenger comparison and metric deltas.
6. Recovery decision thresholds (PASS, FAIL, NEEDS_HUMAN_REVIEW).
7. Deployment safety gates (smoke tests, production human approval enforcement).
8. Emergency rollback to previous champion.
9. FastAPI router endpoints.
"""
from __future__ import annotations

import concurrent.futures
from pathlib import Path
import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.registry import initialize_registry_db, register_model
from app.recovery.comparator import compare_champion_vs_challenger
from app.recovery.decision import evaluate_recovery_decision
from app.recovery.lifecycle import (
    promote_model_lifecycle,
    rollback_production_model,
    run_model_smoke_test,
)
from app.recovery.models import (
    AcceptanceThresholds,
    DatasetReference,
    ExperimentConfig,
    TrainingHyperparameters,
)
from app.recovery.tracker import (
    create_experiment,
    get_run,
    initialize_experiments_db,
    list_deployments,
    list_runs,
)
from app.recovery.trainer import set_seed, train_candidate_model

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_recovery_dbs(tmp_path, monkeypatch):
    """Isolate experiments and registry databases for tests."""
    exp_db = tmp_path / "test_experiments.db"
    reg_db = tmp_path / "test_registry.db"
    models_dir = tmp_path / "models"

    import app.models.registry as reg_mod
    import app.recovery.lifecycle as life_mod
    import app.recovery.tracker as track_mod

    monkeypatch.setattr(track_mod, "EXPERIMENTS_DB_PATH", exp_db)
    monkeypatch.setattr(reg_mod, "REGISTRY_DB_PATH", reg_db)

    initialize_experiments_db(exp_db)
    initialize_registry_db(reg_db)
    yield (exp_db, reg_db, models_dir)


def _make_config(
    algorithm="logistic_regression",
    task="classification",
    seed=42,
    model_name="fraud_model",
) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_id="exp-test-01",
        experiment_name="Recovery Benchmark",
        model_name=model_name,
        task_type=task,
        algorithm=algorithm,
        dataset=DatasetReference(
            dataset_name="synthetic_audit",
            row_count=500,
            feature_count=8,
        ),
        hyperparameters=TrainingHyperparameters(epochs=5, regularization_c=1.0),
        random_seed=seed,
        created_at="2026-11-21T00:00:00Z",
    )


# -----------------------------------------------------------------------------
# 1. Reproducibility & Multi-Model Training Tests
# -----------------------------------------------------------------------------

def test_training_reproducibility():
    """Two identical configs with same seed must produce identical accuracy and F1."""
    cfg1 = _make_config(seed=123)
    cfg2 = _make_config(seed=123)

    res1 = train_candidate_model(cfg1)
    res2 = train_candidate_model(cfg2)

    assert res1["status"] == "completed"
    assert res2["status"] == "completed"
    assert res1["metrics"]["accuracy"] == res2["metrics"]["accuracy"]
    assert res1["metrics"]["f1_score"] == res2["metrics"]["f1_score"]


def test_random_forest_training():
    cfg = _make_config(algorithm="random_forest_classifier")
    res = train_candidate_model(cfg)
    assert res["status"] == "completed"
    assert "accuracy" in res["metrics"]
    assert res["model_size_kb"] > 0.0


def test_pytorch_mlp_training():
    cfg = _make_config(algorithm="pytorch_mlp")
    res = train_candidate_model(cfg)
    assert res["status"] == "completed"
    assert res["metrics"]["accuracy"] > 0.0


def test_corrupted_dataset_rejected():
    """Training on dataset containing NaN values must fail safely with an error."""
    cfg = _make_config()
    X = np.array([[1.0, 2.0], [np.nan, 4.0], [5.0, 6.0]])
    y = np.array([0, 1, 0])
    res = train_candidate_model(cfg, X=X, y=y)
    assert res["status"] == "failed"
    assert "Corrupted dataset" in res["error_message"]


# -----------------------------------------------------------------------------
# 2. Champion vs Challenger Comparison Tests
# -----------------------------------------------------------------------------

def test_champion_challenger_comparison():
    champ_metrics = {"accuracy": 0.85, "precision": 0.84, "recall": 0.83, "f1_score": 0.835, "latency_p95_ms": 12.0}
    chal_metrics = {"accuracy": 0.89, "precision": 0.88, "recall": 0.87, "f1_score": 0.875, "latency_p95_ms": 13.0}

    comp = compare_champion_vs_challenger(
        model_name="churn_model",
        champion_id="mod-v1",
        champion_version="v1.0",
        champion_metrics=champ_metrics,
        challenger_id="mod-v2",
        challenger_version="v2.0",
        challenger_metrics=chal_metrics,
    )

    assert comp.metric_deltas["accuracy_delta"] == 0.04
    assert comp.metric_deltas["f1_score_delta"] == 0.04
    assert "Candidate outperforms" in comp.recommendation


# -----------------------------------------------------------------------------
# 3. Recovery Decision Engine Tests
# -----------------------------------------------------------------------------

def test_decision_pass_when_better():
    champ_metrics = {"accuracy": 0.80, "f1_score": 0.80, "latency_p95_ms": 10.0}
    chal_metrics = {"accuracy": 0.86, "f1_score": 0.85, "latency_p95_ms": 11.0}

    comp = compare_champion_vs_challenger(
        model_name="pricing_model",
        champion_id="c1",
        champion_version="v1",
        champion_metrics=champ_metrics,
        challenger_id="c2",
        challenger_version="v2",
        challenger_metrics=chal_metrics,
    )

    decision = evaluate_recovery_decision(comp)
    assert decision.status == "PASS"
    assert decision.is_eligible_for_staging is True


def test_decision_fail_when_regressed():
    champ_metrics = {"accuracy": 0.85, "f1_score": 0.85, "latency_p95_ms": 10.0}
    chal_metrics = {"accuracy": 0.75, "f1_score": 0.72, "latency_p95_ms": 10.5}

    comp = compare_champion_vs_challenger(
        model_name="pricing_model",
        champion_id="c1",
        champion_version="v1",
        champion_metrics=champ_metrics,
        challenger_id="c2",
        challenger_version="v2",
        challenger_metrics=chal_metrics,
    )

    decision = evaluate_recovery_decision(comp)
    assert decision.status == "FAIL"
    assert decision.is_eligible_for_staging is False


def test_decision_human_review_on_latency_spike():
    champ_metrics = {"accuracy": 0.85, "f1_score": 0.85, "latency_p95_ms": 10.0}
    # 50% latency increase (violates max 20% threshold)
    chal_metrics = {"accuracy": 0.89, "f1_score": 0.88, "latency_p95_ms": 15.0}

    comp = compare_champion_vs_challenger(
        model_name="pricing_model",
        champion_id="c1",
        champion_version="v1",
        champion_metrics=champ_metrics,
        challenger_id="c2",
        challenger_version="v2",
        challenger_metrics=chal_metrics,
    )

    decision = evaluate_recovery_decision(comp, AcceptanceThresholds(max_latency_increase_pct=20.0))
    assert decision.status == "NEEDS_HUMAN_REVIEW"
    assert decision.requires_human_approval is True


# -----------------------------------------------------------------------------
# 4. Lifecycle & Deployment Safety Tests
# -----------------------------------------------------------------------------

def test_production_deployment_requires_human_approval():
    """Promoting directly to production without approved_by must raise PermissionError."""
    reg = register_model(name="loan_model", version="v1.0.0", stage="staging")
    model_id = reg["model_id"]

    with pytest.raises(PermissionError) as exc_info:
        promote_model_lifecycle(model_id=model_id, target_stage="production", approved_by=None)

    assert "explicit human approval" in str(exc_info.value)


def test_production_deployment_succeeds_with_approval():
    reg = register_model(name="loan_model", version="v1.0.0", stage="staging")
    model_id = reg["model_id"]

    record = promote_model_lifecycle(
        model_id=model_id,
        target_stage="production",
        approved_by="lead_mlops_engineer",
        notes="Q4 validation approved",
    )
    assert record.status == "deployed"
    assert record.approved_by == "lead_mlops_engineer"


def test_smoke_test_execution():
    res = run_model_smoke_test(None)
    assert res.passed is True
    assert res.output_shape_valid is True


def test_rollback_production_model():
    """Verify emergency rollback deactivates degraded model and re-promotes previous champion."""
    # 1. Deploy Champion v1
    m1 = register_model(name="risk_scorer", version="v1.0", stage="staging")
    promote_model_lifecycle(m1["model_id"], "production", approved_by="admin")

    # 2. Deploy Challenger v2 (which will later exhibit drift)
    m2 = register_model(name="risk_scorer", version="v2.0", stage="staging")
    promote_model_lifecycle(m2["model_id"], "production", approved_by="admin")

    # 3. Emergency rollback
    rb_record = rollback_production_model(
        model_name="risk_scorer",
        reason="Severe drift and accuracy drop observed in production.",
        operator="oncall_sre",
    )

    assert rb_record.status == "rolled_back"
    assert rb_record.model_id == m1["model_id"]
    assert rb_record.rollback_target_model_id == m2["model_id"]

    # Deployment history should show rollback
    deps = list_deployments(model_name="risk_scorer")
    assert any(d["status"] == "rolled_back" for d in deps)


def test_concurrent_experiments_execution():
    """Verify that multiple experiments can be trained concurrently without database locking."""
    cfg1 = _make_config(seed=101, model_name="concurrent_m1")
    cfg2 = _make_config(seed=202, model_name="concurrent_m2")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        f1 = executor.submit(train_candidate_model, cfg1)
        f2 = executor.submit(train_candidate_model, cfg2)
        res1 = f1.result()
        res2 = f2.result()

    assert res1["status"] == "completed"
    assert res2["status"] == "completed"
    assert res1["run_id"] != res2["run_id"]


def test_artifact_persistence_and_inference_verification():
    """Verify that persisted model artifacts can be loaded and produce valid predictions."""
    cfg = _make_config(seed=42, model_name="persisted_model")
    res = train_candidate_model(cfg)

    assert res["artifact_uri"] is not None
    assert Path(res["artifact_uri"]).exists()

    loaded_model = joblib.load(res["artifact_uri"])
    dummy_input = np.random.normal(0, 1, (5, 8))
    preds = loaded_model.predict(dummy_input)
    assert len(preds) == 5


def test_rejected_candidate_lifecycle():
    """Verify that an unsatisfactory candidate can be formally marked as rejected in the lifecycle registry."""
    reg = register_model(name="loan_risk", version="v0.9-faulty", stage="development")
    model_id = reg["model_id"]

    updated = promote_model_lifecycle(model_id=model_id, target_stage="rejected", notes="Failed accuracy floor")
    assert updated.target_stage == "rejected"


def test_canary_smoke_test_with_actual_model_artifact():
    """Execute smoke test on real serialized artifact to verify deserialization and latency."""
    cfg = _make_config(seed=999, model_name="canary_model")
    run_res = train_candidate_model(cfg)

    smoke = run_model_smoke_test(run_res["artifact_uri"])
    assert smoke.passed is True
    assert smoke.output_shape_valid is True
    assert smoke.latency_ms > 0
    assert smoke.null_output_count == 0


def test_failed_training_on_invalid_hyperparameters():
    """Verify that invalid hyperparameter values trigger safe failure recording instead of crashing."""
    bad_cfg = _make_config(model_name="failing_model")
    bad_cfg.hyperparameters.regularization_c = -5.0  # Invalid for LogisticRegression

    res = train_candidate_model(bad_cfg)
    assert res["status"] == "failed"
    assert res["error_message"] is not None


# -----------------------------------------------------------------------------
# 5. FastAPI Router Tests
# -----------------------------------------------------------------------------

def test_api_create_experiment():
    res = client.post(
        "/api/v1/recovery/experiments",
        json={"name": "Test Exp", "model_name": "test_clf", "task_type": "classification"},
    )
    assert res.status_code == 200
    assert "experiment_id" in res.json()


def test_api_train_and_list_runs():
    cfg = _make_config(model_name="api_model")
    res_train = client.post("/api/v1/recovery/experiments/train", json={"config": cfg.model_dump()})
    assert res_train.status_code == 200
    run_id = res_train.json()["run_id"]

    res_list = client.get("/api/v1/recovery/experiments/runs")
    assert res_list.status_code == 200
    assert any(r["run_id"] == run_id for r in res_list.json()["runs"])


def test_api_compare_endpoint():
    payload = {
        "model_name": "api_model",
        "champion_id": "c1",
        "champion_version": "v1.0",
        "champion_metrics": {"accuracy": 0.82, "f1_score": 0.81, "latency_p95_ms": 10.0},
        "challenger_id": "c2",
        "challenger_version": "v2.0",
        "challenger_metrics": {"accuracy": 0.88, "f1_score": 0.87, "latency_p95_ms": 11.0},
    }
    res = client.post("/api/v1/recovery/compare", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["decision"]["status"] == "PASS"
    assert "comparison" in data


def test_api_promote_permission_denied():
    reg = register_model(name="api_secure_model", version="v1.0.0", stage="staging")
    res = client.post(
        "/api/v1/recovery/lifecycle/promote",
        json={"model_id": reg["model_id"], "target_stage": "production"},
    )
    assert res.status_code == 403  # Missing approved_by
