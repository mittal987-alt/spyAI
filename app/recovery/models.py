"""
app/recovery/models.py
Domain models and schemas for Model Recovery, Experimentation, and Lifecycle Management.
"""
from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

ModelTaskType = Literal["classification", "regression", "deep_learning"]
ModelAlgorithm = Literal[
    "logistic_regression",
    "random_forest_classifier",
    "gradient_boosting_classifier",
    "linear_regression",
    "ridge_regression",
    "random_forest_regressor",
    "pytorch_mlp",
]
LifecycleStage = Literal["development", "staging", "production", "archived", "rejected"]
DecisionStatus = Literal["PASS", "FAIL", "NEEDS_MORE_DATA", "NEEDS_HUMAN_REVIEW"]


class TrainingHyperparameters(BaseModel):
    model_config = {"protected_namespaces": ()}
    learning_rate: float = 0.001
    epochs: int = 25
    batch_size: int = 32
    max_depth: int | None = 6
    n_estimators: int = 100
    regularization_c: float = 1.0
    extra_params: dict[str, Any] = Field(default_factory=dict)


class DatasetReference(BaseModel):
    model_config = {"protected_namespaces": ()}
    dataset_name: str
    dataset_version: str = "v1.0.0"
    dataset_uri: str = "default_synthetic"
    row_count: int = 1000
    feature_count: int = 10
    checksum: str | None = None


class ExperimentConfig(BaseModel):
    model_config = {"protected_namespaces": ()}
    experiment_id: str
    experiment_name: str
    model_name: str
    task_type: ModelTaskType = "classification"
    algorithm: ModelAlgorithm = "logistic_regression"
    dataset: DatasetReference
    hyperparameters: TrainingHyperparameters = Field(default_factory=TrainingHyperparameters)
    random_seed: int = 42
    test_split_ratio: float = 0.25
    created_at: str
    tags: list[str] = Field(default_factory=list)


class ExperimentRun(BaseModel):
    model_config = {"protected_namespaces": ()}
    run_id: str
    experiment_id: str
    model_name: str
    config: ExperimentConfig
    status: Literal["queued", "training", "completed", "failed", "cancelled"]
    metrics: dict[str, float] = Field(default_factory=dict)
    artifact_uri: str | None = None
    model_size_kb: float = 0.0
    training_duration_seconds: float = 0.0
    error_message: str | None = None
    started_at: str
    completed_at: str | None = None


class ModelMetricsSummary(BaseModel):
    model_config = {"protected_namespaces": ()}
    accuracy: float | None = None
    precision: float | None = None
    recall: float | None = None
    f1_score: float | None = None
    roc_auc: float | None = None
    mse: float | None = None
    rmse: float | None = None
    mae: float | None = None
    r2_score: float | None = None
    latency_p95_ms: float = 0.0
    model_size_kb: float = 0.0
    fairness_disparate_impact: float | None = None


class ChampionChallengerComparison(BaseModel):
    model_config = {"protected_namespaces": ()}
    comparison_id: str
    model_name: str
    champion_id: str
    champion_version: str
    challenger_id: str
    challenger_version: str
    champion_metrics: ModelMetricsSummary
    challenger_metrics: ModelMetricsSummary
    metric_deltas: dict[str, float]
    comparison_timestamp: str
    recommendation: str


class AcceptanceThresholds(BaseModel):
    model_config = {"protected_namespaces": ()}
    min_f1_delta: float = 0.0               # Challenger must not drop F1
    max_latency_increase_pct: float = 20.0  # Latency cannot exceed champion by >20%
    min_accuracy: float = 0.70              # Absolute floor
    min_fairness_ratio: float = 0.80        # Disparate impact floor


class RecoveryDecision(BaseModel):
    model_config = {"protected_namespaces": ()}
    decision_id: str
    model_name: str
    challenger_id: str
    status: DecisionStatus
    reasoning: list[str]
    is_eligible_for_staging: bool
    requires_human_approval: bool
    decided_at: str
    thresholds_evaluated: AcceptanceThresholds


class SmokeTestResult(BaseModel):
    model_config = {"protected_namespaces": ()}
    passed: bool
    latency_ms: float
    output_shape_valid: bool
    null_output_count: int
    boundary_tests_passed: bool
    details: str


class DeploymentRecord(BaseModel):
    model_config = {"protected_namespaces": ()}
    deployment_id: str
    model_name: str
    model_id: str
    model_version: str
    target_stage: LifecycleStage
    previous_stage: LifecycleStage
    approved_by: str | None = None
    approval_timestamp: str | None = None
    smoke_test: SmokeTestResult | None = None
    deployed_at: str
    status: Literal["staged", "deployed", "rolled_back", "failed"]
    rollback_target_model_id: str | None = None
    notes: str = ""
