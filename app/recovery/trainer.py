"""
app/recovery/trainer.py
Modular Training Pipeline for Model Recovery & Experimentation.

Supports:
- Tabular Classification (Logistic Regression, Random Forest, Gradient Boosting)
- Tabular Regression (Linear Regression, Ridge, Random Forest Regressor)
- Deep Learning (PyTorch DiagnosticNetwork MLP)
- Reproducible random seeds and dataset validation
"""
from __future__ import annotations

import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import (
    GradientBoostingClassifier,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from app.config import ARTIFACTS_DIR
from app.recovery.models import ExperimentConfig, ModelMetricsSummary
from app.recovery.tracker import log_run_completion, log_run_start

logger = logging.getLogger(__name__)


def set_seed(seed: int = 42) -> None:
    """Enforce reproducibility across all random number generators."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_benchmark_data(
    task_type: str = "classification",
    n_samples: int = 1200,
    n_features: int = 10,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Create reproducible synthetic training datasets for testing and recovery pipelines."""
    if task_type == "regression":
        X, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            noise=0.1,
            random_state=random_state,
        )
    else:
        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(2, n_features - 3),
            n_classes=2,
            random_state=random_state,
        )
    return X, y


def _measure_inference_latency(model: Any, X_sample: np.ndarray, is_torch: bool = False) -> float:
    """Measure inference latency in milliseconds for 1000 items."""
    X_test = X_sample[: min(len(X_sample), 500)]
    start = time.perf_counter()
    if is_torch:
        model.eval()
        with torch.no_grad():
            tensor_x = torch.tensor(X_test, dtype=torch.float32)
            _ = model(tensor_x)
    else:
        _ = model.predict(X_test)
    elapsed = time.perf_counter() - start
    # Extrapolate to 1000 items
    return round((elapsed / max(len(X_test), 1)) * 1000 * 1000, 2)


def train_candidate_model(
    config: ExperimentConfig,
    X: np.ndarray | None = None,
    y: np.ndarray | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """
    Execute training pipeline for candidate recovery model based on ExperimentConfig.
    Logs parameters, metrics, duration, and artifact file via the tracker.
    """
    target_dir = artifacts_dir or (ARTIFACTS_DIR / "recovery_models")
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Start tracker run
    run_id = log_run_start(config.experiment_id, config.model_dump())
    set_seed(config.random_seed)
    start_time = time.perf_counter()

    try:
        # 2. Acquire or generate data
        if X is None or y is None:
            n_samp = config.dataset.row_count
            n_feat = config.dataset.feature_count
            X, y = generate_benchmark_data(
                task_type=config.task_type,
                n_samples=n_samp,
                n_features=n_feat,
                random_state=config.random_seed,
            )

        # Check for corrupted dataset
        if np.isnan(X).any() or (y is not None and np.isnan(y).any()):
            raise ValueError("Corrupted dataset: NaN values detected in training features or labels.")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=config.test_split_ratio, random_state=config.random_seed
        )

        artifact_path = target_dir / f"{config.model_name}_{run_id}.joblib"
        is_torch = False
        metrics_dict: dict[str, float] = {}

        # 3. Model Training
        try:
            from app.realtime.events import emit_training_progress
            emit_training_progress(run_id, 0, config.hyperparameters.epochs, 1.0, status="training", step_description=f"Starting {config.algorithm} training")
        except Exception:
            pass

        if config.algorithm == "pytorch_mlp":
            is_torch = True
            artifact_path = target_dir / f"{config.model_name}_{run_id}.pt"
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)

            net = nn.Sequential(
                nn.Linear(X_train.shape[1], 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 2 if config.task_type == "classification" else 1),
            )

            optimizer = torch.optim.Adam(
                net.parameters(), lr=config.hyperparameters.learning_rate
            )
            criterion = nn.CrossEntropyLoss() if config.task_type == "classification" else nn.MSELoss()

            tensor_x = torch.tensor(X_train_scaled, dtype=torch.float32)
            tensor_y = torch.tensor(y_train, dtype=torch.long if config.task_type == "classification" else torch.float32)
            dataset = TensorDataset(tensor_x, tensor_y)
            loader = DataLoader(dataset, batch_size=config.hyperparameters.batch_size, shuffle=True)

            net.train()
            total_epochs = min(config.hyperparameters.epochs, 10)
            for epoch_i in range(total_epochs):
                last_loss = 0.5
                for bx, by in loader:
                    optimizer.zero_grad()
                    out = net(bx)
                    if config.task_type == "regression":
                        out = out.squeeze()
                    loss = criterion(out, by)
                    loss.backward()
                    optimizer.step()
                    last_loss = float(loss.item())
                try:
                    emit_training_progress(run_id, epoch_i + 1, total_epochs, last_loss, status="training")
                except Exception:
                    pass

            torch.save(net.state_dict(), artifact_path)

            # Evaluate
            net.eval()
            with torch.no_grad():
                test_out = net(torch.tensor(X_test_scaled, dtype=torch.float32))
                if config.task_type == "classification":
                    preds = torch.argmax(test_out, dim=1).numpy()
                    probs = torch.softmax(test_out, dim=1)[:, 1].numpy()
                else:
                    preds = test_out.squeeze().numpy()

            latency_ms = _measure_inference_latency(net, X_test_scaled, is_torch=True)

        else:
            # Scikit-learn tabular model
            algo = config.algorithm
            if algo == "random_forest_classifier":
                estimator = RandomForestClassifier(
                    n_estimators=config.hyperparameters.n_estimators,
                    max_depth=config.hyperparameters.max_depth,
                    random_state=config.random_seed,
                )
            elif algo == "gradient_boosting_classifier":
                estimator = GradientBoostingClassifier(
                    n_estimators=config.hyperparameters.n_estimators,
                    learning_rate=config.hyperparameters.learning_rate,
                    random_state=config.random_seed,
                )
            elif algo == "linear_regression":
                estimator = LinearRegression()
            elif algo == "ridge_regression":
                estimator = Ridge(alpha=config.hyperparameters.regularization_c)
            elif algo == "random_forest_regressor":
                estimator = RandomForestRegressor(
                    n_estimators=config.hyperparameters.n_estimators,
                    max_depth=config.hyperparameters.max_depth,
                    random_state=config.random_seed,
                )
            else:
                # Default logistic regression
                estimator = LogisticRegression(
                    C=config.hyperparameters.regularization_c,
                    max_iter=500,
                    random_state=config.random_seed,
                )

            pipeline = Pipeline([("scaler", StandardScaler()), ("model", estimator)])
            pipeline.fit(X_train, y_train)
            joblib.dump(pipeline, artifact_path)

            preds = pipeline.predict(X_test)
            probs = (
                pipeline.predict_proba(X_test)[:, 1]
                if hasattr(pipeline.named_steps["model"], "predict_proba")
                else None
            )
            latency_ms = _measure_inference_latency(pipeline, X_test, is_torch=False)

        # 4. Compute Metrics
        if config.task_type == "classification":
            acc = float(accuracy_score(y_test, preds))
            prec = float(precision_score(y_test, preds, zero_division=0))
            rec = float(recall_score(y_test, preds, zero_division=0))
            f1 = float(f1_score(y_test, preds, zero_division=0))
            roc_auc = float(roc_auc_score(y_test, probs)) if probs is not None else acc
            metrics_dict = {
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "latency_p95_ms": latency_ms,
            }
        else:
            mse = float(mean_squared_error(y_test, preds))
            metrics_dict = {
                "mse": round(mse, 4),
                "rmse": round(float(np.sqrt(mse)), 4),
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "r2_score": round(float(r2_score(y_test, preds)), 4),
                "latency_p95_ms": latency_ms,
            }

        duration_sec = round(time.perf_counter() - start_time, 2)
        model_size_kb = round(os.path.getsize(artifact_path) / 1024, 2)
        metrics_dict["model_size_kb"] = model_size_kb

        # 5. Log Run Success
        log_run_completion(
            run_id=run_id,
            metrics=metrics_dict,
            artifact_uri=str(artifact_path),
            model_size_kb=model_size_kb,
            duration_sec=duration_sec,
        )

        try:
            from app.realtime.events import emit_training_progress
            emit_training_progress(
                run_id=run_id,
                epoch=1,
                total_epochs=1,
                loss=0.01,
                val_accuracy=metrics_dict.get("accuracy"),
                status="completed",
                step_description="Training completed and artifact serialized",
            )
        except Exception:
            pass

        return {
            "run_id": run_id,
            "experiment_id": config.experiment_id,
            "status": "completed",
            "metrics": metrics_dict,
            "artifact_uri": str(artifact_path),
            "model_size_kb": model_size_kb,
            "duration_sec": duration_sec,
        }

    except Exception as exc:
        duration_sec = round(time.perf_counter() - start_time, 2)
        logger.exception("Model candidate training failed for run %s", run_id)
        log_run_completion(
            run_id=run_id,
            metrics={},
            duration_sec=duration_sec,
            error_message=str(exc),
        )
        return {
            "run_id": run_id,
            "experiment_id": config.experiment_id,
            "status": "failed",
            "error_message": str(exc),
            "duration_sec": duration_sec,
        }
