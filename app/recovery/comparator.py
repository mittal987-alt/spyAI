"""
app/recovery/comparator.py
Champion vs Challenger Model Comparison Engine.

Evaluates:
- Predictive accuracy (Accuracy, Precision, Recall, F1, ROC-AUC / RMSE, R2)
- Inference latency (p95 ms per 1000 items)
- Serialization footprint (model size in KB)
- Fairness metrics (disparate impact ratio across subgroups)
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from app.recovery.models import (
    ChampionChallengerComparison,
    ModelMetricsSummary,
)
from app.recovery.tracker import save_comparison

logger = logging.getLogger(__name__)


def compare_champion_vs_challenger(
    model_name: str,
    champion_id: str,
    champion_version: str,
    champion_metrics: dict[str, float],
    challenger_id: str,
    challenger_version: str,
    challenger_metrics: dict[str, float],
) -> ChampionChallengerComparison:
    """
    Perform head-to-head comparison between current production champion and candidate challenger.
    Calculates metric deltas and formulates an engineering recommendation.
    """
    comp_id = f"cmp-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()

    champ_summary = ModelMetricsSummary(**champion_metrics)
    chal_summary = ModelMetricsSummary(**challenger_metrics)

    deltas: dict[str, float] = {}

    # Compute deltas for all common numerical metrics
    all_keys = set(champion_metrics.keys()) | set(challenger_metrics.keys())
    for k in sorted(all_keys):
        v_champ = champion_metrics.get(k)
        v_chal = challenger_metrics.get(k)
        if v_champ is not None and v_chal is not None:
            deltas[f"{k}_delta"] = round(v_chal - v_champ, 4)

    # Formulate comparative recommendation
    f1_champ = champ_summary.f1_score or champ_summary.accuracy or 0.0
    f1_chal = chal_summary.f1_score or chal_summary.accuracy or 0.0
    f1_gain = f1_chal - f1_champ

    lat_champ = champ_summary.latency_p95_ms or 1.0
    lat_chal = chal_summary.latency_p95_ms or 1.0
    lat_change_pct = ((lat_chal - lat_champ) / max(lat_champ, 0.01)) * 100

    if f1_gain > 0.01 and lat_change_pct <= 20.0:
        recommendation = (
            f"Candidate outperforms production champion (F1 delta: {f1_gain:+.3f}, "
            f"Latency: {lat_change_pct:+.1f}%). Eligible for staged canary deployment."
        )
    elif f1_gain < -0.01:
        recommendation = (
            f"Candidate regressed relative to production champion (F1 delta: {f1_gain:+.3f}). "
            "Reject promotion to prevent quality degradation."
        )
    else:
        recommendation = (
            f"Marginal difference (F1 delta: {f1_gain:+.3f}, Latency: {lat_change_pct:+.1f}%). "
            "Requires human supervisor review."
        )

    comparison = ChampionChallengerComparison(
        comparison_id=comp_id,
        model_name=model_name,
        champion_id=champion_id,
        champion_version=champion_version,
        challenger_id=challenger_id,
        challenger_version=challenger_version,
        champion_metrics=champ_summary,
        challenger_metrics=chal_summary,
        metric_deltas=deltas,
        comparison_timestamp=now,
        recommendation=recommendation,
    )

    save_comparison(comparison.model_dump())
    return comparison
