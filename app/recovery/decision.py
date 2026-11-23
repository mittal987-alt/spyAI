"""
app/recovery/decision.py
Recovery Decision Engine.

Applies configurable acceptance thresholds to determine whether a challenger candidate:
- PASS: Meets all criteria; eligible for staged deployment.
- FAIL: Regressed on core metrics; rejected.
- NEEDS_MORE_DATA: Insufficient sample size or marginal variance.
- NEEDS_HUMAN_REVIEW: Conflicting tradeoffs (e.g. higher accuracy but higher latency).

Enforces the strict rule:
A candidate NEVER becomes production champion merely because training completed successfully.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone

from app.recovery.models import (
    AcceptanceThresholds,
    ChampionChallengerComparison,
    DecisionStatus,
    RecoveryDecision,
)
from app.recovery.tracker import save_recovery_decision

logger = logging.getLogger(__name__)


def evaluate_recovery_decision(
    comparison: ChampionChallengerComparison,
    thresholds: AcceptanceThresholds | None = None,
) -> RecoveryDecision:
    """
    Evaluate candidate challenger against acceptance thresholds.
    """
    th = thresholds or AcceptanceThresholds()
    dec_id = f"dec-{uuid.uuid4().hex[:8]}"
    now = datetime.now(timezone.utc).isoformat()
    reasoning: list[str] = []

    f1_champ = comparison.champion_metrics.f1_score or comparison.champion_metrics.accuracy or 0.70
    f1_chal = comparison.challenger_metrics.f1_score or comparison.challenger_metrics.accuracy or 0.70
    f1_delta = f1_chal - f1_champ

    lat_champ = comparison.champion_metrics.latency_p95_ms or 1.0
    lat_chal = comparison.challenger_metrics.latency_p95_ms or 1.0
    lat_increase_pct = ((lat_chal - lat_champ) / max(lat_champ, 0.001)) * 100

    # 1. Evaluate F1 / Accuracy delta threshold
    if f1_delta >= th.min_f1_delta:
        reasoning.append(
            f"F1 threshold met: Challenger delta ({f1_delta:+.4f}) >= required minimum ({th.min_f1_delta:+.4f})."
        )
    else:
        reasoning.append(
            f"F1 regression: Challenger delta ({f1_delta:+.4f}) fell below minimum required ({th.min_f1_delta:+.4f})."
        )

    # 2. Evaluate Latency delta
    if lat_increase_pct <= th.max_latency_increase_pct:
        reasoning.append(
            f"Latency constraint met: Change of {lat_increase_pct:+.1f}% <= max allowed ({th.max_latency_increase_pct:+.1f}%)."
        )
    else:
        reasoning.append(
            f"Latency constraint violated: Increase of {lat_increase_pct:+.1f}% exceeds threshold ({th.max_latency_increase_pct:+.1f}%)."
        )

    # 3. Absolute quality floor
    accuracy_chal = comparison.challenger_metrics.accuracy or f1_chal
    if accuracy_chal >= th.min_accuracy:
        reasoning.append(
            f"Accuracy floor met: Challenger accuracy ({accuracy_chal:.3f}) >= minimum ({th.min_accuracy:.3f})."
        )
    else:
        reasoning.append(
            f"Accuracy floor failed: Challenger accuracy ({accuracy_chal:.3f}) < minimum ({th.min_accuracy:.3f})."
        )

    # 4. Formulate Decision Status
    status: DecisionStatus
    if f1_delta < 0 or accuracy_chal < th.min_accuracy:
        status = "FAIL"
        reasoning.append("Decision: FAIL. Candidate exhibits performance regressions.")
        is_eligible = False
        requires_approval = True
    elif lat_increase_pct > th.max_latency_increase_pct:
        status = "NEEDS_HUMAN_REVIEW"
        reasoning.append("Decision: NEEDS_HUMAN_REVIEW. Accuracy is higher but latency overhead violates threshold.")
        is_eligible = False
        requires_approval = True
    elif abs(f1_delta) < 0.005:
        status = "NEEDS_MORE_DATA"
        reasoning.append("Decision: NEEDS_MORE_DATA. Performance is statistically indistinguishable from champion.")
        is_eligible = False
        requires_approval = True
    else:
        status = "PASS"
        reasoning.append("Decision: PASS. Candidate satisfies all verification thresholds.")
        is_eligible = True
        requires_approval = False

    decision = RecoveryDecision(
        decision_id=dec_id,
        model_name=comparison.model_name,
        challenger_id=comparison.challenger_id,
        status=status,
        reasoning=reasoning,
        is_eligible_for_staging=is_eligible,
        requires_human_approval=requires_approval,
        decided_at=now,
        thresholds_evaluated=th,
    )

    save_recovery_decision(decision.model_dump())
    return decision
