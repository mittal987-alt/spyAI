"""
app/rca/llm_explainer.py
LLM-assisted narrative generation for RCA reports.

RULES enforced in every call:
- Only reference metrics explicitly provided in the structured evidence.
- Always qualify: 'evidence suggests', 'may indicate', 'consistent with'.
- Never invent metrics, claim causation, or state facts not in the evidence.
- Always include epistemic disclaimer.
- If LLM fails → deterministic rule-based fallback (never crashes).
"""
from __future__ import annotations

import logging
from typing import Any

from app.rca.models import FeatureEvidence, RootCauseHypothesis

logger = logging.getLogger(__name__)

CONFIDENCE_NOTE = (
    "IMPORTANT: This analysis is based on statistical associations between feature "
    "distributions and monitoring signals. Statistical association does not imply "
    "causation. The LLM narrative summarizes provided evidence only — it does not "
    "have access to your production environment and cannot independently verify "
    "any hypothesis. Human expert review is required before taking action."
)

_RCA_SYSTEM_PROMPT = """You are ModelAutopsy AI's Root Cause Analysis assistant.
Your role is to summarize STATISTICAL EVIDENCE about model degradation into clear, actionable insights.

STRICT RULES:
1. Only reference metrics and features explicitly stated in the EVIDENCE block below.
2. Never invent numbers, percentages, or feature names not in the evidence.
3. Always qualify conclusions: use 'evidence suggests', 'may indicate', 'is consistent with', 'warrants investigation'.
4. NEVER state that you have proven causation. Statistics show association, not cause.
5. If evidence is insufficient, say so clearly.
6. Keep response under 350 words.
7. Structure: (a) Situation summary, (b) Key findings, (c) What to investigate next.
"""


def _build_evidence_prompt(
    incident_context: dict[str, Any],
    feature_evidence: list[FeatureEvidence],
    hypotheses: list[RootCauseHypothesis],
) -> str:
    """Build a structured, token-efficient prompt from actual evidence only."""
    model_name = incident_context.get("model_name", "unknown")
    model_version = incident_context.get("model_version", "unknown")
    triggered_by = incident_context.get("triggered_by", "unknown")
    total_features = len(feature_evidence)
    drifted = [e for e in feature_evidence if e.drift_detected]

    lines = [
        "=== INCIDENT EVIDENCE ===",
        f"Model: {model_name} (version: {model_version})",
        f"Triggered by: {triggered_by}",
        f"Features analysed: {total_features} | Features with drift: {len(drifted)}",
        "",
        "--- TOP DRIFTED FEATURES (evidence-only) ---",
    ]

    for ev in [e for e in feature_evidence if e.drift_detected][:6]:
        parts = [f"• {ev.feature_name} [severity={ev.drift_severity}]"]
        if ev.psi_score is not None:
            parts.append(f"PSI={ev.psi_score:.3f}")
        if ev.ks_statistic is not None:
            parts.append(f"KS={ev.ks_statistic:.3f} (p={ev.ks_p_value:.4f})")
        if ev.reference_mean is not None and ev.current_mean is not None:
            parts.append(f"mean: {ev.reference_mean:.3f}→{ev.current_mean:.3f}")
        if ev.missing_rate_reference is not None and ev.missing_rate_current is not None:
            if abs(ev.missing_rate_current - ev.missing_rate_reference) > 0.01:
                parts.append(f"missing: {ev.missing_rate_reference:.1%}→{ev.missing_rate_current:.1%}")
        lines.append("  ".join(parts))

    if not drifted:
        lines.append("  No features showed statistically significant drift.")

    lines += ["", "--- HYPOTHESES (ranked by confidence) ---"]
    for h in hypotheses[:4]:
        lines.append(f"• [{h.confidence:.0%} confidence] {h.description}")
        if h.contradicting_evidence:
            lines.append(f"  Contradicting: {h.contradicting_evidence[0]}")

    lines += [
        "",
        "=== YOUR TASK ===",
        "Summarise the situation and findings for a data scientist. "
        "Reference only the evidence above. Do not invent anything. "
        "Conclude with 2–3 specific recommended next investigation steps.",
    ]

    return "\n".join(lines)


def _heuristic_explanation(
    incident_context: dict[str, Any],
    feature_evidence: list[FeatureEvidence],
    hypotheses: list[RootCauseHypothesis],
) -> str:
    """Deterministic template-based explanation. No LLM required."""
    model_name = incident_context.get("model_name", "unknown")
    total = len(feature_evidence)
    drifted = [e for e in feature_evidence if e.drift_detected]
    high = [e for e in drifted if e.drift_severity == "high"]
    medium = [e for e in drifted if e.drift_severity == "medium"]

    if not drifted:
        situation = (
            f"Statistical analysis of {total} features for model '{model_name}' found "
            "no statistically significant drift relative to the reference window. "
            "Current monitoring signals remain within expected bounds."
        )
        findings = "No features exceeded PSI or KS-test drift thresholds."
        actions = "Continue standard monitoring cadence. No immediate action is indicated by the evidence."
    else:
        pct = len(drifted) / max(total, 1)
        situation = (
            f"Statistical analysis of {total} feature(s) for model '{model_name}' "
            f"identified {len(drifted)} feature(s) ({pct:.0%}) with statistically significant "
            f"distribution shift: {len(high)} high-severity, {len(medium)} medium-severity."
        )
        top_names = ", ".join(e.feature_name for e in drifted[:3])
        findings = f"Most affected features (by drift severity): {top_names}."
        if hypotheses:
            top_h = hypotheses[0]
            findings += (
                f" Evidence is most consistent with: '{top_h.description}' "
                f"(statistical confidence: {top_h.confidence:.0%}). "
                "This is an association, not proven causation."
            )
        actions_list = []
        for h in hypotheses[:2]:
            actions_list += h.recommended_investigations[:1]
        actions = " ".join(actions_list) if actions_list else (
            "Inspect feature pipelines and compare distributions against training data."
        )

    return (
        f"[AI ANALYSIS — DETERMINISTIC RULE ENGINE]\n\n"
        f"SITUATION: {situation}\n\n"
        f"KEY FINDINGS: {findings}\n\n"
        f"RECOMMENDED NEXT STEPS: {actions}\n\n"
        f"NOTE: {CONFIDENCE_NOTE}"
    )


def generate_rca_explanation(
    incident_context: dict[str, Any],
    feature_evidence: list[FeatureEvidence],
    hypotheses: list[RootCauseHypothesis],
    provider: str = "heuristic",
    model: str | None = None,
) -> dict[str, Any]:
    """
    Generate an LLM-assisted RCA narrative.

    Returns:
        {explanation: str, provider: str, model: str, confidence_note: str}

    Always falls back to heuristic if the LLM call fails.
    """
    result_model = model or "deterministic-heuristic-v1"
    result_provider = provider

    # Always try real LLM first if requested
    if provider in ("ollama", "openai", "auto"):
        try:
            from app.models.llm_provider import unified_generate

            prompt = _build_evidence_prompt(incident_context, feature_evidence, hypotheses)
            resp = unified_generate(
                prompt=prompt,
                system_prompt=_RCA_SYSTEM_PROMPT,
                provider=provider,
                model=model,
                request_id=incident_context.get("incident_id", ""),
            )
            explanation = resp.get("text", "").strip()
            result_provider = resp.get("provider", provider)
            result_model = resp.get("model", model or "unknown")

            if explanation:
                # Append disclaimer
                explanation += f"\n\n---\n{CONFIDENCE_NOTE}"
                return {
                    "explanation": explanation,
                    "provider": result_provider,
                    "model": result_model,
                    "confidence_note": CONFIDENCE_NOTE,
                }
        except Exception as exc:
            logger.warning(
                "LLM call failed for RCA (provider=%s): %s — falling back to heuristic",
                provider, exc,
            )

    # Heuristic fallback (also used when provider='heuristic')
    explanation = _heuristic_explanation(incident_context, feature_evidence, hypotheses)
    return {
        "explanation": explanation,
        "provider": "heuristic",
        "model": "deterministic-heuristic-v1",
        "confidence_note": CONFIDENCE_NOTE,
    }
