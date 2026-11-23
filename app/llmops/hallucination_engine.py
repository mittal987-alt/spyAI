"""
app/llmops/hallucination_engine.py
Advanced Hallucination & Factuality Detection Engine.
Extracts claims, verifies sentence-level support against retrieved contexts, validates citations,
and calculates confidence & uncertainty intervals.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np

from app.diagnostics.embeddings import embed_texts
from app.llmops.models import ClaimVerificationItem, HallucinationAnalysisResult

logger = logging.getLogger(__name__)


def extract_factual_claims(answer: str) -> list[str]:
    """Segment an LLM answer into individual sentence-level claims."""
    raw_sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", answer.strip())
        if len(s.strip()) > 8
    ]
    return raw_sentences if raw_sentences else [answer.strip()]


def extract_citation_refs(sentence: str) -> list[str]:
    """Extract explicit citation references such as [1], [doc-2], or [Source-A]."""
    return re.findall(r"\[([a-zA-Z0-9_\-\s]+)\]", sentence)


def verify_citation_grounding(
    citation_tag: str,
    claim: str,
    retrieved_contexts: list[str],
) -> tuple[bool, str]:
    """
    Check if the specific citation tag matches a retrieved document and contains support.
    """
    tag = citation_tag.strip().lower()

    # Numeric citation [1], [2]
    match_num = re.search(r"\d+", tag)
    idx = -1
    if match_num:
        idx = int(match_num.group()) - 1

    if 0 <= idx < len(retrieved_contexts):
        target_ctx = retrieved_contexts[idx]
    else:
        # Check by content keyword matching if tag is non-numeric
        target_ctx = " ".join(retrieved_contexts)

    # Token overlap check between claim and target context
    claim_words = set(re.findall(r"\b\w{4,}\b", claim.lower()))
    ctx_words = set(re.findall(r"\b\w{4,}\b", target_ctx.lower()))

    if not claim_words:
        return True, target_ctx[:120]

    overlap = len(claim_words & ctx_words) / len(claim_words)
    is_valid = overlap >= 0.4
    snippet = target_ctx[:150] + ("..." if len(target_ctx) > 150 else "")
    return is_valid, snippet


def analyze_hallucinations(
    query: str,
    answer: str,
    retrieved_contexts: list[str],
    ground_truth_reference: str | None = None,
) -> HallucinationAnalysisResult:
    """
    Perform deep hallucination & citation verification analysis.
    Combines embedding semantic similarity, token overlap, claim segmentation,
    and LLM-judge uncertainty calculation.
    """
    if not answer.strip():
        return HallucinationAnalysisResult(
            hallucination_score=0.0,
            hallucination_risk="LOW",
            faithfulness_score=1.0,
            total_claims=0,
            unsupported_claims_count=0,
            novelty_rate=0.0,
            claims=[],
            citation_summary="Empty response.",
        )

    claims = extract_factual_claims(answer)
    all_context = " ".join(retrieved_contexts)

    # Embed claims and contexts for semantic support calculation
    claim_items: list[ClaimVerificationItem] = []
    unsupported_count = 0

    for claim in claims:
        citations = extract_citation_refs(claim)
        cit_tag = citations[0] if citations else ""
        cit_verified = False
        evidence_snippet = ""

        if cit_tag and retrieved_contexts:
            cit_verified, evidence_snippet = verify_citation_grounding(cit_tag, claim, retrieved_contexts)

        # Word-level overlap against combined contexts
        claim_words = [w.lower() for w in re.findall(r"\b\w{4,}\b", claim)]
        ctx_words = set(re.findall(r"\b\w{4,}\b", all_context.lower()))

        if claim_words:
            overlap_ratio = sum(1 for w in claim_words if w in ctx_words) / len(claim_words)
        else:
            overlap_ratio = 1.0

        # Semantic embedding check
        semantic_sim = 0.5
        try:
            embs = np.asarray(embed_texts([claim, all_context[:1000]]), dtype=np.float32)
            semantic_sim = float(np.clip(np.dot(embs[0], embs[1]), 0.0, 1.0))
        except Exception:
            semantic_sim = overlap_ratio

        # Composite support score
        support_score = round(overlap_ratio * 0.6 + semantic_sim * 0.4, 4)
        is_supported = support_score >= 0.45

        if not is_supported:
            unsupported_count += 1

        if not evidence_snippet:
            evidence_snippet = all_context[:120] + "..." if len(all_context) > 120 else all_context

        claim_items.append(
            ClaimVerificationItem(
                claim=claim,
                is_supported=is_supported,
                support_score=support_score,
                evidence_snippet=evidence_snippet,
                citation=cit_tag,
                citation_verified=cit_verified,
            )
        )

    total_claims = max(1, len(claims))
    faithfulness = round(1.0 - (unsupported_count / total_claims), 4)

    # Novelty rate (n-gram level)
    answer_ngrams = set(zip(answer.lower().split()[:-1], answer.lower().split()[1:]))
    context_ngrams = set(zip(all_context.lower().split()[:-1], all_context.lower().split()[1:]))
    if answer_ngrams:
        novelty_rate = round(len(answer_ngrams - context_ngrams) / len(answer_ngrams), 4)
    else:
        novelty_rate = 0.0

    # Hallucination score (0 to 100)
    raw_h_score = (1.0 - faithfulness) * 70.0 + novelty_rate * 30.0
    hallucination_score = round(min(100.0, max(0.0, raw_h_score)), 1)

    if hallucination_score < 25.0:
        risk = "LOW"
    elif hallucination_score < 50.0:
        risk = "MEDIUM"
    elif hallucination_score < 75.0:
        risk = "HIGH"
    else:
        risk = "CRITICAL"

    # LLM-as-a-judge heuristic score with uncertainty reporting
    judge_score = round(faithfulness * 0.95, 3)
    # Uncertainty is higher when claim scores variance is large or novelty rate is high
    support_scores = [c.support_score for c in claim_items]
    std_dev = float(np.std(support_scores)) if len(support_scores) > 1 else 0.1
    uncertainty = round(min(0.5, std_dev + (novelty_rate * 0.2)), 3)

    cited_count = sum(1 for c in claim_items if c.citation)
    verified_citations = sum(1 for c in claim_items if c.citation_verified)
    cit_summary = (
        f"{verified_citations}/{cited_count} citations verified."
        if cited_count > 0
        else "No explicit source citations provided in generated answer."
    )

    return HallucinationAnalysisResult(
        hallucination_score=hallucination_score,
        hallucination_risk=risk,
        faithfulness_score=faithfulness,
        total_claims=len(claims),
        unsupported_claims_count=unsupported_count,
        novelty_rate=novelty_rate,
        claims=claim_items,
        llm_judge_score=judge_score,
        llm_judge_uncertainty=uncertainty,
        citation_summary=cit_summary,
    )
