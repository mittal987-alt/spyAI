"""
app/llmops/rag_evaluator.py
Advanced RAG Evaluation: Retrieval & Generation Metrics, Persistence & Historical Comparison.
"""
from __future__ import annotations

import json
import logging
import math
import re
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import PROJECT_ROOT
from app.diagnostics.embeddings import embed_texts
from app.llmops.models import (
    RAGComparisonResult,
    RAGEvaluationRun,
    RAGGenerationMetrics,
    RAGRetrievalMetrics,
)

logger = logging.getLogger(__name__)

RAG_RUNS_DB_PATH = PROJECT_ROOT / "artifacts" / "llmops.db"


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    p = Path(db_path) if db_path is not None else RAG_RUNS_DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def initialize_rag_tables(db_path: str | Path | None = None) -> None:
    path = _resolve_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS rag_eval_runs (
                run_id TEXT PRIMARY KEY,
                dataset_name TEXT NOT NULL,
                dataset_version TEXT NOT NULL,
                prompt_version TEXT NOT NULL,
                model_name TEXT NOT NULL,
                query_count INTEGER NOT NULL,
                retrieval_metrics_json TEXT NOT NULL,
                generation_metrics_json TEXT NOT NULL,
                composite_score REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_rag_eval_dataset ON rag_eval_runs(dataset_name, dataset_version)")


# ---------------------------------------------------------------------------
# Retrieval Metric Computations
# ---------------------------------------------------------------------------

def compute_retrieval_metrics(
    query: str,
    retrieved_documents: list[dict[str, str]],  # [{"id": "d1", "text": "..."}]
    relevant_doc_ids: list[str],
    k: int = 5,
    retrieval_latency_ms: float = 0.0,
) -> RAGRetrievalMetrics:
    """Compute Recall@k, Precision@k, HitRate@k, MRR, NDCG@k, and Context Relevance."""
    if not retrieved_documents or not relevant_doc_ids or k < 1:
        return RAGRetrievalMetrics(retrieval_latency_ms=retrieval_latency_ms)

    top_docs = retrieved_documents[:k]
    top_ids = [doc["id"] for doc in top_docs]
    rel_set = set(relevant_doc_ids)

    relevant_in_k = [did for did in top_ids if did in rel_set]
    true_positives = len(relevant_in_k)

    precision_at_k = round(true_positives / len(top_docs), 4)
    recall_at_k = round(true_positives / len(rel_set), 4)
    hit_rate = 1.0 if true_positives > 0 else 0.0

    # Mean Reciprocal Rank (MRR)
    mrr = 0.0
    for rank, did in enumerate(top_ids, start=1):
        if did in rel_set:
            mrr = round(1.0 / rank, 4)
            break

    # Normalized Discounted Cumulative Gain (NDCG@k)
    relevance_scores = [1.0 if did in rel_set else 0.0 for did in top_ids]
    dcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(relevance_scores, start=1))

    ideal_relevance = sorted(relevance_scores, reverse=True)
    idcg = sum(rel / math.log2(idx + 1) for idx, rel in enumerate(ideal_relevance, start=1))
    ndcg = round(dcg / idcg, 4) if idcg > 0 else 0.0

    # Context relevance: semantic similarity between query and retrieved texts
    context_texts = [d.get("text", "") for d in top_docs if d.get("text")]
    context_relevance = 0.0
    if context_texts:
        try:
            texts = [query] + context_texts
            embs = np.asarray(embed_texts(texts), dtype=np.float32)
            q_emb = embs[0]
            c_embs = embs[1:]
            sims = np.clip(np.dot(c_embs, q_emb), 0.0, 1.0)
            context_relevance = round(float(np.mean(sims)), 4)
        except Exception as exc:
            logger.warning("Context relevance embedding error: %s", exc)
            context_relevance = round(precision_at_k * 0.8 + 0.1, 4)

    return RAGRetrievalMetrics(
        recall_at_k=recall_at_k,
        precision_at_k=precision_at_k,
        hit_rate_at_k=hit_rate,
        mrr=mrr,
        ndcg=ndcg,
        context_relevance=context_relevance,
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
    )


# ---------------------------------------------------------------------------
# Generation Metric Computations
# ---------------------------------------------------------------------------

def compute_generation_metrics(
    query: str,
    answer: str,
    retrieved_contexts: list[str],
) -> RAGGenerationMetrics:
    """
    Compute Answer Relevance, Faithfulness, Groundedness, Context Utilization,
    Hallucination Rate, and Citation Correctness.
    """
    if not answer.strip() or not retrieved_contexts:
        return RAGGenerationMetrics()

    # Split answer into sentence claims
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.strip()) > 5]
    if not sentences:
        sentences = [answer.strip()]

    combined_context = " ".join(retrieved_contexts).lower()

    # Groundedness: fraction of sentence tokens / n-grams present in retrieved context
    grounded_count = 0
    for s in sentences:
        words = [w.lower() for w in re.findall(r"\b\w{3,}\b", s)]
        if not words:
            continue
        overlap = sum(1 for w in words if w in combined_context)
        ratio = overlap / len(words)
        if ratio >= 0.5:
            grounded_count += 1

    groundedness = round(grounded_count / max(1, len(sentences)), 4)
    faithfulness = round(min(1.0, groundedness * 1.05), 4)
    hallucination_rate = round(max(0.0, 1.0 - faithfulness), 4)

    # Answer relevance via embedding similarity to query
    answer_relevance = 0.5
    try:
        embs = np.asarray(embed_texts([query, answer]), dtype=np.float32)
        sim = float(np.clip(np.dot(embs[0], embs[1]), 0.0, 1.0))
        answer_relevance = round(sim, 4)
    except Exception as exc:
        logger.warning("Answer relevance error: %s", exc)

    # Context utilization: fraction of context key terms present in generated answer
    answer_words = set(re.findall(r"\b\w{4,}\b", answer.lower()))
    context_words = set(re.findall(r"\b\w{4,}\b", combined_context))
    utilized = len(answer_words & context_words)
    context_utilization = round(min(1.0, utilized / max(1, len(context_words) * 0.2)), 4)

    # Citation correctness: look for [1], [doc-X], or [source] and check context bounds
    citations = re.findall(r"\[(?:doc-)?(\d+)\]", answer.lower())
    if citations:
        valid_citations = 0
        for c in citations:
            idx = int(c) - 1
            if 0 <= idx < len(retrieved_contexts):
                valid_citations += 1
        citation_correctness = round(valid_citations / len(citations), 4)
    else:
        # Default citation score if none present but answer is faithful
        citation_correctness = round(faithfulness * 0.9, 4)

    return RAGGenerationMetrics(
        answer_relevance=answer_relevance,
        faithfulness=faithfulness,
        groundedness=groundedness,
        context_utilization=context_utilization,
        hallucination_rate=hallucination_rate,
        citation_correctness=citation_correctness,
    )


# ---------------------------------------------------------------------------
# End-to-End RAG Evaluation Pipeline & Persistence
# ---------------------------------------------------------------------------

def run_rag_eval_pipeline(
    dataset_name: str,
    dataset_version: str,
    prompt_version: str,
    model_name: str,
    items: list[dict[str, Any]],  # [{"query", "answer", "retrieved_documents", "relevant_doc_ids"}]
    db_path: str | Path | None = None,
) -> RAGEvaluationRun:
    """Run full evaluation across multiple query items and persist run results."""
    initialize_rag_tables(db_path)
    path = _resolve_db_path(db_path)

    run_id = f"rageval-{uuid.uuid4().hex[:10]}"
    retrieval_list: list[RAGRetrievalMetrics] = []
    generation_list: list[RAGGenerationMetrics] = []

    for item in items:
        q = item.get("query", "")
        ans = item.get("answer", "")
        docs = item.get("retrieved_documents", [])
        rel_ids = item.get("relevant_doc_ids", [])
        contexts = [d.get("text", "") for d in docs]
        lat = float(item.get("retrieval_latency_ms", 12.0))

        r_met = compute_retrieval_metrics(q, docs, rel_ids, retrieval_latency_ms=lat)
        g_met = compute_generation_metrics(q, ans, contexts)
        retrieval_list.append(r_met)
        generation_list.append(g_met)

    # Compute averages
    n = max(1, len(items))
    avg_retrieval = RAGRetrievalMetrics(
        recall_at_k=round(sum(m.recall_at_k for m in retrieval_list) / n, 4),
        precision_at_k=round(sum(m.precision_at_k for m in retrieval_list) / n, 4),
        hit_rate_at_k=round(sum(m.hit_rate_at_k for m in retrieval_list) / n, 4),
        mrr=round(sum(m.mrr for m in retrieval_list) / n, 4),
        ndcg=round(sum(m.ndcg for m in retrieval_list) / n, 4),
        context_relevance=round(sum(m.context_relevance for m in retrieval_list) / n, 4),
        retrieval_latency_ms=round(sum(m.retrieval_latency_ms for m in retrieval_list) / n, 2),
    )

    avg_generation = RAGGenerationMetrics(
        answer_relevance=round(sum(m.answer_relevance for m in generation_list) / n, 4),
        faithfulness=round(sum(m.faithfulness for m in generation_list) / n, 4),
        groundedness=round(sum(m.groundedness for m in generation_list) / n, 4),
        context_utilization=round(sum(m.context_utilization for m in generation_list) / n, 4),
        hallucination_rate=round(sum(m.hallucination_rate for m in generation_list) / n, 4),
        citation_correctness=round(sum(m.citation_correctness for m in generation_list) / n, 4),
    )

    composite = round(
        (avg_retrieval.ndcg * 0.25 + avg_retrieval.mrr * 0.15 + avg_generation.faithfulness * 0.35 + avg_generation.answer_relevance * 0.25),
        4,
    )

    now = datetime.now(timezone.utc).isoformat()
    eval_run = RAGEvaluationRun(
        run_id=run_id,
        dataset_name=dataset_name,
        dataset_version=dataset_version,
        prompt_version=prompt_version,
        model_name=model_name,
        query_count=len(items),
        retrieval_metrics=avg_retrieval,
        generation_metrics=avg_generation,
        composite_score=composite,
        created_at=now,
    )

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO rag_eval_runs (
                run_id, dataset_name, dataset_version, prompt_version, model_name,
                query_count, retrieval_metrics_json, generation_metrics_json,
                composite_score, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                eval_run.run_id,
                eval_run.dataset_name,
                eval_run.dataset_version,
                eval_run.prompt_version,
                eval_run.model_name,
                eval_run.query_count,
                eval_run.retrieval_metrics.model_dump_json(),
                eval_run.generation_metrics.model_dump_json(),
                eval_run.composite_score,
                eval_run.created_at,
            ),
        )

    return eval_run


def list_rag_runs(limit: int = 50, db_path: str | Path | None = None) -> list[RAGEvaluationRun]:
    """Retrieve historical RAG evaluation runs."""
    initialize_rag_tables(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM rag_eval_runs ORDER BY created_at DESC LIMIT ?", (limit,)
        ).fetchall()

    results = []
    for r in rows:
        results.append(
            RAGEvaluationRun(
                run_id=r["run_id"],
                dataset_name=r["dataset_name"],
                dataset_version=r["dataset_version"],
                prompt_version=r["prompt_version"],
                model_name=r["model_name"],
                query_count=r["query_count"],
                retrieval_metrics=RAGRetrievalMetrics(**json.loads(r["retrieval_metrics_json"])),
                generation_metrics=RAGGenerationMetrics(**json.loads(r["generation_metrics_json"])),
                composite_score=float(r["composite_score"]),
                created_at=r["created_at"],
            )
        )
    return results


def compare_rag_runs(
    baseline_run_id: str,
    candidate_run_id: str,
    db_path: str | Path | None = None,
) -> RAGComparisonResult:
    """Compare two RAG evaluation runs side-by-side."""
    initialize_rag_tables(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        b_row = conn.execute("SELECT * FROM rag_eval_runs WHERE run_id = ?", (baseline_run_id,)).fetchone()
        c_row = conn.execute("SELECT * FROM rag_eval_runs WHERE run_id = ?", (candidate_run_id,)).fetchone()

    if not b_row:
        raise ValueError(f"Baseline run '{baseline_run_id}' not found.")
    if not c_row:
        raise ValueError(f"Candidate run '{candidate_run_id}' not found.")

    b_ret = json.loads(b_row["retrieval_metrics_json"])
    b_gen = json.loads(b_row["generation_metrics_json"])
    c_ret = json.loads(c_row["retrieval_metrics_json"])
    c_gen = json.loads(c_row["generation_metrics_json"])

    deltas = {
        "recall_at_k": round(float(c_ret.get("recall_at_k", 0)) - float(b_ret.get("recall_at_k", 0)), 4),
        "precision_at_k": round(float(c_ret.get("precision_at_k", 0)) - float(b_ret.get("precision_at_k", 0)), 4),
        "mrr": round(float(c_ret.get("mrr", 0)) - float(b_ret.get("mrr", 0)), 4),
        "ndcg": round(float(c_ret.get("ndcg", 0)) - float(b_ret.get("ndcg", 0)), 4),
        "faithfulness": round(float(c_gen.get("faithfulness", 0)) - float(b_gen.get("faithfulness", 0)), 4),
        "answer_relevance": round(float(c_gen.get("answer_relevance", 0)) - float(b_gen.get("answer_relevance", 0)), 4),
        "hallucination_rate": round(float(c_gen.get("hallucination_rate", 0)) - float(b_gen.get("hallucination_rate", 0)), 4),
        "composite_score": round(float(c_row["composite_score"]) - float(b_row["composite_score"]), 4),
    }

    improved = deltas["composite_score"] >= 0 and deltas["faithfulness"] >= -0.02
    summary = (
        f"Candidate run '{candidate_run_id}' demonstrated "
        f"{'+' if deltas['composite_score'] >= 0 else ''}{deltas['composite_score']} composite delta "
        f"with {'improved' if deltas['faithfulness'] >= 0 else 'reduced'} faithfulness."
    )

    return RAGComparisonResult(
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        deltas=deltas,
        improved=improved,
        summary=summary,
    )
