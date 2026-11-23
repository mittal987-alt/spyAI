"""
app/llmops/observability.py
LLM Observability, Trace Logging & Telemetry Engine.
"""
from __future__ import annotations

import json
import logging
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.config import PROJECT_ROOT
from app.llmops.models import LLMTraceRecord, ModelPricingConfig, TraceQueryFilter, TraceStats

logger = logging.getLogger(__name__)

LLMOPS_DB_PATH = PROJECT_ROOT / "artifacts" / "llmops.db"

# Default baseline pricing: USD per 1,000 tokens
DEFAULT_PRICING: list[ModelPricingConfig] = [
    ModelPricingConfig(provider="openai", model="gpt-4o", input_cost_per_1k=0.005, output_cost_per_1k=0.015),
    ModelPricingConfig(provider="openai", model="gpt-4o-mini", input_cost_per_1k=0.00015, output_cost_per_1k=0.0006),
    ModelPricingConfig(provider="anthropic", model="claude-3-5-sonnet-20241022", input_cost_per_1k=0.003, output_cost_per_1k=0.015),
    ModelPricingConfig(provider="gemini", model="gemini-1.5-pro", input_cost_per_1k=0.0035, output_cost_per_1k=0.0105),
    ModelPricingConfig(provider="mock", model="mock-gpt-4o", input_cost_per_1k=0.001, output_cost_per_1k=0.002),
    ModelPricingConfig(provider="ollama", model="llama3:8b", input_cost_per_1k=0.0, output_cost_per_1k=0.0),
]


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    p = Path(db_path) if db_path is not None else LLMOPS_DB_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def initialize_llmops_db(db_path: str | Path | None = None) -> None:
    path = _resolve_db_path(db_path)
    with sqlite3.connect(path) as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS llm_traces (
                trace_id TEXT PRIMARY KEY,
                request_id TEXT NOT NULL,
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                prompt_version TEXT NOT NULL DEFAULT 'v1',
                prompt TEXT NOT NULL,
                completion TEXT NOT NULL,
                input_tokens INTEGER NOT NULL,
                output_tokens INTEGER NOT NULL,
                total_tokens INTEGER NOT NULL,
                estimated_cost_usd REAL NOT NULL,
                latency_ms REAL NOT NULL,
                status TEXT NOT NULL,
                errors_json TEXT NOT NULL DEFAULT '[]',
                retry_count INTEGER NOT NULL DEFAULT 0,
                project_id TEXT NOT NULL DEFAULT 'default',
                user_id TEXT NOT NULL DEFAULT 'anonymous',
                metadata_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_traces_model ON llm_traces(model)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_traces_project ON llm_traces(project_id)")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_llm_traces_created ON llm_traces(created_at)")

        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS model_pricing (
                provider TEXT NOT NULL,
                model TEXT NOT NULL,
                input_cost_per_1k REAL NOT NULL,
                output_cost_per_1k REAL NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                PRIMARY KEY (provider, model)
            )
            """
        )

        # Seed default pricing
        for p in DEFAULT_PRICING:
            conn.execute(
                """
                INSERT OR IGNORE INTO model_pricing (provider, model, input_cost_per_1k, output_cost_per_1k, active)
                VALUES (?, ?, ?, ?, ?)
                """,
                (p.provider, p.model, p.input_cost_per_1k, p.output_cost_per_1k, 1),
            )


def get_pricing_for_model(provider: str, model: str, db_path: str | Path | None = None) -> tuple[float, float]:
    """Retrieve input and output cost per 1k tokens."""
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)

    with sqlite3.connect(path) as conn:
        row = conn.execute(
            "SELECT input_cost_per_1k, output_cost_per_1k FROM model_pricing WHERE provider = ? AND model = ? AND active = 1",
            (provider.lower(), model.lower()),
        ).fetchone()

        if row:
            return float(row[0]), float(row[1])

        # Wildcard fallback
        row = conn.execute(
            "SELECT input_cost_per_1k, output_cost_per_1k FROM model_pricing WHERE provider = ? AND model = '*' AND active = 1",
            (provider.lower(),),
        ).fetchone()
        if row:
            return float(row[0]), float(row[1])

    return 0.001, 0.002  # safe default fallback


def calculate_llm_cost(provider: str, model: str, input_tokens: int, output_tokens: int, db_path: str | Path | None = None) -> float:
    """Calculate USD cost given token consumption and provider pricing."""
    in_rate, out_rate = get_pricing_for_model(provider, model, db_path=db_path)
    cost = (input_tokens / 1000.0) * in_rate + (output_tokens / 1000.0) * out_rate
    return round(cost, 8)


def record_trace(
    provider: str,
    model: str,
    prompt: str,
    completion: str,
    input_tokens: int,
    output_tokens: int,
    latency_ms: float,
    status: str = "success",
    errors: list[str] | None = None,
    retry_count: int = 0,
    prompt_version: str = "v1",
    request_id: str | None = None,
    project_id: str = "default",
    user_id: str = "anonymous",
    metadata: dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> LLMTraceRecord:
    """Record an LLM operation trace."""
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)

    trace_id = f"trace-{uuid.uuid4().hex[:12]}"
    req_id = request_id or f"req-{uuid.uuid4().hex[:8]}"
    total_tokens = input_tokens + output_tokens
    cost_usd = calculate_llm_cost(provider, model, input_tokens, output_tokens, db_path=path)
    now = datetime.now(timezone.utc).isoformat()
    err_list = errors or []

    record = LLMTraceRecord(
        trace_id=trace_id,
        request_id=req_id,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
        prompt=prompt[:2000],  # safety truncate for persistence
        completion=completion[:4000],
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        estimated_cost_usd=cost_usd,
        latency_ms=round(latency_ms, 2),
        status=status,  # type: ignore[arg-type]
        errors=err_list,
        retry_count=retry_count,
        project_id=project_id,
        user_id=user_id,
        metadata=metadata or {},
        created_at=now,
    )

    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            INSERT INTO llm_traces (
                trace_id, request_id, provider, model, prompt_version, prompt, completion,
                input_tokens, output_tokens, total_tokens, estimated_cost_usd, latency_ms,
                status, errors_json, retry_count, project_id, user_id, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.trace_id,
                record.request_id,
                record.provider,
                record.model,
                record.prompt_version,
                record.prompt,
                record.completion,
                record.input_tokens,
                record.output_tokens,
                record.total_tokens,
                record.estimated_cost_usd,
                record.latency_ms,
                record.status,
                json.dumps(record.errors),
                record.retry_count,
                record.project_id,
                record.user_id,
                json.dumps(record.metadata),
                record.created_at,
            ),
        )

    return record


def query_traces(
    filters: TraceQueryFilter | None = None,
    db_path: str | Path | None = None,
) -> list[LLMTraceRecord]:
    """Query traces with filtering."""
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)

    f = filters or TraceQueryFilter()
    clauses: list[str] = []
    params: list[Any] = []

    if f.provider:
        clauses.append("provider = ?")
        params.append(f.provider)
    if f.model:
        clauses.append("model = ?")
        params.append(f.model)
    if f.project_id:
        clauses.append("project_id = ?")
        params.append(f.project_id)
    if f.user_id:
        clauses.append("user_id = ?")
        params.append(f.user_id)
    if f.status:
        clauses.append("status = ?")
        params.append(f.status)
    if f.min_latency_ms is not None:
        clauses.append("latency_ms >= ?")
        params.append(f.min_latency_ms)

    query = "SELECT * FROM llm_traces"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
    params.extend([f.limit, f.offset])

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    results = []
    for r in rows:
        d = dict(r)
        d["errors"] = json.loads(d.pop("errors_json", "[]"))
        d["metadata"] = json.loads(d.pop("metadata_json", "{}"))
        results.append(LLMTraceRecord(**d))

    return results


def get_trace_stats(project_id: str | None = None, db_path: str | Path | None = None) -> TraceStats:
    """Compute aggregate observability statistics."""
    initialize_llmops_db(db_path)
    path = _resolve_db_path(db_path)

    query = "SELECT latency_ms, estimated_cost_usd, total_tokens, status, model, provider FROM llm_traces"
    params = []
    if project_id:
        query += " WHERE project_id = ?"
        params.append(project_id)

    with sqlite3.connect(path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(query, params).fetchall()

    if not rows:
        return TraceStats(
            total_traces=0,
            success_rate=1.0,
            avg_latency_ms=0.0,
            p95_latency_ms=0.0,
            total_tokens=0,
            total_cost_usd=0.0,
            by_model={},
            by_provider={},
        )

    latencies = [float(r["latency_ms"]) for r in rows]
    total_cost = sum(float(r["estimated_cost_usd"]) for r in rows)
    total_tokens = sum(int(r["total_tokens"]) for r in rows)
    successes = sum(1 for r in rows if r["status"] == "success")

    by_model: dict[str, int] = {}
    by_provider: dict[str, int] = {}

    for r in rows:
        m = str(r["model"])
        p = str(r["provider"])
        by_model[m] = by_model.get(m, 0) + 1
        by_provider[p] = by_provider.get(p, 0) + 1

    return TraceStats(
        total_traces=len(rows),
        success_rate=round(successes / max(1, len(rows)), 4),
        avg_latency_ms=round(float(np.mean(latencies)), 2),
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 2),
        total_tokens=total_tokens,
        total_cost_usd=round(total_cost, 6),
        by_model=by_model,
        by_provider=by_provider,
    )
