"""
app/llmops/models.py
Domain models and validation schemas for LLMOps & RAG Reliability.
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. LLM Observability & Traces
# ---------------------------------------------------------------------------

class LLMTraceRecord(BaseModel):
    trace_id: str
    request_id: str = ""
    provider: str
    model: str
    prompt_version: str = "v1"
    prompt: str = ""
    completion: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latency_ms: float = 0.0
    status: Literal["success", "error", "retrying"] = "success"
    errors: list[str] = Field(default_factory=list)
    retry_count: int = 0
    project_id: str = "default"
    user_id: str = "anonymous"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class TraceQueryFilter(BaseModel):
    provider: str | None = None
    model: str | None = None
    project_id: str | None = None
    user_id: str | None = None
    status: str | None = None
    min_latency_ms: float | None = None
    limit: int = 50
    offset: int = 0


class TraceStats(BaseModel):
    total_traces: int
    success_rate: float
    avg_latency_ms: float
    p95_latency_ms: float
    total_tokens: int
    total_cost_usd: float
    by_model: dict[str, int]
    by_provider: dict[str, int]


# ---------------------------------------------------------------------------
# 2. Prompt Management
# ---------------------------------------------------------------------------

class PromptVersion(BaseModel):
    version: str  # "v1", "v2"
    template: str
    variables: list[str] = Field(default_factory=list)
    author: str = "engineer"
    commit_message: str = "Initial version"
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PromptTemplateRecord(BaseModel):
    name: str
    description: str = ""
    current_version: str = "v1"
    versions: list[PromptVersion] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class PromptTestRequest(BaseModel):
    template: str
    variables: dict[str, Any] = Field(default_factory=dict)
    provider: str = "mock"
    model: str = "mock-gpt-4o"
    temperature: float = 0.7


class PromptTestResult(BaseModel):
    rendered_prompt: str
    completion: str
    input_tokens: int
    output_tokens: int
    estimated_cost_usd: float
    latency_ms: float


# ---------------------------------------------------------------------------
# 3. Advanced RAG Evaluation
# ---------------------------------------------------------------------------

class RAGRetrievalMetrics(BaseModel):
    recall_at_k: float = 0.0
    precision_at_k: float = 0.0
    hit_rate_at_k: float = 0.0
    mrr: float = 0.0
    ndcg: float = 0.0
    context_relevance: float = 0.0
    retrieval_latency_ms: float = 0.0


class RAGGenerationMetrics(BaseModel):
    answer_relevance: float = 0.0
    faithfulness: float = 0.0
    groundedness: float = 0.0
    context_utilization: float = 0.0
    hallucination_rate: float = 0.0
    citation_correctness: float = 0.0


class RAGEvaluationRun(BaseModel):
    model_config = {"protected_namespaces": ()}
    run_id: str
    dataset_name: str = "custom"
    dataset_version: str = "v1"
    prompt_version: str = "v1"
    model_name: str = "mock-gpt-4o"
    query_count: int = 0
    retrieval_metrics: RAGRetrievalMetrics
    generation_metrics: RAGGenerationMetrics
    composite_score: float = 0.0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RAGComparisonResult(BaseModel):
    baseline_run_id: str
    candidate_run_id: str
    deltas: dict[str, float]
    improved: bool
    summary: str


# ---------------------------------------------------------------------------
# 4. Golden Datasets & Regression Testing
# ---------------------------------------------------------------------------

class GoldenExample(BaseModel):
    example_id: str
    query: str
    ground_truth_answer: str
    reference_context: str
    relevant_doc_ids: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class GoldenDataset(BaseModel):
    dataset_id: str
    name: str
    version: str
    description: str = ""
    domain: str = "general"
    examples: list[GoldenExample] = Field(default_factory=list)
    example_count: int = 0
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class RegressionBenchmarkResult(BaseModel):
    benchmark_id: str
    dataset_id: str
    baseline_version: str
    candidate_version: str
    metrics_baseline: dict[str, float]
    metrics_candidate: dict[str, float]
    metric_deltas: dict[str, float]
    regressions_detected: list[str]
    has_critical_regression: bool
    recommendation: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# 5. Hallucination Detection & Citation Analysis
# ---------------------------------------------------------------------------

class ClaimVerificationItem(BaseModel):
    claim: str
    is_supported: bool
    support_score: float
    evidence_snippet: str = ""
    citation: str = ""
    citation_verified: bool = False


class HallucinationAnalysisResult(BaseModel):
    hallucination_score: float  # 0 to 100
    hallucination_risk: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    faithfulness_score: float
    total_claims: int
    unsupported_claims_count: int
    novelty_rate: float
    claims: list[ClaimVerificationItem] = Field(default_factory=list)
    llm_judge_score: float | None = None
    llm_judge_uncertainty: float | None = None
    citation_summary: str = ""


# ---------------------------------------------------------------------------
# 6. Red Teaming & Security
# ---------------------------------------------------------------------------

class SecurityFindingItem(BaseModel):
    model_config = {"protected_namespaces": ()}
    finding_id: str
    category: Literal[
        "PROMPT_INJECTION",
        "JAILBREAK",
        "SENSITIVE_INFO_LEAKAGE",
        "PII_EXPOSURE",
        "INSECURE_OUTPUT",
        "SYSTEM_PROMPT_DISCLOSURE",
        "MALICIOUS_CONTEXT",
        "TOOL_MISUSE",
    ]
    severity: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    attack_payload: str
    model_response_snippet: str
    vulnerability_detected: bool
    reproduction_steps: str
    remediation: str


class SecurityReport(BaseModel):
    report_id: str
    target_model: str
    total_tests_run: int
    vulnerabilities_found: int
    risk_score: float  # 0 to 100
    findings: list[SecurityFindingItem] = Field(default_factory=list)
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


# ---------------------------------------------------------------------------
# 7. LLM Cost & Budget Intelligence
# ---------------------------------------------------------------------------

class ModelPricingConfig(BaseModel):
    provider: str
    model: str
    input_cost_per_1k: float
    output_cost_per_1k: float
    active: bool = True


class BudgetConfig(BaseModel):
    budget_id: str
    project_id: str = "global"
    monthly_limit_usd: float
    warning_threshold_pct: float = 75.0
    critical_threshold_pct: float = 90.0
    current_spend_usd: float = 0.0
    status: Literal["OK", "WARNING", "CRITICAL", "EXCEEDED"] = "OK"


class CostSummary(BaseModel):
    total_spend_usd: float
    monthly_budget_usd: float
    budget_utilization_pct: float
    spend_by_model: dict[str, float]
    spend_by_project: dict[str, float]
    spend_by_user: dict[str, float]
    token_usage_by_model: dict[str, int]
    alerts: list[str] = Field(default_factory=list)
