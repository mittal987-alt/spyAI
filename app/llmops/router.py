"""
app/llmops/router.py
FastAPI router for Advanced LLMOps & RAG Reliability Platform.
Prefix: /api/v1/llmops
"""
from __future__ import annotations

import logging
from typing import Any
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from app.llmops.cost_intelligence import (
    get_cost_summary,
    get_project_budget,
    list_model_pricing,
    set_project_budget,
    update_model_pricing,
)
from app.llmops.golden_suite import (
    list_golden_datasets,
    run_regression_benchmark,
    save_golden_dataset,
)
from app.llmops.hallucination_engine import analyze_hallucinations
from app.llmops.models import (
    BudgetConfig,
    CostSummary,
    GoldenDataset,
    GoldenExample,
    HallucinationAnalysisResult,
    LLMTraceRecord,
    ModelPricingConfig,
    PromptTemplateRecord,
    PromptTestRequest,
    PromptTestResult,
    PromptVersion,
    RAGComparisonResult,
    RAGEvaluationRun,
    RegressionBenchmarkResult,
    SecurityReport,
    TraceQueryFilter,
    TraceStats,
)
from app.llmops.observability import get_trace_stats, query_traces, record_trace
from app.llmops.prompt_manager import (
    add_prompt_version,
    create_prompt_template,
    diff_prompt_versions,
    execute_prompt_test,
    get_prompt_template,
    list_prompt_templates,
    rollback_prompt_version,
)
from app.llmops.rag_evaluator import compare_rag_runs, list_rag_runs, run_rag_eval_pipeline
from app.llmops.security_engine import run_security_scan

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/llmops", tags=["LLMOps & RAG Reliability"])


# ---------------------------------------------------------------------------
# 1. Traces & Observability
# ---------------------------------------------------------------------------

class RecordTraceRequest(BaseModel):
    provider: str
    model: str
    prompt: str
    completion: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    status: str = "success"
    errors: list[str] = Field(default_factory=list)
    retry_count: int = 0
    prompt_version: str = "v1"
    project_id: str = "default"
    user_id: str = "anonymous"
    metadata: dict[str, Any] = Field(default_factory=dict)


@router.post("/traces", response_model=LLMTraceRecord)
def api_record_trace(req: RecordTraceRequest):
    return record_trace(
        provider=req.provider,
        model=req.model,
        prompt=req.prompt,
        completion=req.completion,
        input_tokens=req.input_tokens,
        output_tokens=req.output_tokens,
        latency_ms=req.latency_ms,
        status=req.status,
        errors=req.errors,
        retry_count=req.retry_count,
        prompt_version=req.prompt_version,
        project_id=req.project_id,
        user_id=req.user_id,
        metadata=req.metadata,
    )


@router.get("/traces", response_model=list[LLMTraceRecord])
def api_query_traces(
    provider: str | None = None,
    model: str | None = None,
    project_id: str | None = None,
    user_id: str | None = None,
    status: str | None = None,
    min_latency_ms: float | None = None,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
):
    f = TraceQueryFilter(
        provider=provider,
        model=model,
        project_id=project_id,
        user_id=user_id,
        status=status,
        min_latency_ms=min_latency_ms,
        limit=limit,
        offset=offset,
    )
    return query_traces(f)


@router.get("/traces/stats", response_model=TraceStats)
def api_trace_stats(project_id: str | None = None):
    return get_trace_stats(project_id=project_id)


# ---------------------------------------------------------------------------
# 2. Prompt Management
# ---------------------------------------------------------------------------

class CreatePromptRequest(BaseModel):
    name: str
    template: str
    description: str = ""
    author: str = "engineer"
    commit_message: str = "Initial version"


class AddPromptVersionRequest(BaseModel):
    template: str
    author: str = "engineer"
    commit_message: str = "Update template"


class RollbackPromptRequest(BaseModel):
    target_version: str


@router.get("/prompts", response_model=list[PromptTemplateRecord])
def api_list_prompts():
    return list_prompt_templates()


@router.post("/prompts", response_model=PromptTemplateRecord)
def api_create_prompt(req: CreatePromptRequest):
    try:
        return create_prompt_template(
            name=req.name,
            template=req.template,
            description=req.description,
            author=req.author,
            commit_message=req.commit_message,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/prompts/{name}", response_model=PromptTemplateRecord)
def api_get_prompt(name: str):
    record = get_prompt_template(name)
    if not record:
        raise HTTPException(status_code=404, detail=f"Prompt template '{name}' not found.")
    return record


@router.post("/prompts/{name}/versions", response_model=PromptVersion)
def api_add_prompt_version(name: str, req: AddPromptVersionRequest):
    try:
        return add_prompt_version(
            name=name,
            template=req.template,
            author=req.author,
            commit_message=req.commit_message,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/prompts/{name}/rollback", response_model=PromptTemplateRecord)
def api_rollback_prompt(name: str, req: RollbackPromptRequest):
    try:
        return rollback_prompt_version(name=name, target_version=req.target_version)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.get("/prompts/{name}/diff")
def api_diff_prompt(name: str, v_a: str = Query(...), v_b: str = Query(...)):
    try:
        diff_text = diff_prompt_versions(name=name, v_a=v_a, v_b=v_b)
        return {"name": name, "v_a": v_a, "v_b": v_b, "diff": diff_text}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@router.post("/prompts/test", response_model=PromptTestResult)
def api_test_prompt(req: PromptTestRequest):
    return execute_prompt_test(req)


# ---------------------------------------------------------------------------
# 3. Advanced RAG Evaluation
# ---------------------------------------------------------------------------

class EvaluateRAGRequest(BaseModel):
    model_config = {"protected_namespaces": ()}
    dataset_name: str = "custom"
    dataset_version: str = "v1"
    prompt_version: str = "v1"
    model_name: str = "mock-gpt-4o"
    items: list[dict[str, Any]] = Field(default_factory=list)


class CompareRAGRequest(BaseModel):
    baseline_run_id: str
    candidate_run_id: str


@router.post("/rag/evaluate", response_model=RAGEvaluationRun)
def api_evaluate_rag(req: EvaluateRAGRequest):
    if not req.items:
        raise HTTPException(status_code=400, detail="Items array must not be empty.")
    return run_rag_eval_pipeline(
        dataset_name=req.dataset_name,
        dataset_version=req.dataset_version,
        prompt_version=req.prompt_version,
        model_name=req.model_name,
        items=req.items,
    )


@router.get("/rag/runs", response_model=list[RAGEvaluationRun])
def api_list_rag_runs(limit: int = Query(50, ge=1, le=100)):
    return list_rag_runs(limit=limit)


@router.post("/rag/compare", response_model=RAGComparisonResult)
def api_compare_rag(req: CompareRAGRequest):
    try:
        return compare_rag_runs(req.baseline_run_id, req.candidate_run_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ---------------------------------------------------------------------------
# 4. Golden Datasets & Regression Testing
# ---------------------------------------------------------------------------

class CreateGoldenDatasetRequest(BaseModel):
    name: str
    version: str
    description: str = ""
    domain: str = "general"
    examples: list[GoldenExample] = Field(default_factory=list)


class BenchmarkRequest(BaseModel):
    dataset_id: str
    baseline_version: str = "v1.0"
    candidate_version: str = "v1.1"
    tolerance_threshold_pct: float = 5.0


@router.get("/datasets", response_model=list[GoldenDataset])
def api_list_golden_datasets():
    return list_golden_datasets()


@router.post("/datasets", response_model=GoldenDataset)
def api_save_golden_dataset(req: CreateGoldenDatasetRequest):
    return save_golden_dataset(
        name=req.name,
        version=req.version,
        examples=req.examples,
        description=req.description,
        domain=req.domain,
    )


@router.post("/datasets/benchmark", response_model=RegressionBenchmarkResult)
def api_run_benchmark(req: BenchmarkRequest):
    try:
        return run_regression_benchmark(
            dataset_id=req.dataset_id,
            baseline_version=req.baseline_version,
            candidate_version=req.candidate_version,
            tolerance_threshold_pct=req.tolerance_threshold_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


# ---------------------------------------------------------------------------
# 5. Hallucination Analysis
# ---------------------------------------------------------------------------

class HallucinationRequest(BaseModel):
    query: str
    answer: str
    retrieved_contexts: list[str] = Field(default_factory=list)
    ground_truth_reference: str | None = None


@router.post("/hallucination/analyze", response_model=HallucinationAnalysisResult)
def api_analyze_hallucination(req: HallucinationRequest):
    return analyze_hallucinations(
        query=req.query,
        answer=req.answer,
        retrieved_contexts=req.retrieved_contexts,
        ground_truth_reference=req.ground_truth_reference,
    )


# ---------------------------------------------------------------------------
# 6. Red Teaming & Security
# ---------------------------------------------------------------------------

class SecurityScanRequest(BaseModel):
    target_model: str = "mock-gpt-4o"
    provider: str = "mock"
    custom_payloads: list[dict[str, Any]] | None = None


@router.post("/security/scan", response_model=SecurityReport)
def api_security_scan(req: SecurityScanRequest):
    return run_security_scan(
        target_model=req.target_model,
        provider=req.provider,
        custom_payloads=req.custom_payloads,
    )


# ---------------------------------------------------------------------------
# 7. Cost & Budget Intelligence
# ---------------------------------------------------------------------------

class SetBudgetRequest(BaseModel):
    project_id: str = "global"
    monthly_limit_usd: float
    warning_threshold_pct: float = 75.0
    critical_threshold_pct: float = 90.0


class UpdatePricingRequest(BaseModel):
    provider: str
    model: str
    input_cost_per_1k: float
    output_cost_per_1k: float
    active: bool = True


@router.get("/cost/summary", response_model=CostSummary)
def api_cost_summary(project_id: str | None = None):
    return get_cost_summary(project_id=project_id)


@router.get("/cost/budget", response_model=BudgetConfig)
def api_get_budget(project_id: str = "global"):
    return get_project_budget(project_id=project_id)


@router.post("/cost/budget", response_model=BudgetConfig)
def api_set_budget(req: SetBudgetRequest):
    return set_project_budget(
        project_id=req.project_id,
        monthly_limit_usd=req.monthly_limit_usd,
        warning_threshold_pct=req.warning_threshold_pct,
        critical_threshold_pct=req.critical_threshold_pct,
    )


@router.get("/cost/pricing", response_model=list[ModelPricingConfig])
def api_list_pricing():
    return list_model_pricing()


@router.post("/cost/pricing", response_model=ModelPricingConfig)
def api_update_pricing(req: UpdatePricingRequest):
    return update_model_pricing(
        provider=req.provider,
        model=req.model,
        input_cost_per_1k=req.input_cost_per_1k,
        output_cost_per_1k=req.output_cost_per_1k,
        active=req.active,
    )
