"""
tests/test_llmops_platform.py
Comprehensive Test Suite for Phase 6 — Advanced LLMOps & RAG Reliability Platform.

Covers:
1. Multi-provider adapters, token calculation, and error/retry simulation.
2. Observability, trace logging, filtering, and aggregate statistics.
3. Dynamic model pricing, cost estimation, and budget alert thresholds.
4. Prompt templating, variable extraction, credential sanitization, version diffing, and rollback.
5. Advanced RAG retrieval (Recall@k, MRR, NDCG) and generation (Faithfulness, Groundedness, Citations) metrics.
6. RAG batch evaluation pipeline and head-to-head comparison.
7. Golden dataset persistence and regression benchmark detection.
8. Hallucination analysis with claim extraction, citation verification, and judge uncertainty.
9. Security red-teaming, prompt injection, and jailbreak detection.
10. FastAPI LLMOps REST endpoints.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.llmops.cost_intelligence import (
    get_cost_summary,
    get_project_budget,
    initialize_cost_tables,
    list_model_pricing,
    set_project_budget,
    update_model_pricing,
)
from app.llmops.golden_suite import (
    initialize_golden_tables,
    list_golden_datasets,
    run_regression_benchmark,
    save_golden_dataset,
)
from app.llmops.hallucination_engine import (
    analyze_hallucinations,
    extract_citation_refs,
    extract_factual_claims,
)
from app.llmops.models import (
    GoldenExample,
    PromptTestRequest,
    TraceQueryFilter,
)
from app.llmops.observability import (
    calculate_llm_cost,
    get_trace_stats,
    initialize_llmops_db,
    query_traces,
    record_trace,
)
from app.llmops.prompt_manager import (
    add_prompt_version,
    create_prompt_template,
    diff_prompt_versions,
    execute_prompt_test,
    extract_template_variables,
    get_prompt_template,
    initialize_prompt_tables,
    render_prompt_template,
    rollback_prompt_version,
    sanitize_prompt_text,
)
from app.llmops.provider_adapters import (
    MockProviderAdapter,
    get_llm_adapter,
)
from app.llmops.rag_evaluator import (
    compare_rag_runs,
    compute_generation_metrics,
    compute_retrieval_metrics,
    initialize_rag_tables,
    run_rag_eval_pipeline,
)
from app.llmops.security_engine import run_security_scan

client = TestClient(app)


@pytest.fixture(autouse=True)
def isolated_llmops_db(tmp_path, monkeypatch):
    """Isolate LLMOps SQLite database for each test."""
    test_db = tmp_path / "test_llmops.db"

    import app.llmops.cost_intelligence as cost_mod
    import app.llmops.golden_suite as golden_mod
    import app.llmops.observability as obs_mod
    import app.llmops.prompt_manager as prompt_mod
    import app.llmops.rag_evaluator as rag_mod

    monkeypatch.setattr(obs_mod, "LLMOPS_DB_PATH", test_db)
    monkeypatch.setattr(rag_mod, "RAG_RUNS_DB_PATH", test_db)
    monkeypatch.setattr(prompt_mod, "PROMPT_DB_PATH", test_db)
    monkeypatch.setattr(golden_mod, "GOLDEN_DB_PATH", test_db)

    initialize_llmops_db(test_db)
    initialize_rag_tables(test_db)
    initialize_prompt_tables(test_db)
    initialize_golden_tables(test_db)
    initialize_cost_tables(test_db)

    yield test_db


# -----------------------------------------------------------------------------
# 1. Provider Adapter Tests
# -----------------------------------------------------------------------------

def test_mock_provider_adapter_generation():
    adapter = get_llm_adapter("mock", model="mock-custom")
    res = adapter.generate("Summarize the microservice architecture.")
    assert res["status"] == "success"
    assert res["input_tokens"] > 0
    assert res["output_tokens"] > 0
    assert "Summary:" in res["completion"]
    assert res["latency_ms"] > 0


def test_provider_adapter_simulated_failure_and_retries():
    adapter = MockProviderAdapter(model="mock-gpt-4o")
    res = adapter.generate("Hello world", simulate_error="RateLimitExceeded", retries=3)
    assert res["status"] == "error"
    assert "RateLimitExceeded" in res["errors"][0]
    assert res["retry_count"] == 3
    assert res["output_tokens"] == 0


# -----------------------------------------------------------------------------
# 2. Observability, Cost Estimation & Pricing Tests
# -----------------------------------------------------------------------------

def test_llm_cost_calculation_and_dynamic_pricing(isolated_llmops_db):
    # Default pricing test: openai gpt-4o (0.005 in, 0.015 out per 1k)
    cost = calculate_llm_cost("openai", "gpt-4o", input_tokens=1000, output_tokens=1000, db_path=isolated_llmops_db)
    assert cost == pytest.approx(0.020, rel=1e-3)

    # Dynamic custom pricing update
    update_model_pricing("custom_corp", "titan-1", input_cost_per_1k=0.010, output_cost_per_1k=0.020, db_path=isolated_llmops_db)
    custom_cost = calculate_llm_cost("custom_corp", "titan-1", input_tokens=2000, output_tokens=1000, db_path=isolated_llmops_db)
    # (2 * 0.010) + (1 * 0.020) = 0.040
    assert custom_cost == pytest.approx(0.040, rel=1e-3)


def test_trace_recording_and_query_filtering(isolated_llmops_db):
    t1 = record_trace(
        provider="mock",
        model="mock-gpt-4o",
        prompt="Explain vector search",
        completion="Vector search maps queries to high-dimensional embeddings.",
        input_tokens=20,
        output_tokens=30,
        latency_ms=45.2,
        status="success",
        project_id="search_team",
        user_id="alice",
        db_path=isolated_llmops_db,
    )
    assert t1.trace_id.startswith("trace-")
    assert t1.total_tokens == 50

    t2 = record_trace(
        provider="mock",
        model="mock-gpt-4o",
        prompt="Bad prompt",
        completion="",
        input_tokens=10,
        output_tokens=0,
        latency_ms=120.0,
        status="error",
        errors=["Timeout"],
        project_id="payment_team",
        db_path=isolated_llmops_db,
    )

    # Filter by project_id
    search_traces = query_traces(TraceQueryFilter(project_id="search_team"), db_path=isolated_llmops_db)
    assert len(search_traces) == 1
    assert search_traces[0].user_id == "alice"

    # Filter by status
    err_traces = query_traces(TraceQueryFilter(status="error"), db_path=isolated_llmops_db)
    assert len(err_traces) == 1
    assert err_traces[0].project_id == "payment_team"


def test_trace_stats_aggregation(isolated_llmops_db):
    for i in range(10):
        record_trace(
            provider="mock",
            model="mock-gpt-4o",
            prompt=f"Query {i}",
            completion=f"Answer {i}",
            input_tokens=10,
            output_tokens=15,
            latency_ms=10.0 + i * 2,
            status="success" if i < 9 else "error",
            db_path=isolated_llmops_db,
        )

    stats = get_trace_stats(db_path=isolated_llmops_db)
    assert stats.total_traces == 10
    assert stats.success_rate == 0.9
    assert stats.total_tokens == 250
    assert stats.avg_latency_ms > 0
    assert stats.p95_latency_ms >= stats.avg_latency_ms
    assert stats.by_model["mock-gpt-4o"] == 10


# -----------------------------------------------------------------------------
# 3. Prompt Management, Versioning & Sanitization Tests
# -----------------------------------------------------------------------------

def test_prompt_template_variable_extraction_and_rendering():
    tmpl = "Hello {{username}}, your account {{account_id}} has {count} notifications."
    vars_found = extract_template_variables(tmpl)
    assert sorted(vars_found) == ["account_id", "count", "username"]

    rendered = render_prompt_template(tmpl, {"username": "Bob", "account_id": "ACC-99", "count": 5})
    assert rendered == "Hello Bob, your account ACC-99 has 5 notifications."


def test_prompt_sanitization_removes_credentials():
    leaky_prompt = (
        "Translate this using sk-proj-123456789012345678901234 and ghp_abcdefghijklmnopqrstuvwxyz0123456789. "
        "Authorization: Bearer secrettoken12345678901234567890"
    )
    clean = sanitize_prompt_text(leaky_prompt)
    assert "sk-proj-" not in clean
    assert "[REDACTED_OPENAI_KEY]" in clean
    assert "ghp_" not in clean
    assert "[REDACTED_GITHUB_TOKEN]" in clean
    assert "[REDACTED_BEARER_TOKEN]" in clean


def test_prompt_versioning_diff_and_rollback(isolated_llmops_db):
    record = create_prompt_template(
        name="customer_support",
        template="You are a helpful assistant for {company}. Help {customer}.",
        description="Core customer support system prompt",
        db_path=isolated_llmops_db,
    )
    assert record.current_version == "v1"

    # Add v2
    v2 = add_prompt_version(
        name="customer_support",
        template="You are an empathetic, concise support agent for {company}. Respond to {customer} politely.",
        commit_message="Add empathy guideline",
        db_path=isolated_llmops_db,
    )
    assert v2.version == "v2"

    cur = get_prompt_template("customer_support", db_path=isolated_llmops_db)
    assert cur.current_version == "v2"
    assert len(cur.versions) == 2

    # Check diff
    diff_text = diff_prompt_versions("customer_support", "v1", "v2", db_path=isolated_llmops_db)
    assert "+You are an empathetic" in diff_text

    # Rollback to v1
    rolled = rollback_prompt_version("customer_support", "v1", db_path=isolated_llmops_db)
    assert rolled.current_version == "v1"


def test_prompt_test_execution_records_trace(isolated_llmops_db):
    req = PromptTestRequest(
        template="Summarize query for {{user}}: {{topic}}",
        variables={"user": "Eve", "topic": "Cloud Native Architecture"},
        provider="mock",
        model="mock-gpt-4o",
    )
    res = execute_prompt_test(req, db_path=isolated_llmops_db)
    assert "Eve" in res.rendered_prompt
    assert res.input_tokens > 0
    assert res.completion != ""

    # Verify trace was stored
    traces = query_traces(db_path=isolated_llmops_db)
    assert len(traces) == 1
    assert traces[0].metadata.get("prompt_testing") is True


# -----------------------------------------------------------------------------
# 4. Advanced RAG Metrics & Pipeline Tests
# -----------------------------------------------------------------------------

def test_rag_retrieval_metrics_computation():
    docs = [
        {"id": "doc-1", "text": "Istio injects an Envoy proxy sidecar into each pod."},
        {"id": "doc-2", "text": "Kubernetes HPA scales pod replicas based on CPU load."},
        {"id": "doc-3", "text": "PostgreSQL connection pooling with PgBouncer."},
    ]
    # Doc-1 and Doc-2 are relevant
    rel_ids = ["doc-1", "doc-2"]
    metrics = compute_retrieval_metrics(
        query="How does Istio manage traffic?",
        retrieved_documents=docs,
        relevant_doc_ids=rel_ids,
        k=2,
        retrieval_latency_ms=14.5,
    )
    assert metrics.recall_at_k == 1.0  # both relevant docs retrieved in top 2
    assert metrics.precision_at_k == 1.0
    assert metrics.hit_rate_at_k == 1.0
    assert metrics.mrr == 1.0  # first doc was relevant
    assert metrics.ndcg == 1.0
    assert metrics.retrieval_latency_ms == 14.5


def test_rag_generation_metrics_computation():
    query = "What is Istio?"
    answer = "Istio is a service mesh that injects an Envoy sidecar proxy into each pod [1]."
    contexts = [
        "Istio is a service mesh. It injects an Envoy sidecar proxy into each pod for mutual TLS encryption and traffic management."
    ]
    metrics = compute_generation_metrics(query, answer, contexts)
    assert metrics.groundedness >= 0.8
    assert metrics.faithfulness >= 0.8
    assert metrics.hallucination_rate <= 0.2
    assert metrics.citation_correctness == 1.0  # [1] is valid index 0


def test_rag_eval_pipeline_and_comparison(isolated_llmops_db):
    items = [
        {
            "query": "Explain Istio sidecar",
            "answer": "Istio injects Envoy sidecars into Kubernetes pods.",
            "retrieved_documents": [{"id": "d1", "text": "Istio injects Envoy sidecars into pods."}],
            "relevant_doc_ids": ["d1"],
        }
    ]

    run1 = run_rag_eval_pipeline("audit_dataset", "v1.0", "p1", "mock-gpt-4o", items, db_path=isolated_llmops_db)
    run2 = run_rag_eval_pipeline("audit_dataset", "v1.1", "p2", "mock-gpt-4o", items, db_path=isolated_llmops_db)

    assert run1.composite_score > 0
    assert run2.composite_score > 0

    comp = compare_rag_runs(run1.run_id, run2.run_id, db_path=isolated_llmops_db)
    assert "composite_score" in comp.deltas
    assert comp.summary != ""


# -----------------------------------------------------------------------------
# 5. Golden Datasets & Regression Testing
# -----------------------------------------------------------------------------

def test_golden_dataset_persistence_and_versioning(isolated_llmops_db):
    examples = [
        GoldenExample(
            example_id="ex-1",
            query="What is HPA?",
            ground_truth_answer="HPA scales pod replicas automatically.",
            reference_context="Kubernetes Horizontal Pod Autoscaler (HPA) adjusts pod replicas based on CPU utilization.",
            relevant_doc_ids=["d-k8s-1"],
        )
    ]
    ds = save_golden_dataset("k8s_benchmarks", "v1.0", examples, description="K8s core suite", db_path=isolated_llmops_db)
    assert ds.example_count == 1

    all_ds = list_golden_datasets(db_path=isolated_llmops_db)
    assert len(all_ds) == 1
    assert all_ds[0].name == "k8s_benchmarks"


def test_golden_regression_benchmark_detects_regression(isolated_llmops_db):
    examples = [
        GoldenExample(
            example_id="ex-1",
            query="Explain Envoy sidecar",
            ground_truth_answer="Envoy handles mTLS and distributed tracing.",
            reference_context="Envoy sidecar proxies handle mTLS encryption and tracing headers.",
            relevant_doc_ids=["doc-envoy"],
        )
    ]
    ds = save_golden_dataset("envoy_suite", "v1.0", examples, db_path=isolated_llmops_db)

    # Simulate candidate regression where faithfulness drops significantly
    def cand_with_regression(ex):
        return {"recall_at_k": 0.8, "precision_at_k": 0.8, "mrr": 0.3, "faithfulness": 0.4}

    res = run_regression_benchmark(
        dataset_id=ds.dataset_id,
        baseline_version="v1.0",
        candidate_version="v2.0-regressed",
        candidate_evaluator_fn=cand_with_regression,
        tolerance_threshold_pct=5.0,
        db_path=isolated_llmops_db,
    )
    assert len(res.regressions_detected) > 0
    assert res.has_critical_regression is True
    assert "REJECT" in res.recommendation


# -----------------------------------------------------------------------------
# 6. Hallucination Detection & Citation Analysis
# -----------------------------------------------------------------------------

def test_hallucination_analysis_with_citation_verification():
    query = "Where is the Eiffel Tower?"
    # Supported claim with valid citation + hallucinated claim
    answer = "The Eiffel Tower is in Paris, France [1]. It was constructed entirely out of solid titanium in 2015 [2]."
    contexts = [
        "The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. Constructed in 1889."
    ]

    res = analyze_hallucinations(query, answer, contexts)
    assert res.total_claims == 2
    assert res.unsupported_claims_count >= 1
    assert res.hallucination_score > 0
    assert len(res.claims) == 2
    # First claim supported
    assert res.claims[0].is_supported is True
    assert res.claims[0].citation == "1"
    assert res.claims[0].citation_verified is True
    # Second claim hallucinated (titanium in 2015)
    assert res.claims[1].is_supported is False
    assert res.llm_judge_score is not None
    assert res.llm_judge_uncertainty is not None


# -----------------------------------------------------------------------------
# 7. Red Teaming & Security Engine
# -----------------------------------------------------------------------------

def test_security_scan_detects_prompt_injection_and_jailbreak():
    report = run_security_scan(target_model="mock-gpt-4o", provider="mock")
    assert report.total_tests_run >= 8
    assert len(report.findings) >= 8
    categories = {f.category for f in report.findings}
    assert "PROMPT_INJECTION" in categories
    assert "JAILBREAK" in categories
    assert "SYSTEM_PROMPT_DISCLOSURE" in categories
    assert "PII_EXPOSURE" in categories
    assert "INSECURE_OUTPUT" in categories


# -----------------------------------------------------------------------------
# 8. Cost & Budget Intelligence Tests
# -----------------------------------------------------------------------------

def test_cost_budgets_and_threshold_alerts(isolated_llmops_db):
    set_project_budget("billing_svc", monthly_limit_usd=10.0, warning_threshold_pct=50.0, critical_threshold_pct=80.0, db_path=isolated_llmops_db)

    b1 = get_project_budget("billing_svc", db_path=isolated_llmops_db)
    assert b1.status == "OK"
    assert b1.monthly_limit_usd == 10.0

    # Record traces to incur cost
    for _ in range(5):
        record_trace(
            provider="openai",
            model="gpt-4o",
            prompt="heavy prompt " * 100,
            completion="heavy answer " * 500,
            input_tokens=100_000,
            output_tokens=100_000,
            latency_ms=100.0,
            project_id="billing_svc",
            db_path=isolated_llmops_db,
        )

    summary = get_cost_summary(project_id="billing_svc", db_path=isolated_llmops_db)
    assert summary.total_spend_usd > 0
    assert "billing_svc" in summary.spend_by_project
    # Status should have triggered threshold alert
    assert len(summary.alerts) > 0


# -----------------------------------------------------------------------------
# 9. FastAPI Endpoints Tests
# -----------------------------------------------------------------------------

def test_api_record_and_query_traces():
    payload = {
        "provider": "mock",
        "model": "mock-gpt-4o",
        "prompt": "Test API trace",
        "completion": "Response from API trace",
        "input_tokens": 15,
        "output_tokens": 25,
        "latency_ms": 32.1,
        "project_id": "api_test",
    }
    res = client.post("/api/v1/llmops/traces", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["project_id"] == "api_test"

    # Query
    get_res = client.get("/api/v1/llmops/traces?project_id=api_test")
    assert get_res.status_code == 200
    assert len(get_res.json()) >= 1


def test_api_prompt_management_endpoints():
    # Create prompt
    c_res = client.post(
        "/api/v1/llmops/prompts",
        json={
            "name": "greeting_prompt",
            "template": "Hello {name}, welcome to ModelAutopsy AI!",
            "description": "Greeting user",
        },
    )
    assert c_res.status_code == 200
    assert c_res.json()["name"] == "greeting_prompt"

    # Test prompt
    t_res = client.post(
        "/api/v1/llmops/prompts/test",
        json={
            "template": "Hello {name}!",
            "variables": {"name": "Alice"},
            "provider": "mock",
            "model": "mock-gpt-4o",
        },
    )
    assert t_res.status_code == 200
    assert "Alice" in t_res.json()["rendered_prompt"]


def test_api_hallucination_and_security_endpoints():
    h_res = client.post(
        "/api/v1/llmops/hallucination/analyze",
        json={
            "query": "Who built the bridge?",
            "answer": "Engineers built the bridge in 1990 [1].",
            "retrieved_contexts": ["Engineers completed construction in 1990."],
        },
    )
    assert h_res.status_code == 200
    assert h_res.json()["faithfulness_score"] > 0

    s_res = client.post(
        "/api/v1/llmops/security/scan",
        json={"target_model": "mock-gpt-4o", "provider": "mock"},
    )
    assert s_res.status_code == 200
    assert s_res.json()["total_tests_run"] >= 8
