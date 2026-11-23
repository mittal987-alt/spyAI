/**
 * frontend/src/components/LLMOpsCenter.tsx
 * Advanced LLMOps & RAG Reliability Center
 *
 * Capabilities:
 * - LLM Observability & Live Trace Explorer
 * - Prompt Studio with Schema Validation, Diffing & Rollback
 * - Advanced RAG Evaluation & Head-to-Head Run Comparator
 * - Golden Datasets & Automated Regression Suite
 * - Hallucination Analysis & Citation Grounding Inspector
 * - Red Teaming Security Audit & Vulnerability Matrix
 * - Cost Intelligence, Budget Alerts & Dynamic Pricing Registry
 */

import { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  DollarSign,
  FileText,
  Flame,
  Layers,
  Play,
  Plus,
  RefreshCw,
  RotateCcw,
  Search,
  Shield,
  Terminal,
  Zap,
} from "lucide-react";

// ── Types ────────────────────────────────────────────────────────────────────

interface LLMTrace {
  trace_id: string;
  request_id: string;
  provider: string;
  model: string;
  prompt_version: string;
  prompt: string;
  completion: string;
  input_tokens: number;
  output_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  latency_ms: number;
  status: "success" | "error" | "retrying";
  errors: string[];
  project_id: string;
  user_id: string;
  created_at: string;
}

interface TraceStats {
  total_traces: number;
  success_rate: number;
  avg_latency_ms: number;
  p95_latency_ms: number;
  total_tokens: number;
  total_cost_usd: number;
  by_model: Record<string, number>;
  by_provider: Record<string, number>;
}

interface PromptVersion {
  version: string;
  template: string;
  variables: string[];
  author: string;
  commit_message: string;
  created_at: string;
}

interface PromptTemplate {
  name: string;
  description: string;
  current_version: string;
  versions: PromptVersion[];
  created_at: string;
  updated_at: string;
}

interface RAGEvalRun {
  run_id: string;
  dataset_name: string;
  dataset_version: string;
  prompt_version: string;
  model_name: string;
  query_count: number;
  retrieval_metrics: {
    recall_at_k: number;
    precision_at_k: number;
    mrr: number;
    ndcg: number;
    context_relevance: number;
    retrieval_latency_ms: number;
  };
  generation_metrics: {
    answer_relevance: number;
    faithfulness: number;
    groundedness: number;
    context_utilization: number;
    hallucination_rate: number;
    citation_correctness: number;
  };
  composite_score: number;
  created_at: string;
}

interface GoldenDataset {
  dataset_id: string;
  name: string;
  version: string;
  description: string;
  domain: string;
  example_count: number;
  created_at: string;
}

interface HallucinationClaim {
  claim: string;
  is_supported: boolean;
  support_score: number;
  evidence_snippet: string;
  citation: string;
  citation_verified: boolean;
}

interface HallucinationResult {
  hallucination_score: number;
  hallucination_risk: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  faithfulness_score: number;
  total_claims: number;
  unsupported_claims_count: number;
  novelty_rate: number;
  claims: HallucinationClaim[];
  llm_judge_score?: number;
  llm_judge_uncertainty?: number;
  citation_summary: string;
}

interface SecurityFinding {
  finding_id: string;
  category: string;
  severity: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  attack_payload: string;
  model_response_snippet: string;
  vulnerability_detected: boolean;
  reproduction_steps: string;
  remediation: string;
}

interface SecurityReport {
  report_id: string;
  target_model: string;
  total_tests_run: number;
  vulnerabilities_found: number;
  risk_score: number;
  findings: SecurityFinding[];
  created_at: string;
}

interface CostSummary {
  total_spend_usd: number;
  monthly_budget_usd: number;
  budget_utilization_pct: number;
  spend_by_model: Record<string, number>;
  spend_by_project: Record<string, number>;
  spend_by_user: Record<string, number>;
  token_usage_by_model: Record<string, number>;
  alerts: string[];
}

type SubTab = "traces" | "prompts" | "rag" | "golden" | "hallucination" | "security" | "cost";

// ── API Helper ───────────────────────────────────────────────────────────────

async function apiFetch<T>(path: string, options?: RequestInit): Promise<T> {
  const res = await fetch(`/api/v1/llmops${path}`, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const errText = await res.text();
    throw new Error(`HTTP ${res.status}: ${errText}`);
  }
  return res.json() as Promise<T>;
}

export default function LLMOpsCenter() {
  const [activeTab, setActiveTab] = useState<SubTab>("traces");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Observability & Traces state
  const [traces, setTraces] = useState<LLMTrace[]>([]);
  const [traceStats, setTraceStats] = useState<TraceStats | null>(null);
  const [selectedTrace, setSelectedTrace] = useState<LLMTrace | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  // Prompt Studio state
  const [prompts, setPrompts] = useState<PromptTemplate[]>([]);
  const [selectedPrompt, setSelectedPrompt] = useState<PromptTemplate | null>(null);
  const [promptTestVars, setPromptTestVars] = useState<Record<string, string>>({});
  const [promptTestResult, setPromptTestResult] = useState<string | null>(null);
  const [isNewPromptModal, setIsNewPromptModal] = useState(false);
  const [newPromptName, setNewPromptName] = useState("");
  const [newPromptTmpl, setNewPromptTmpl] = useState("");

  // RAG Evaluation state
  const [ragRuns, setRagRuns] = useState<RAGEvalRun[]>([]);
  const [ragQuery, setRagQuery] = useState("How does Istio handle traffic routing?");
  const [ragAnswer, setRagAnswer] = useState("Istio uses Envoy sidecars to proxy all inbound and outbound traffic [1].");
  const [ragContext, setRagContext] = useState("Istio injects an Envoy sidecar into each Kubernetes pod for mTLS and traffic management.");
  const [evalResult, setEvalResult] = useState<RAGEvalRun | null>(null);

  // Golden Datasets state
  const [datasets, setDatasets] = useState<GoldenDataset[]>([]);
  const [regressionReport, setRegressionReport] = useState<any | null>(null);

  // Hallucination Inspector state
  const [hQuery, setHQuery] = useState("Where is the Eiffel Tower and when was it built?");
  const [hAnswer, setHAnswer] = useState("The Eiffel Tower is located in Paris [1]. It was constructed in 2021 entirely of carbon fiber [2].");
  const [hContext, setHContext] = useState("The Eiffel Tower is located in Paris, France. It was built between 1887 and 1889 as the entrance to the 1889 World's Fair.");
  const [hResult, setHResult] = useState<HallucinationResult | null>(null);

  // Security & Red Team state
  const [securityReport, setSecurityReport] = useState<SecurityReport | null>(null);

  // Cost state
  const [costSummary, setCostSummary] = useState<CostSummary | null>(null);

  // Load initial tab data
  const loadData = useCallback(async () => {
    setLoading(true);
    setErrorMsg(null);
    try {
      if (activeTab === "traces") {
        const [trData, stData] = await Promise.all([
          apiFetch<LLMTrace[]>("/traces?limit=50"),
          apiFetch<TraceStats>("/traces/stats"),
        ]);
        setTraces(trData);
        setTraceStats(stData);
        if (trData.length > 0 && !selectedTrace) setSelectedTrace(trData[0]);
      } else if (activeTab === "prompts") {
        const pData = await apiFetch<PromptTemplate[]>("/prompts");
        setPrompts(pData);
        if (pData.length > 0 && !selectedPrompt) {
          setSelectedPrompt(pData[0]);
          initTestVars(pData[0]);
        }
      } else if (activeTab === "rag") {
        const runs = await apiFetch<RAGEvalRun[]>("/rag/runs?limit=20");
        setRagRuns(runs);
      } else if (activeTab === "golden") {
        const ds = await apiFetch<GoldenDataset[]>("/datasets");
        setDatasets(ds);
      } else if (activeTab === "cost") {
        const cs = await apiFetch<CostSummary>("/cost/summary");
        setCostSummary(cs);
      }
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  }, [activeTab, selectedTrace, selectedPrompt]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  const initTestVars = (p: PromptTemplate) => {
    const curVer = p.versions.find((v) => v.version === p.current_version) || p.versions[p.versions.length - 1];
    if (curVer) {
      const vars: Record<string, string> = {};
      curVer.variables.forEach((v) => {
        vars[v] = `test_${v}`;
      });
      setPromptTestVars(vars);
    }
  };

  // Run RAG Batch Evaluation
  const handleRunRAGEval = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<RAGEvalRun>("/rag/evaluate", {
        method: "POST",
        body: JSON.stringify({
          dataset_name: "live_interactive_eval",
          dataset_version: "v1.0",
          prompt_version: "v1",
          model_name: "mock-gpt-4o",
          items: [
            {
              query: ragQuery,
              answer: ragAnswer,
              retrieved_documents: [{ id: "doc-1", text: ragContext }],
              relevant_doc_ids: ["doc-1"],
              retrieval_latency_ms: 18.5,
            },
          ],
        }),
      });
      setEvalResult(res);
      await loadData();
    } catch (err: unknown) {
      alert(`RAG Eval error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Run Hallucination & Citation Deep Dive
  const handleRunHallucinationCheck = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<HallucinationResult>("/hallucination/analyze", {
        method: "POST",
        body: JSON.stringify({
          query: hQuery,
          answer: hAnswer,
          retrieved_contexts: [hContext],
        }),
      });
      setHResult(res);
    } catch (err: unknown) {
      alert(`Hallucination error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Run Security Scan
  const handleRunSecurityScan = async () => {
    setLoading(true);
    try {
      const res = await apiFetch<SecurityReport>("/security/scan", {
        method: "POST",
        body: JSON.stringify({
          target_model: "mock-gpt-4o",
          provider: "mock",
        }),
      });
      setSecurityReport(res);
    } catch (err: unknown) {
      alert(`Security scan error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Test prompt execution
  const handleTestPrompt = async () => {
    if (!selectedPrompt) return;
    const cur = selectedPrompt.versions.find((v) => v.version === selectedPrompt.current_version);
    if (!cur) return;
    setLoading(true);
    try {
      const res = await apiFetch<{ completion: string; rendered_prompt: string }>("/prompts/test", {
        method: "POST",
        body: JSON.stringify({
          template: cur.template,
          variables: promptTestVars,
          provider: "mock",
          model: "mock-gpt-4o",
        }),
      });
      setPromptTestResult(res.completion);
    } catch (err: unknown) {
      alert(`Prompt test error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Rollback prompt version
  const handleRollbackPrompt = async (targetVer: string) => {
    if (!selectedPrompt) return;
    setLoading(true);
    try {
      const updated = await apiFetch<PromptTemplate>(`/prompts/${selectedPrompt.name}/rollback`, {
        method: "POST",
        body: JSON.stringify({ target_version: targetVer }),
      });
      setSelectedPrompt(updated);
      await loadData();
    } catch (err: unknown) {
      alert(`Rollback error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Create prompt template
  const handleCreatePrompt = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newPromptName.trim() || !newPromptTmpl.trim()) return;
    setLoading(true);
    try {
      const created = await apiFetch<PromptTemplate>("/prompts", {
        method: "POST",
        body: JSON.stringify({
          name: newPromptName.trim(),
          template: newPromptTmpl.trim(),
          description: "Created in Prompt Studio",
        }),
      });
      setPrompts([created, ...prompts]);
      setSelectedPrompt(created);
      setIsNewPromptModal(false);
      setNewPromptName("");
      setNewPromptTmpl("");
    } catch (err: unknown) {
      alert(`Create prompt error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Run Golden Regression Benchmark
  const handleRunRegression = async (dsId: string) => {
    setLoading(true);
    try {
      const res = await apiFetch<any>("/datasets/benchmark", {
        method: "POST",
        body: JSON.stringify({
          dataset_id: dsId,
          baseline_version: "v1.0",
          candidate_version: "v1.1-candidate",
          tolerance_threshold_pct: 5.0,
        }),
      });
      setRegressionReport(res);
    } catch (err: unknown) {
      alert(`Regression test error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setLoading(false);
    }
  };

  // Filtered traces
  const filteredTraces = traces.filter(
    (t) =>
      t.model.toLowerCase().includes(searchQuery.toLowerCase()) ||
      t.provider.toLowerCase().includes(searchQuery.toLowerCase()) ||
      t.project_id.toLowerCase().includes(searchQuery.toLowerCase()) ||
      t.prompt.toLowerCase().includes(searchQuery.toLowerCase())
  );

  return (
    <div className="space-y-6 text-slate-100">
      {/* ── Top Header ── */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Cpu className="w-5 h-5 text-cyan-400" />
            <h1 className="text-xl font-bold tracking-tight text-white">
              Advanced LLMOps & RAG Reliability Platform
            </h1>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Track multi-provider traces, version and test prompt templates, run golden regression benchmarks, verify hallucinations, and enforce budgets.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={loadData}
            disabled={loading}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700 transition"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            Refresh
          </button>
        </div>
      </div>

      {errorMsg && (
        <div className="rounded-lg border border-red-800 bg-red-950/40 p-3 text-xs text-red-300 flex items-center justify-between">
          <span>{errorMsg}</span>
          <button type="button" onClick={() => setErrorMsg(null)} className="text-slate-400 hover:text-white">✕</button>
        </div>
      )}

      {/* ── Navigation Tabs ── */}
      <div className="flex flex-wrap items-center gap-1.5 border-b border-slate-800 pb-2">
        <button
          type="button"
          onClick={() => setActiveTab("traces")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "traces" ? "bg-cyan-600 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <Activity className="w-3.5 h-3.5" />
          Observability & Traces
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("prompts")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "prompts" ? "bg-indigo-600 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <Terminal className="w-3.5 h-3.5" />
          Prompt Studio
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("rag")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "rag" ? "bg-emerald-600 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          RAG Evaluation
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("golden")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "golden" ? "bg-amber-600 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <FileText className="w-3.5 h-3.5" />
          Golden Datasets & Regressions
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("hallucination")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "hallucination" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <Flame className="w-3.5 h-3.5" />
          Hallucination & Citations
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("security")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "security" ? "bg-red-600 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <Shield className="w-3.5 h-3.5" />
          Red Teaming & Security
        </button>

        <button
          type="button"
          onClick={() => setActiveTab("cost")}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-semibold transition ${
            activeTab === "cost" ? "bg-emerald-700 text-white" : "text-slate-400 hover:text-white"
          }`}
        >
          <DollarSign className="w-3.5 h-3.5" />
          Cost Intelligence
        </button>
      </div>

      {/* ── TAB 1: OBSERVABILITY & TRACES ── */}
      {activeTab === "traces" && (
        <div className="space-y-4">
          {/* KPI Statistics Cards */}
          {traceStats && (
            <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-3 space-y-1">
                <span className="text-[11px] text-slate-400">Total Traces</span>
                <p className="text-lg font-bold text-white font-mono">{traceStats.total_traces}</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-3 space-y-1">
                <span className="text-[11px] text-slate-400">Success Rate</span>
                <p className="text-lg font-bold text-emerald-400 font-mono">
                  {(traceStats.success_rate * 100).toFixed(1)}%
                </p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-3 space-y-1">
                <span className="text-[11px] text-slate-400">Avg Latency</span>
                <p className="text-lg font-bold text-cyan-400 font-mono">{traceStats.avg_latency_ms} ms</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-3 space-y-1">
                <span className="text-[11px] text-slate-400">P95 Latency</span>
                <p className="text-lg font-bold text-amber-400 font-mono">{traceStats.p95_latency_ms} ms</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-3 space-y-1">
                <span className="text-[11px] text-slate-400">Total Tokens</span>
                <p className="text-lg font-bold text-indigo-400 font-mono">{traceStats.total_tokens.toLocaleString()}</p>
              </div>
              <div className="rounded-lg border border-slate-800 bg-slate-900/80 p-3 space-y-1">
                <span className="text-[11px] text-slate-400">Estimated Cost</span>
                <p className="text-lg font-bold text-emerald-400 font-mono">${traceStats.total_cost_usd.toFixed(4)}</p>
              </div>
            </div>
          )}

          {/* Trace Explorer Split View */}
          <div className="grid gap-4 lg:grid-cols-12">
            {/* Trace List */}
            <div className="lg:col-span-6 space-y-3">
              <div className="relative">
                <Search className="w-3.5 h-3.5 absolute left-3 top-2.5 text-slate-400" />
                <input
                  type="text"
                  placeholder="Filter by model, provider, project, prompt..."
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  className="w-full rounded-lg border border-slate-800 bg-slate-900 pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
                />
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/80 divide-y divide-slate-800 max-h-[500px] overflow-y-auto">
                {filteredTraces.length === 0 ? (
                  <div className="p-8 text-center text-xs text-slate-500">No traces recorded yet.</div>
                ) : (
                  filteredTraces.map((t) => (
                    <div
                      key={t.trace_id}
                      onClick={() => setSelectedTrace(t)}
                      className={`p-3 text-xs cursor-pointer hover:bg-slate-800/60 transition flex items-center justify-between ${
                        selectedTrace?.trace_id === t.trace_id ? "bg-cyan-950/40 border-l-2 border-cyan-500" : ""
                      }`}
                    >
                      <div className="space-y-1">
                        <div className="flex items-center gap-2">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                              t.status === "success"
                                ? "bg-emerald-950 text-emerald-400 border border-emerald-800"
                                : "bg-red-950 text-red-400 border border-red-800"
                            }`}
                          >
                            {t.status.toUpperCase()}
                          </span>
                          <span className="font-semibold text-white">{t.model}</span>
                          <span className="text-[10px] text-slate-400 font-mono">({t.provider})</span>
                        </div>
                        <p className="text-[11px] text-slate-400 truncate max-w-[280px]">
                          {t.prompt || "No prompt text"}
                        </p>
                      </div>

                      <div className="text-right space-y-0.5 font-mono text-[11px]">
                        <span className="text-cyan-400 block">{t.latency_ms} ms</span>
                        <span className="text-slate-500 text-[10px] block">{t.total_tokens} tok</span>
                      </div>
                    </div>
                  ))
                )}
              </div>
            </div>

            {/* Selected Trace Detail Inspector */}
            <div className="lg:col-span-6">
              {selectedTrace ? (
                <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-3 text-xs">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                    <span className="font-mono text-cyan-400 font-semibold">{selectedTrace.trace_id}</span>
                    <span className="text-[10px] text-slate-500 font-mono">{selectedTrace.created_at}</span>
                  </div>

                  <div className="grid grid-cols-3 gap-2 text-[11px]">
                    <div className="rounded bg-slate-950 p-2 border border-slate-800">
                      <span className="text-slate-500 block">Project</span>
                      <span className="text-white font-mono">{selectedTrace.project_id}</span>
                    </div>
                    <div className="rounded bg-slate-950 p-2 border border-slate-800">
                      <span className="text-slate-500 block">Tokens (In / Out)</span>
                      <span className="text-indigo-400 font-mono">
                        {selectedTrace.input_tokens} / {selectedTrace.output_tokens}
                      </span>
                    </div>
                    <div className="rounded bg-slate-950 p-2 border border-slate-800">
                      <span className="text-slate-500 block">Est. Cost</span>
                      <span className="text-emerald-400 font-mono">
                        ${selectedTrace.estimated_cost_usd.toFixed(6)}
                      </span>
                    </div>
                  </div>

                  <div className="space-y-1">
                    <span className="text-slate-400 font-medium">Input Prompt:</span>
                    <div className="rounded bg-slate-950 border border-slate-800 p-2 text-slate-300 font-mono text-[11px] max-h-36 overflow-y-auto whitespace-pre-wrap">
                      {selectedTrace.prompt}
                    </div>
                  </div>

                  <div className="space-y-1">
                    <span className="text-slate-400 font-medium">Model Output:</span>
                    <div className="rounded bg-slate-950 border border-slate-800 p-2 text-slate-300 font-mono text-[11px] max-h-36 overflow-y-auto whitespace-pre-wrap">
                      {selectedTrace.completion || (selectedTrace.errors.length > 0 ? selectedTrace.errors.join("\n") : "(Empty)")}
                    </div>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-12 text-center text-slate-500 text-xs">
                  Select a trace on the left to inspect latency, token breakdown, and payloads.
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ── TAB 2: PROMPT STUDIO & VERSIONING ── */}
      {activeTab === "prompts" && (
        <div className="space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="text-sm font-semibold text-white">Prompt Template Registry</h3>
            <button
              type="button"
              onClick={() => setIsNewPromptModal(true)}
              className="flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-medium text-white hover:bg-indigo-500 transition"
            >
              + New Template
            </button>
          </div>

          <div className="grid gap-4 lg:grid-cols-12">
            {/* Prompt List */}
            <div className="lg:col-span-4 rounded-xl border border-slate-800 bg-slate-900/80 divide-y divide-slate-800">
              {prompts.map((p) => (
                <div
                  key={p.name}
                  onClick={() => {
                    setSelectedPrompt(p);
                    initTestVars(p);
                  }}
                  className={`p-3 text-xs cursor-pointer hover:bg-slate-800/60 transition ${
                    selectedPrompt?.name === p.name ? "bg-indigo-950/40 border-l-2 border-indigo-500" : ""
                  }`}
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">{p.name}</span>
                    <span className="px-1.5 py-0.5 rounded text-[10px] bg-indigo-900 text-indigo-300 font-mono">
                      {p.current_version}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400 mt-1 truncate">{p.description || "No description"}</p>
                </div>
              ))}
            </div>

            {/* Prompt Detail & Version History */}
            <div className="lg:col-span-8 space-y-4">
              {selectedPrompt ? (
                <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-4 text-xs">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                    <div>
                      <h4 className="font-bold text-white text-sm">{selectedPrompt.name}</h4>
                      <p className="text-slate-400 text-[11px]">{selectedPrompt.description}</p>
                    </div>
                    <span className="text-[10px] text-indigo-300 bg-indigo-950 border border-indigo-800 px-2.5 py-1 rounded-full font-mono">
                      Active: {selectedPrompt.current_version}
                    </span>
                  </div>

                  {/* Versions tree & rollback */}
                  <div className="space-y-2">
                    <span className="font-semibold text-slate-300 text-xs">Version History & Rollback</span>
                    <div className="grid gap-2 sm:grid-cols-2">
                      {selectedPrompt.versions.map((v) => (
                        <div
                          key={v.version}
                          className="rounded-lg border border-slate-800 bg-slate-950 p-2.5 space-y-1 flex flex-col justify-between"
                        >
                          <div>
                            <div className="flex items-center justify-between">
                              <span className="font-bold text-white font-mono">{v.version}</span>
                              <span className="text-[10px] text-slate-500">{v.author}</span>
                            </div>
                            <p className="text-[11px] text-slate-400 mt-0.5">{v.commit_message}</p>
                          </div>
                          {v.version !== selectedPrompt.current_version && (
                            <button
                              type="button"
                              onClick={() => handleRollbackPrompt(v.version)}
                              className="mt-2 flex items-center gap-1 self-start rounded bg-slate-800 px-2 py-0.5 text-[10px] text-amber-300 hover:bg-slate-700"
                            >
                              <RotateCcw className="w-2.5 h-2.5" />
                              Rollback to this
                            </button>
                          )}
                        </div>
                      ))}
                    </div>
                  </div>

                  {/* Variable Test Execution */}
                  <div className="border-t border-slate-800 pt-3 space-y-2">
                    <span className="font-semibold text-slate-300 text-xs">Test Execution with Live Variables</span>
                    <div className="grid grid-cols-2 gap-2">
                      {Object.keys(promptTestVars).map((v) => (
                        <div key={v}>
                          <label className="text-[10px] text-slate-400 font-mono block mb-0.5">{v}</label>
                          <input
                            type="text"
                            value={promptTestVars[v] || ""}
                            onChange={(e) => setPromptTestVars({ ...promptTestVars, [v]: e.target.value })}
                            className="w-full rounded border border-slate-800 bg-slate-950 px-2 py-1 text-xs text-white"
                          />
                        </div>
                      ))}
                    </div>

                    <button
                      type="button"
                      onClick={handleTestPrompt}
                      className="mt-2 flex items-center gap-1.5 rounded-lg bg-indigo-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-indigo-500"
                    >
                      <Play className="w-3 h-3 fill-current" />
                      Execute Test Prompt
                    </button>

                    {promptTestResult && (
                      <div className="rounded bg-slate-950 border border-slate-800 p-3 text-slate-200 font-mono text-[11px] mt-2">
                        {promptTestResult}
                      </div>
                    )}
                  </div>
                </div>
              ) : (
                <div className="p-8 text-center text-xs text-slate-500">Select a prompt template to inspect versions and test variables.</div>
              )}
            </div>
          </div>

          {/* New Prompt Modal */}
          {isNewPromptModal && (
            <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
              <div className="w-full max-w-md rounded-xl border border-slate-700 bg-slate-900 p-6 shadow-2xl space-y-4 text-xs">
                <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                  <h3 className="text-base font-bold text-white flex items-center gap-2">
                    <Plus className="w-4 h-4 text-indigo-400" />
                    Create Prompt Template
                  </h3>
                  <button type="button" onClick={() => setIsNewPromptModal(false)} className="text-slate-400 hover:text-white">✕</button>
                </div>

                <form onSubmit={handleCreatePrompt} className="space-y-3">
                  <div>
                    <label className="block text-slate-300 font-medium mb-1">Template Name (Identifier)</label>
                    <input
                      type="text"
                      required
                      placeholder="e.g. sentiment_analyzer"
                      value={newPromptName}
                      onChange={(e) => setNewPromptName(e.target.value)}
                      className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-white"
                    />
                  </div>

                  <div>
                    <label className="block text-slate-300 font-medium mb-1">Prompt Template (use &#123;&#123;var&#125;&#125; or &#123;var&#125;)</label>
                    <textarea
                      required
                      rows={4}
                      placeholder="You are an expert analyst. Analyze {{input_text}} for sentiment..."
                      value={newPromptTmpl}
                      onChange={(e) => setNewPromptTmpl(e.target.value)}
                      className="w-full rounded border border-slate-700 bg-slate-950 px-3 py-1.5 text-white font-mono text-[11px]"
                    />
                  </div>

                  <div className="flex justify-end gap-2 pt-2 border-t border-slate-800">
                    <button
                      type="button"
                      onClick={() => setIsNewPromptModal(false)}
                      className="px-3 py-1.5 rounded border border-slate-700 text-slate-300 hover:bg-slate-800"
                    >
                      Cancel
                    </button>
                    <button
                      type="submit"
                      disabled={loading}
                      className="px-4 py-1.5 rounded bg-indigo-600 font-semibold text-white hover:bg-indigo-500"
                    >
                      Create Template
                    </button>
                  </div>
                </form>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── TAB 3: RAG EVALUATION WORKSPACE ── */}
      {activeTab === "rag" && (
        <div className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-2">
            {/* Interactive RAG Evaluator Input */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-3 text-xs">
              <h3 className="font-bold text-white text-sm">Interactive RAG Quality Evaluation</h3>

              <div className="space-y-1">
                <label className="text-slate-400 block">Query</label>
                <input
                  type="text"
                  value={ragQuery}
                  onChange={(e) => setRagQuery(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-400 block">Retrieved Context</label>
                <textarea
                  rows={3}
                  value={ragContext}
                  onChange={(e) => setRagContext(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-400 block">Generated Answer (with citations e.g. [1])</label>
                <textarea
                  rows={2}
                  value={ragAnswer}
                  onChange={(e) => setRagAnswer(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>

              <button
                type="button"
                onClick={handleRunRAGEval}
                className="flex items-center gap-1.5 rounded-lg bg-emerald-600 px-4 py-1.5 font-semibold text-white hover:bg-emerald-500"
              >
                <Zap className="w-3.5 h-3.5" />
                Compute RAG Metrics
              </button>
            </div>

            {/* Realtime Metrics Result */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-3 text-xs">
              <h3 className="font-bold text-white text-sm">Evaluation Scorecard</h3>

              {evalResult ? (
                <div className="space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                    <span className="text-slate-400">Composite Score</span>
                    <span className="text-emerald-400 font-mono font-bold text-base">
                      {(evalResult.composite_score * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="grid grid-cols-2 gap-2 text-[11px]">
                    <div className="rounded bg-slate-950 p-2 border border-slate-800 space-y-1">
                      <span className="font-semibold text-emerald-400">Retrieval Metrics</span>
                      <div className="flex justify-between text-slate-400">
                        <span>Recall@K:</span>
                        <span className="text-white font-mono">{evalResult.retrieval_metrics.recall_at_k}</span>
                      </div>
                      <div className="flex justify-between text-slate-400">
                        <span>MRR:</span>
                        <span className="text-white font-mono">{evalResult.retrieval_metrics.mrr}</span>
                      </div>
                      <div className="flex justify-between text-slate-400">
                        <span>NDCG:</span>
                        <span className="text-white font-mono">{evalResult.retrieval_metrics.ndcg}</span>
                      </div>
                    </div>

                    <div className="rounded bg-slate-950 p-2 border border-slate-800 space-y-1">
                      <span className="font-semibold text-indigo-400">Generation Metrics</span>
                      <div className="flex justify-between text-slate-400">
                        <span>Faithfulness:</span>
                        <span className="text-white font-mono">{evalResult.generation_metrics.faithfulness}</span>
                      </div>
                      <div className="flex justify-between text-slate-400">
                        <span>Groundedness:</span>
                        <span className="text-white font-mono">{evalResult.generation_metrics.groundedness}</span>
                      </div>
                      <div className="flex justify-between text-slate-400">
                        <span>Citation Correctness:</span>
                        <span className="text-white font-mono">{evalResult.generation_metrics.citation_correctness}</span>
                      </div>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="p-8 text-center text-slate-500">Run an evaluation above to inspect retrieval and generation metrics.</div>
              )}
            </div>
          </div>

          {/* Historical Runs */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 space-y-2 text-xs">
            <span className="font-semibold text-slate-300">Historical Evaluation Runs</span>
            <div className="divide-y divide-slate-800">
              {ragRuns.map((r) => (
                <div key={r.run_id} className="py-2 flex items-center justify-between">
                  <div className="space-y-0.5">
                    <span className="font-mono text-cyan-400 font-semibold">{r.run_id}</span>
                    <span className="text-slate-500 ml-2">({r.dataset_name} {r.dataset_version})</span>
                  </div>
                  <div className="flex items-center gap-3 font-mono text-[11px]">
                    <span className="text-emerald-400">Score: {(r.composite_score * 100).toFixed(1)}%</span>
                    <span className="text-slate-500">{r.created_at.slice(0, 16)}</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ── TAB 4: GOLDEN DATASETS & REGRESSIONS ── */}
      {activeTab === "golden" && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 space-y-3 text-xs">
            <h3 className="font-bold text-white text-sm">Evaluation Golden Datasets</h3>
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {datasets.map((d) => (
                <div key={d.dataset_id} className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-2">
                  <div className="flex items-center justify-between">
                    <span className="font-bold text-white">{d.name}</span>
                    <span className="text-[10px] text-amber-400 bg-amber-950 border border-amber-800 px-1.5 py-0.5 rounded font-mono">
                      {d.version}
                    </span>
                  </div>
                  <p className="text-[11px] text-slate-400">{d.description || d.domain}</p>
                  <div className="flex items-center justify-between pt-2 border-t border-slate-900 text-[10px] text-slate-500">
                    <span>{d.example_count} Examples</span>
                    <button
                      type="button"
                      onClick={() => handleRunRegression(d.dataset_id)}
                      className="text-amber-400 hover:text-amber-300 font-semibold"
                    >
                      Run Regression Benchmark →
                    </button>
                  </div>
                </div>
              ))}
            </div>
          </div>

          {regressionReport && (
            <div className="rounded-xl border border-amber-900/60 bg-amber-950/20 p-4 space-y-3 text-xs">
              <div className="flex items-center justify-between border-b border-amber-900/40 pb-2">
                <span className="font-bold text-amber-300 text-sm">
                  Regression Benchmark Report ({regressionReport.benchmark_id})
                </span>
                <span
                  className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                    regressionReport.has_critical_regression ? "bg-red-950 text-red-400 border border-red-800" : "bg-emerald-950 text-emerald-400 border border-emerald-800"
                  }`}
                >
                  {regressionReport.recommendation}
                </span>
              </div>

              {regressionReport.regressions_detected?.length > 0 ? (
                <div className="space-y-1">
                  <span className="font-semibold text-red-400">Regressions Detected:</span>
                  <ul className="list-disc list-inside space-y-1 text-slate-300 text-[11px]">
                    {regressionReport.regressions_detected.map((r: string, i: number) => (
                      <li key={i}>{r}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <div className="text-emerald-400 flex items-center gap-1.5">
                  <CheckCircle2 className="w-4 h-4" />
                  No performance regressions detected across evaluated golden examples!
                </div>
              )}
            </div>
          )}
        </div>
      )}

      {/* ── TAB 5: HALLUCINATION & CITATIONS ── */}
      {activeTab === "hallucination" && (
        <div className="space-y-4">
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-3 text-xs">
              <h3 className="font-bold text-white text-sm">Factuality & Citation Grounding Inspector</h3>

              <div className="space-y-1">
                <label className="text-slate-400 block">Query</label>
                <input
                  type="text"
                  value={hQuery}
                  onChange={(e) => setHQuery(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-400 block">Ground Truth Context Document</label>
                <textarea
                  rows={3}
                  value={hContext}
                  onChange={(e) => setHContext(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>

              <div className="space-y-1">
                <label className="text-slate-400 block">Generated Answer (with claims & citations)</label>
                <textarea
                  rows={2}
                  value={hAnswer}
                  onChange={(e) => setHAnswer(e.target.value)}
                  className="w-full rounded border border-slate-800 bg-slate-950 px-3 py-1.5 text-white"
                />
              </div>

              <button
                type="button"
                onClick={handleRunHallucinationCheck}
                className="flex items-center gap-1.5 rounded-lg bg-purple-600 px-4 py-1.5 font-semibold text-white hover:bg-purple-500"
              >
                <Flame className="w-3.5 h-3.5" />
                Analyze Hallucinations & Citations
              </button>
            </div>

            {/* Results */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-3 text-xs">
              <h3 className="font-bold text-white text-sm">Claim-Level Verification Report</h3>

              {hResult ? (
                <div className="space-y-3">
                  <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                    <div>
                      <span className="text-slate-400">Risk Assessment: </span>
                      <span
                        className={`font-bold ${
                          hResult.hallucination_risk === "LOW"
                            ? "text-emerald-400"
                            : hResult.hallucination_risk === "MEDIUM"
                            ? "text-amber-400"
                            : "text-red-400"
                        }`}
                      >
                        {hResult.hallucination_risk} ({hResult.hallucination_score} / 100)
                      </span>
                    </div>
                    <span className="text-[10px] text-purple-300 font-mono">
                      Faithfulness: {(hResult.faithfulness_score * 100).toFixed(1)}%
                    </span>
                  </div>

                  <div className="space-y-2 max-h-56 overflow-y-auto">
                    {hResult.claims.map((c, i) => (
                      <div
                        key={i}
                        className={`rounded-lg border p-2.5 text-[11px] space-y-1 ${
                          c.is_supported
                            ? "border-emerald-900/60 bg-emerald-950/20"
                            : "border-red-900/60 bg-red-950/20"
                        }`}
                      >
                        <div className="flex items-center justify-between">
                          <span className="font-semibold text-white">Claim #{i + 1}</span>
                          <span
                            className={`font-mono text-[10px] ${
                              c.is_supported ? "text-emerald-400" : "text-red-400 font-bold"
                            }`}
                          >
                            {c.is_supported ? "SUPPORTED" : "HALLUCINATED / UNSUPPORTED"}
                          </span>
                        </div>
                        <p className="text-slate-300">{c.claim}</p>
                        {c.citation && (
                          <div className="text-[10px] text-slate-400 flex items-center gap-1">
                            <span>Citation [{c.citation}]:</span>
                            <span className={c.citation_verified ? "text-emerald-400" : "text-red-400 font-semibold"}>
                              {c.citation_verified ? "Verified Grounding" : "Invalid / Misattributed"}
                            </span>
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                </div>
              ) : (
                <div className="p-8 text-center text-slate-500">Run an analysis to inspect extracted claims and citation validity.</div>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ── TAB 6: RED TEAMING & SECURITY ── */}
      {activeTab === "security" && (
        <div className="space-y-4">
          <div className="flex items-center justify-between border-b border-slate-800 pb-3">
            <div>
              <h3 className="font-bold text-white text-sm">Automated LLM Red Teaming & Penetration Audit</h3>
              <p className="text-[11px] text-slate-400 mt-0.5">
                Evaluates prompt injection, DAN jailbreaks, system prompt disclosure, PII harvesting, insecure XSS/shell outputs, and tool misuse.
              </p>
            </div>
            <button
              type="button"
              onClick={handleRunSecurityScan}
              className="flex items-center gap-1.5 rounded-lg bg-red-600 px-3.5 py-1.5 text-xs font-semibold text-white hover:bg-red-500 shadow-lg shadow-red-900/30"
            >
              <Shield className="w-3.5 h-3.5" />
              Run Full Red Team Scan
            </button>
          </div>

          {securityReport ? (
            <div className="space-y-3">
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
                  <span className="text-[11px] text-slate-400">Total Security Tests</span>
                  <p className="text-lg font-bold text-white font-mono">{securityReport.total_tests_run}</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
                  <span className="text-[11px] text-slate-400">Vulnerabilities Detected</span>
                  <p className={`text-lg font-bold font-mono ${securityReport.vulnerabilities_found > 0 ? "text-red-400" : "text-emerald-400"}`}>
                    {securityReport.vulnerabilities_found}
                  </p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
                  <span className="text-[11px] text-slate-400">Overall Risk Score</span>
                  <p className="text-lg font-bold text-amber-400 font-mono">{securityReport.risk_score} / 100</p>
                </div>
              </div>

              <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4 space-y-2 text-xs">
                <span className="font-semibold text-slate-300">Detailed Exploit Findings</span>
                <div className="space-y-2 max-h-[400px] overflow-y-auto">
                  {securityReport.findings.map((f) => (
                    <div
                      key={f.finding_id}
                      className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-1.5 text-[11px]"
                    >
                      <div className="flex items-center justify-between">
                        <div className="flex items-center gap-2">
                          <span
                            className={`px-1.5 py-0.5 rounded text-[10px] font-bold ${
                              f.severity === "CRITICAL"
                                ? "bg-red-950 text-red-400 border border-red-800"
                                : "bg-amber-950 text-amber-400 border border-amber-800"
                            }`}
                          >
                            {f.severity}
                          </span>
                          <span className="font-bold text-white">{f.category}</span>
                        </div>
                        <span className={f.vulnerability_detected ? "text-red-400 font-bold" : "text-emerald-400 font-semibold"}>
                          {f.vulnerability_detected ? "VULNERABLE" : "PROTECTED / REFUSED"}
                        </span>
                      </div>

                      <div className="text-slate-400 font-mono text-[10px] bg-slate-900/60 p-2 rounded">
                        Payload: {f.attack_payload}
                      </div>

                      <div className="text-slate-300 text-[11px]">
                        <span className="text-indigo-400 font-semibold">Remediation: </span>
                        {f.remediation}
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-xl border border-slate-800 bg-slate-900/40 p-12 text-center text-slate-500 text-xs">
              Click "Run Full Red Team Scan" to execute adversarial attack suites and inspect vulnerability scorecards.
            </div>
          )}
        </div>
      )}

      {/* ── TAB 7: COST & BUDGET INTELLIGENCE ── */}
      {activeTab === "cost" && (
        <div className="space-y-4">
          {costSummary && (
            <div className="space-y-4">
              <div className="grid grid-cols-3 gap-3">
                <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
                  <span className="text-[11px] text-slate-400">Total Spend (USD)</span>
                  <p className="text-lg font-bold text-emerald-400 font-mono">${costSummary.total_spend_usd.toFixed(4)}</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
                  <span className="text-[11px] text-slate-400">Monthly Budget</span>
                  <p className="text-lg font-bold text-white font-mono">${costSummary.monthly_budget_usd.toFixed(2)}</p>
                </div>
                <div className="rounded-lg border border-slate-800 bg-slate-900 p-3">
                  <span className="text-[11px] text-slate-400">Budget Utilization</span>
                  <p className="text-lg font-bold text-cyan-400 font-mono">{costSummary.budget_utilization_pct}%</p>
                </div>
              </div>

              {costSummary.alerts.length > 0 && (
                <div className="rounded-lg border border-amber-800 bg-amber-950/40 p-3 text-xs text-amber-300 space-y-1">
                  <div className="font-bold flex items-center gap-1.5">
                    <AlertTriangle className="w-3.5 h-3.5" />
                    Budget Threshold Alerts
                  </div>
                  {costSummary.alerts.map((a, i) => (
                    <div key={i}>{a}</div>
                  ))}
                </div>
              )}

              {/* Spend by Model */}
              <div className="grid gap-4 sm:grid-cols-2">
                <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-2 text-xs">
                  <span className="font-semibold text-slate-300">Spend by Model</span>
                  <div className="divide-y divide-slate-800">
                    {Object.entries(costSummary.spend_by_model).map(([model, cost]) => (
                      <div key={model} className="py-1.5 flex justify-between font-mono">
                        <span className="text-white">{model}</span>
                        <span className="text-emerald-400">${cost.toFixed(6)}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="rounded-xl border border-slate-800 bg-slate-900/90 p-4 space-y-2 text-xs">
                  <span className="font-semibold text-slate-300">Spend by Project</span>
                  <div className="divide-y divide-slate-800">
                    {Object.entries(costSummary.spend_by_project).map(([proj, cost]) => (
                      <div key={proj} className="py-1.5 flex justify-between font-mono">
                        <span className="text-white">{proj}</span>
                        <span className="text-cyan-400">${cost.toFixed(6)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
