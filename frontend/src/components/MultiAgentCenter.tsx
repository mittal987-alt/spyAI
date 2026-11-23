/**
 * MultiAgentCenter.tsx
 * Phase 4 — Multi-Agent AI Reliability System
 *
 * Features:
 * - Agent Roster (All 7 specialized LangGraph agents with roles & status)
 * - Interactive LangGraph Workflow DAG Visualization
 * - Workflow Execution History & Real-time Launcher
 * - Human-in-the-Loop Approval Queue (Approve / Reject consequential actions)
 * - Live Step-by-Step Execution Logs & Chat Feed
 * - Tool Call Telemetry & Duration Tracker
 * - Synthesized Executive & Evidence-Backed Technical Report Viewer
 */

import { useCallback, useEffect, useState, type ReactNode } from "react";
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Cpu,
  FileText,
  FlaskConical,
  GitBranch,
  Network,
  Play,
  RefreshCw,
  Search,
  ShieldAlert,
  Terminal,
  Zap,
} from "lucide-react";

// ── Types ────────────────────────────────────────────────────────────────────

interface AgentInfo {
  role: string;
  name: string;
  description: string;
  capabilities: string[];
  icon: string;
}

interface WorkflowSummary {
  session_id: string;
  org_id: string;
  task_type: string;
  model_name: string;
  status: "planning" | "running" | "waiting_approval" | "completed" | "failed" | "rejected";
  created_at: string;
  updated_at: string;
}

interface ApprovalRequest {
  approval_id: string;
  session_id: string;
  action: string;
  target: string;
  reason: string;
  risk_level: "low" | "medium" | "high" | "critical";
  status: "pending" | "approved" | "rejected";
  requested_by: string;
  requested_at: string;
  model_name?: string;
  payload?: Record<string, unknown>;
}

interface ExecutionLog {
  log_id: string;
  agent_role: string;
  action: string;
  message: string;
  level: "info" | "warning" | "error" | "success";
  timestamp: string;
  details?: Record<string, unknown>;
}

interface ToolCall {
  call_id: string;
  tool_name: string;
  agent_role: string;
  arguments: Record<string, unknown>;
  output: Record<string, unknown>;
  status: "success" | "error";
  duration_ms: number;
  error_message?: string;
  created_at: string;
}

interface WorkflowDetail {
  session_id: string;
  org_id: string;
  task_type: string;
  model_name: string;
  status: "planning" | "running" | "waiting_approval" | "completed" | "failed" | "rejected";
  plan: string[];
  current_step_index: number;
  completed_steps: string[];
  is_interrupted: boolean;
  pending_approval?: ApprovalRequest | null;
  tool_calls: ToolCall[];
  execution_logs: ExecutionLog[];
  evidence: Array<{ source: string; type: string; description: string; severity?: string }>;
  hypotheses: Array<{ hypothesis_id: string; type: string; description: string; confidence: number }>;
  recommendations: Array<{ agent: string; action: string; priority: string }>;
  final_report?: {
    report_id: string;
    title: string;
    executive_summary: string;
    status: string;
    findings?: Record<string, unknown>;
    recommendations?: string[];
  } | null;
}

// ── API Helpers ──────────────────────────────────────────────────────────────

const API_BASE = "/api/v1/multi-agent";

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(`${API_BASE}${url}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!resp.ok) {
    const errorBody = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(errorBody.detail || `Request failed (${resp.status})`);
  }
  return resp.json() as Promise<T>;
}

// ── Role Icon Renderer ───────────────────────────────────────────────────────

function getAgentIcon(role: string): ReactNode {
  switch (role) {
    case "supervisor":
      return <Network className="w-4 h-4 text-purple-400" />;
    case "monitoring":
      return <Activity className="w-4 h-4 text-emerald-400" />;
    case "diagnostic":
      return <Search className="w-4 h-4 text-blue-400" />;
    case "rag_eval":
      return <BookOpen className="w-4 h-4 text-amber-400" />;
    case "security":
      return <ShieldAlert className="w-4 h-4 text-red-400" />;
    case "experiment":
      return <FlaskConical className="w-4 h-4 text-indigo-400" />;
    case "reporting":
      return <FileText className="w-4 h-4 text-cyan-400" />;
    default:
      return <Cpu className="w-4 h-4 text-slate-400" />;
  }
}

function getStatusBadge(status: string) {
  switch (status) {
    case "completed":
      return <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-emerald-950 text-emerald-400 border border-emerald-800">Completed</span>;
    case "waiting_approval":
      return <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-amber-950 text-amber-400 border border-amber-800 animate-pulse">Waiting Approval</span>;
    case "running":
      return <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-blue-950 text-blue-400 border border-blue-800">Running</span>;
    case "rejected":
      return <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-slate-800 text-slate-400 border border-slate-700">Rejected</span>;
    case "failed":
      return <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-red-950 text-red-400 border border-red-800">Failed</span>;
    default:
      return <span className="px-2 py-0.5 text-xs font-medium rounded-full bg-slate-800 text-slate-400">{status}</span>;
  }
}

// ── Main Component ───────────────────────────────────────────────────────────

export default function MultiAgentCenter() {
  const [agents, setAgents] = useState<AgentInfo[]>([]);
  const [workflows, setWorkflows] = useState<WorkflowSummary[]>([]);
  const [selectedWorkflow, setSelectedWorkflow] = useState<WorkflowDetail | null>(null);
  const [pendingApprovals, setPendingApprovals] = useState<ApprovalRequest[]>([]);
  const [activeTab, setActiveTab] = useState<"overview" | "timeline" | "telemetry" | "report">("overview");

  // Launch modal states
  const [isLaunching, setIsLaunching] = useState(false);
  const [launchModel, setLaunchModel] = useState("credit_risk_v2");
  const [launchTask, setLaunchTask] = useState<string>("drift_investigation");
  const [launchPrompt, setLaunchPrompt] = useState("");
  const [isLoading, setIsLoading] = useState(false);
  const [actionMessage, setActionMessage] = useState<string | null>(null);

  // Load agents and workflows
  const loadData = useCallback(async () => {
    try {
      const [agentsData, workflowsData, approvalsData] = await Promise.all([
        fetchJson<{ agents: AgentInfo[] }>("/agents"),
        fetchJson<{ workflows: WorkflowSummary[] }>("/workflows"),
        fetchJson<{ pending_approvals: ApprovalRequest[] }>("/approvals/pending"),
      ]);
      setAgents(agentsData.agents);
      setWorkflows(workflowsData.workflows);
      setPendingApprovals(approvalsData.pending_approvals);

      if (workflowsData.workflows.length > 0 && !selectedWorkflow) {
        loadWorkflowDetail(workflowsData.workflows[0].session_id);
      }
    } catch (err) {
      console.error("Failed to load multi-agent data", err);
    }
  }, [selectedWorkflow]);

  useEffect(() => {
    loadData();
  }, [loadData]);

  // Load details of selected workflow
  const loadWorkflowDetail = async (sessionId: string) => {
    try {
      setIsLoading(true);
      const detail = await fetchJson<WorkflowDetail>(`/workflows/${sessionId}`);
      setSelectedWorkflow(detail);
    } catch (err) {
      console.error("Failed to load workflow detail", err);
    } finally {
      setIsLoading(false);
    }
  };

  // Launch new workflow
  const handleLaunch = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      setIsLoading(true);
      setActionMessage(null);
      const res = await fetchJson<{ session_id: string }>("/workflows/run", {
        method: "POST",
        body: JSON.stringify({
          model_name: launchModel,
          task_type: launchTask,
          user_request: launchPrompt || undefined,
        }),
      });
      setIsLaunching(false);
      setActionMessage(`Workflow ${res.session_id} launched!`);
      await loadData();
      await loadWorkflowDetail(res.session_id);
    } catch (err: unknown) {
      setActionMessage(`Error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsLoading(false);
    }
  };

  // Approve / Reject human-in-the-loop gate
  const handleDecision = async (sessionId: string, approvalId: string, decision: "approved" | "rejected") => {
    try {
      setIsLoading(true);
      await fetchJson(`/workflows/${sessionId}/approve`, {
        method: "POST",
        body: JSON.stringify({
          approval_id: approvalId,
          decision,
          decision_notes: `Human operator marked ${decision} from Agent Center console.`,
        }),
      });
      await loadData();
      await loadWorkflowDetail(sessionId);
    } catch (err: unknown) {
      alert(`Approval error: ${err instanceof Error ? err.message : String(err)}`);
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="space-y-6 text-slate-100">
      {/* ── Top Header & Launch Trigger ── */}
      <div className="flex flex-col gap-4 sm:flex-row sm:items-center sm:justify-between border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="flex h-2.5 w-2.5 rounded-full bg-emerald-400 animate-pulse" />
            <h1 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
              <Network className="w-5 h-5 text-purple-400" />
              LangGraph Multi-Agent Reliability System
            </h1>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            7 specialized autonomous agents collaborating via stateful LangGraph graph orchestration with human-in-the-loop safety gates.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={loadData}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700 transition"
          >
            <RefreshCw className="w-3.5 h-3.5" />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => setIsLaunching(true)}
            className="flex items-center gap-1.5 rounded-lg bg-purple-600 px-3.5 py-1.5 text-xs font-medium text-white hover:bg-purple-500 shadow-lg shadow-purple-900/30 transition"
          >
            <Play className="w-3.5 h-3.5 fill-current" />
            Launch Multi-Agent Workflow
          </button>
        </div>
      </div>

      {actionMessage && (
        <div className="rounded-lg border border-purple-800 bg-purple-950/40 p-3 text-xs text-purple-300 flex items-center justify-between">
          <span>{actionMessage}</span>
          <button type="button" onClick={() => setActionMessage(null)} className="text-slate-400 hover:text-white">✕</button>
        </div>
      )}

      {/* ── Pending Human-in-the-Loop Approval Banner ── */}
      {pendingApprovals.length > 0 && (
        <div className="rounded-xl border border-amber-800/80 bg-amber-950/30 p-4 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-amber-400 text-sm font-semibold">
              <AlertTriangle className="w-4 h-4" />
              Human-in-the-Loop Action Approvals ({pendingApprovals.length} Pending)
            </div>
            <span className="text-xs text-amber-500 font-mono">Consequential Operation Safety Gate</span>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            {pendingApprovals.map((appr) => (
              <div key={appr.approval_id} className="rounded-lg border border-amber-900/50 bg-slate-900/90 p-3 text-xs space-y-2">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-slate-200 capitalize">{appr.action.replace(/_/g, " ")}</span>
                  <span className="px-2 py-0.5 rounded text-[10px] font-bold bg-red-950 text-red-400 border border-red-800">
                    {appr.risk_level.toUpperCase()} RISK
                  </span>
                </div>
                <p className="text-slate-400">{appr.reason}</p>
                <div className="text-[11px] text-slate-500 font-mono">
                  Target: {appr.target} · Session: {appr.session_id.slice(0, 8)}
                </div>
                <div className="flex items-center gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => handleDecision(appr.session_id, appr.approval_id, "approved")}
                    className="flex-1 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-medium py-1 transition text-center"
                  >
                    ✓ Authorize & Resume
                  </button>
                  <button
                    type="button"
                    onClick={() => handleDecision(appr.session_id, appr.approval_id, "rejected")}
                    className="flex-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-300 font-medium py-1 transition text-center"
                  >
                    ✕ Reject & Abort
                  </button>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Specialized Agent Roster ── */}
      <div>
        <h2 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-3 flex items-center gap-1.5">
          <Terminal className="w-3.5 h-3.5 text-purple-400" />
          Active Specialized Agents (7)
        </h2>
        <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
          {agents.map((agent) => (
            <div
              key={agent.role}
              className="rounded-xl border border-slate-800 bg-slate-900/80 p-3.5 space-y-2 hover:border-slate-700 transition"
            >
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2">
                  <div className="p-1.5 rounded-lg bg-slate-800 border border-slate-700">
                    {getAgentIcon(agent.role)}
                  </div>
                  <span className="text-sm font-semibold text-white">{agent.name}</span>
                </div>
                <span className="h-2 w-2 rounded-full bg-emerald-400" title="Agent Online" />
              </div>
              <p className="text-xs text-slate-400 line-clamp-2">{agent.description}</p>
              <div className="flex flex-wrap gap-1 pt-1">
                {agent.capabilities.slice(0, 2).map((cap, i) => (
                  <span key={i} className="text-[10px] font-mono bg-slate-800 text-slate-300 px-1.5 py-0.5 rounded">
                    {cap}
                  </span>
                ))}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* ── Main Workspace: Left Workflows List / Right Detail Console ── */}
      <div className="grid gap-6 lg:grid-cols-12 min-h-[550px]">
        {/* Left: Workflows History */}
        <div className="lg:col-span-4 rounded-xl border border-slate-800 bg-slate-900/90 p-4 flex flex-col gap-3">
          <div className="flex items-center justify-between border-b border-slate-800 pb-2.5">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400">
              Execution Workflows ({workflows.length})
            </h3>
            <span className="text-[11px] text-slate-500">LangGraph Checkpointed</span>
          </div>

          <div className="flex-1 space-y-2 overflow-y-auto max-h-[460px] pr-1">
            {workflows.length === 0 ? (
              <p className="text-xs text-slate-500 text-center py-8">No workflows recorded yet.</p>
            ) : (
              workflows.map((wf) => (
                <button
                  key={wf.session_id}
                  type="button"
                  onClick={() => loadWorkflowDetail(wf.session_id)}
                  className={`w-full text-left rounded-lg p-3 border text-xs transition ${
                    selectedWorkflow?.session_id === wf.session_id
                      ? "border-purple-600 bg-purple-950/20 text-white"
                      : "border-slate-800 bg-slate-950/40 text-slate-300 hover:border-slate-700"
                  }`}
                >
                  <div className="flex items-center justify-between mb-1">
                    <span className="font-semibold text-white truncate max-w-[140px]">{wf.model_name}</span>
                    {getStatusBadge(wf.status)}
                  </div>
                  <div className="flex items-center justify-between text-slate-400 text-[11px]">
                    <span className="capitalize">{wf.task_type.replace(/_/g, " ")}</span>
                    <span className="font-mono text-[10px] text-slate-500">{wf.session_id.slice(0, 8)}</span>
                  </div>
                </button>
              ))
            )}
          </div>
        </div>

        {/* Right: Active Workflow Detail Console */}
        <div className="lg:col-span-8 rounded-xl border border-slate-800 bg-slate-900/90 p-5 flex flex-col gap-4">
          {selectedWorkflow ? (
            <>
              {/* Workflow Header */}
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between border-b border-slate-800 pb-3">
                <div>
                  <div className="flex items-center gap-2">
                    <h3 className="text-base font-bold text-white">{selectedWorkflow.model_name}</h3>
                    {getStatusBadge(selectedWorkflow.status)}
                    <span className="text-xs font-mono text-purple-400 bg-purple-950/40 border border-purple-800/40 px-2 py-0.5 rounded">
                      {selectedWorkflow.session_id}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 mt-1 capitalize">
                    Task: {selectedWorkflow.task_type.replace(/_/g, " ")} · Plan: {selectedWorkflow.plan?.join(" ➔ ") || "Complete"}
                  </p>
                </div>

                {/* Sub-tabs */}
                <div className="flex items-center gap-1 bg-slate-950 p-1 rounded-lg border border-slate-800 text-xs">
                  <button
                    type="button"
                    onClick={() => setActiveTab("overview")}
                    className={`px-3 py-1 rounded font-medium transition ${
                      activeTab === "overview" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Overview
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("timeline")}
                    className={`px-3 py-1 rounded font-medium transition ${
                      activeTab === "timeline" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Execution Logs ({selectedWorkflow.execution_logs?.length || 0})
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("telemetry")}
                    className={`px-3 py-1 rounded font-medium transition ${
                      activeTab === "telemetry" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Tool Calls ({selectedWorkflow.tool_calls?.length || 0})
                  </button>
                  <button
                    type="button"
                    onClick={() => setActiveTab("report")}
                    className={`px-3 py-1 rounded font-medium transition ${
                      activeTab === "report" ? "bg-purple-600 text-white" : "text-slate-400 hover:text-white"
                    }`}
                  >
                    Final Report
                  </button>
                </div>
              </div>

              {/* ── Sub-tab 1: Overview & Visual Graph ── */}
              {activeTab === "overview" && (
                <div className="space-y-4">
                  {/* Interactive LangGraph Plan DAG */}
                  <div className="rounded-lg border border-slate-800 bg-slate-950 p-3.5 space-y-2">
                    <span className="text-xs font-semibold text-slate-300 flex items-center gap-1.5">
                      <GitBranch className="w-3.5 h-3.5 text-purple-400" />
                      LangGraph Pipeline Execution Graph
                    </span>
                    <div className="flex items-center gap-2 overflow-x-auto py-2">
                      <div className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs font-mono text-purple-300">
                        <Network className="w-3.5 h-3.5" />
                        Supervisor
                      </div>
                      <ArrowRight className="w-3.5 h-3.5 text-slate-600 flex-shrink-0" />

                      {selectedWorkflow.plan?.map((step, idx) => {
                        const isDone = selectedWorkflow.completed_steps?.includes(step);
                        const isCurrent = !isDone && selectedWorkflow.current_step_index === idx;
                        return (
                          <div key={step} className="flex items-center gap-2 flex-shrink-0">
                            <div
                              className={`flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs font-mono capitalize transition ${
                                isDone
                                  ? "border-emerald-800 bg-emerald-950 text-emerald-300"
                                  : isCurrent
                                  ? "border-amber-600 bg-amber-950/60 text-amber-200 animate-pulse"
                                  : "border-slate-800 bg-slate-900 text-slate-500"
                              }`}
                            >
                              {getAgentIcon(step)}
                              {step}
                              {isDone && " ✓"}
                            </div>
                            {idx < selectedWorkflow.plan.length - 1 && (
                              <ArrowRight className="w-3.5 h-3.5 text-slate-600" />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>

                  {/* Evidence & Hypotheses Cards */}
                  <div className="grid gap-3 sm:grid-cols-2">
                    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-2">
                      <span className="text-xs font-semibold text-emerald-400 flex items-center gap-1.5">
                        <CheckCircle2 className="w-3.5 h-3.5" />
                        Collected Evidence ({selectedWorkflow.evidence?.length || 0})
                      </span>
                      <div className="space-y-1.5 max-h-[140px] overflow-y-auto">
                        {selectedWorkflow.evidence?.length === 0 ? (
                          <p className="text-xs text-slate-500 italic">No evidence collected yet.</p>
                        ) : (
                          selectedWorkflow.evidence?.map((ev, i) => (
                            <div key={i} className="text-xs bg-slate-900 border border-slate-800 p-2 rounded text-slate-300">
                              <span className="font-semibold text-white">[{ev.source}]</span> {ev.description}
                            </div>
                          ))
                        )}
                      </div>
                    </div>

                    <div className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-2">
                      <span className="text-xs font-semibold text-amber-400 flex items-center gap-1.5">
                        <AlertCircle className="w-3.5 h-3.5" />
                        Root Cause Hypotheses ({selectedWorkflow.hypotheses?.length || 0})
                      </span>
                      <div className="space-y-1.5 max-h-[140px] overflow-y-auto">
                        {selectedWorkflow.hypotheses?.length === 0 ? (
                          <p className="text-xs text-slate-500 italic">No hypotheses generated yet.</p>
                        ) : (
                          selectedWorkflow.hypotheses?.map((h, i) => (
                            <div key={i} className="text-xs bg-slate-900 border border-slate-800 p-2 rounded text-slate-300">
                              <span className="text-purple-400 font-bold">{Math.round(h.confidence * 100)}%</span> {h.description}
                            </div>
                          ))
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Recommendations */}
                  {selectedWorkflow.recommendations && selectedWorkflow.recommendations.length > 0 && (
                    <div className="rounded-lg border border-purple-900/50 bg-purple-950/20 p-3 space-y-2">
                      <span className="text-xs font-semibold text-purple-300 flex items-center gap-1.5">
                        <Zap className="w-3.5 h-3.5 text-purple-400" />
                        Prioritized Recommendations ({selectedWorkflow.recommendations.length})
                      </span>
                      <div className="grid gap-2 sm:grid-cols-2">
                        {selectedWorkflow.recommendations.map((rec, i) => (
                          <div key={i} className="text-xs rounded border border-purple-800/40 bg-slate-950 p-2 text-slate-200 flex items-start gap-2">
                            <span className="px-1.5 py-0.5 rounded text-[10px] font-bold bg-purple-900 text-purple-200">
                              {rec.priority || "HIGH"}
                            </span>
                            <span>{rec.action}</span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* ── Sub-tab 2: Execution Logs / Step Timeline ── */}
              {activeTab === "timeline" && (
                <div className="space-y-2 overflow-y-auto max-h-[380px] font-mono text-xs pr-1">
                  {selectedWorkflow.execution_logs?.map((log) => {
                    const levelColors: Record<string, string> = {
                      info: "text-blue-400 border-blue-900 bg-blue-950/20",
                      warning: "text-amber-400 border-amber-900 bg-amber-950/20",
                      error: "text-red-400 border-red-900 bg-red-950/20",
                      success: "text-emerald-400 border-emerald-900 bg-emerald-950/20",
                    };
                    return (
                      <div
                        key={log.log_id}
                        className={`rounded border p-2.5 space-y-1 ${levelColors[log.level] || "text-slate-300 border-slate-800"}`}
                      >
                        <div className="flex items-center justify-between text-[11px] text-slate-400">
                          <span className="font-bold uppercase tracking-wider text-purple-300">
                            [{log.agent_role}] {log.action}
                          </span>
                          <span>{new Date(log.timestamp).toLocaleTimeString()}</span>
                        </div>
                        <p className="text-slate-200">{log.message}</p>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* ── Sub-tab 3: Tool Calls Telemetry ── */}
              {activeTab === "telemetry" && (
                <div className="space-y-2 overflow-y-auto max-h-[380px] text-xs">
                  {selectedWorkflow.tool_calls?.length === 0 ? (
                    <p className="text-xs text-slate-500 italic text-center py-8">No tools invoked yet.</p>
                  ) : (
                    selectedWorkflow.tool_calls?.map((tc) => (
                      <div key={tc.call_id} className="rounded-lg border border-slate-800 bg-slate-950 p-3 space-y-1.5">
                        <div className="flex items-center justify-between">
                          <span className="font-mono font-bold text-white flex items-center gap-1.5">
                            <Cpu className="w-3.5 h-3.5 text-blue-400" />
                            {tc.tool_name}
                          </span>
                          <span className="text-[11px] font-mono text-emerald-400">{tc.duration_ms}ms</span>
                        </div>
                        <div className="text-[11px] text-slate-400 font-mono">
                          Caller: <span className="text-purple-300">{tc.agent_role}</span> · Status: {tc.status}
                        </div>
                        <div className="bg-slate-900 p-2 rounded text-[11px] font-mono text-slate-300 overflow-x-auto">
                          Arguments: {JSON.stringify(tc.arguments)}
                        </div>
                      </div>
                    ))
                  )}
                </div>
              )}

              {/* ── Sub-tab 4: Final Report ── */}
              {activeTab === "report" && (
                <div className="space-y-4">
                  {selectedWorkflow.final_report ? (
                    <div className="rounded-xl border border-slate-800 bg-slate-950 p-5 space-y-4">
                      <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                        <h4 className="text-base font-bold text-white">{selectedWorkflow.final_report.title}</h4>
                        <span className="px-2 py-0.5 rounded text-xs font-semibold bg-emerald-950 text-emerald-400 border border-emerald-800">
                          {selectedWorkflow.final_report.status.toUpperCase()}
                        </span>
                      </div>
                      <div className="text-xs text-slate-300 leading-relaxed whitespace-pre-line bg-slate-900/60 p-4 rounded-lg border border-slate-800">
                        {selectedWorkflow.final_report.executive_summary}
                      </div>
                    </div>
                  ) : (
                    <p className="text-xs text-slate-500 italic text-center py-8">
                      Final report is generated in the final step by the Reporting Agent.
                    </p>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="flex flex-col items-center justify-center h-full text-slate-500 py-16">
              <Network className="w-10 h-10 stroke-1 text-slate-700 mb-2" />
              <p className="text-sm">Select or launch a workflow to monitor agent orchestration.</p>
            </div>
          )}
        </div>
      </div>

      {/* ── Launch Workflow Modal ── */}
      {isLaunching && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-xl border border-slate-700 bg-slate-900 p-6 shadow-2xl space-y-4 text-xs">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <h3 className="text-base font-bold text-white flex items-center gap-2">
                <Play className="w-4 h-4 text-purple-400" />
                Launch Multi-Agent Workflow
              </h3>
              <button
                type="button"
                onClick={() => setIsLaunching(false)}
                className="text-slate-400 hover:text-white"
              >
                ✕
              </button>
            </div>

            <form onSubmit={handleLaunch} className="space-y-4">
              <div>
                <label className="block text-slate-300 font-medium mb-1">Target Model Name</label>
                <input
                  type="text"
                  required
                  value={launchModel}
                  onChange={(e) => setLaunchModel(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white focus:border-purple-500 focus:outline-none"
                  placeholder="e.g. credit_risk_v2, customer_churn_xgboost"
                />
              </div>

              <div>
                <label className="block text-slate-300 font-medium mb-1">Investigation Plan / Task Type</label>
                <select
                  value={launchTask}
                  onChange={(e) => setLaunchTask(e.target.value)}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white focus:border-purple-500 focus:outline-none capitalize"
                >
                  <option value="drift_investigation">Drift Investigation (Monitoring ➔ Diagnostic ➔ Reporting)</option>
                  <option value="rag_evaluation">RAG Evaluation (RAG Eval ➔ Security ➔ Reporting)</option>
                  <option value="security_audit">Security Audit (Guardrails ➔ Injection ➔ Hardening)</option>
                  <option value="experiment_analysis">Experiment & Retraining (Monitoring ➔ Retrain ➔ Gated Approval)</option>
                  <option value="full_reliability_audit">Full Reliability Audit (All 7 Agents Collaborative)</option>
                </select>
              </div>

              <div>
                <label className="block text-slate-300 font-medium mb-1">Custom Diagnostic Instructions (Optional)</label>
                <textarea
                  value={launchPrompt}
                  onChange={(e) => setLaunchPrompt(e.target.value)}
                  rows={3}
                  className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-white focus:border-purple-500 focus:outline-none"
                  placeholder="e.g. Test if recent input feature shifts triggered precision drops."
                />
              </div>

              <div className="flex items-center justify-end gap-2 pt-2 border-t border-slate-800">
                <button
                  type="button"
                  onClick={() => setIsLaunching(false)}
                  className="px-3 py-1.5 rounded-lg border border-slate-700 text-slate-300 hover:bg-slate-800 transition"
                >
                  Cancel
                </button>
                <button
                  type="submit"
                  disabled={isLoading}
                  className="px-4 py-1.5 rounded-lg bg-purple-600 hover:bg-purple-500 text-white font-medium transition shadow-lg shadow-purple-900/30"
                >
                  {isLoading ? "Starting Agents..." : "Start Orchestration"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
