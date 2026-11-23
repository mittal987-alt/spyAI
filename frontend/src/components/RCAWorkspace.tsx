/**
 * RCAWorkspace.tsx
 * Phase 3 — AI-Powered Root Cause Analysis Workspace
 *
 * Features:
 * - Incident list with filters
 * - Create incident / Quick Analyze
 * - Root cause hypotheses with confidence bars
 * - Feature comparison charts (reference vs current distribution)
 * - Evidence panel with supporting/contradicting evidence
 * - Investigation timeline
 * - Recommendations
 * - Incident resolution controls
 * - Dependency panel
 */

import { useCallback, useEffect, useState, type ReactNode } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Clock,
  GitBranch,
  Info,
  Play,
  RefreshCw,
  Search,
  TrendingDown,
  User,
  XCircle,
  Zap,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

// ── Types ────────────────────────────────────────────────────────────────────

interface Incident {
  incident_id: string;
  model_name: string;
  model_version: string | null;
  triggered_by: string;
  status: "open" | "investigating" | "acknowledged" | "resolved";
  severity: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  created_at: string;
  updated_at: string;
  acknowledged_at: string | null;
  resolved_at: string | null;
  assigned_to: string | null;
  resolution_summary: string | null;
  tags: string[];
}

interface FeatureEvidence {
  feature_name: string;
  ks_statistic: number | null;
  ks_p_value: number | null;
  psi_score: number | null;
  wasserstein_distance: number | null;
  reference_mean: number | null;
  current_mean: number | null;
  reference_std: number | null;
  current_std: number | null;
  missing_rate_reference: number | null;
  missing_rate_current: number | null;
  reference_n: number;
  current_n: number;
  drift_detected: boolean;
  drift_severity: "none" | "low" | "medium" | "high";
  importance_rank: number | null;
}

interface Hypothesis {
  hypothesis_id: string;
  hypothesis_type: string;
  description: string;
  confidence: number;
  supporting_evidence: string[];
  contradicting_evidence: string[];
  affected_features: string[];
  recommended_investigations: string[];
  recommended_actions: string[];
  causation_disclaimer: string;
}

interface RCAReport {
  incident_id: string;
  model_name: string;
  model_version: string | null;
  analysis_timestamp: string;
  incident_summary: string;
  overall_severity: string;
  suspected_root_causes: Hypothesis[];
  feature_evidence: FeatureEvidence[];
  llm_explanation: string;
  llm_provider: string;
  llm_model: string;
  confidence_note: string;
  affected_features: string[];
  recommended_investigations: string[];
  recommended_actions: string[];
  evidence_completeness: "full" | "partial" | "minimal";
  contradicting_evidence: string[];
  drift_summary: Record<string, number | string>;
}

interface TimelineEvent {
  event_id: string;
  incident_id: string;
  timestamp: string;
  event_type: string;
  description: string;
  source: string;
}

// ── API ───────────────────────────────────────────────────────────────────────

const API = "/api/v1/rca";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const r = await fetch(`${API}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!r.ok) {
    const err = await r.json().catch(() => ({ detail: r.statusText }));
    throw new Error(err.detail ?? r.statusText);
  }
  return r.json() as Promise<T>;
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function severityColor(sev: string) {
  const map: Record<string, string> = {
    CRITICAL: "text-red-600 bg-red-50 border-red-200",
    HIGH: "text-orange-600 bg-orange-50 border-orange-200",
    MEDIUM: "text-yellow-700 bg-yellow-50 border-yellow-200",
    LOW: "text-green-700 bg-green-50 border-green-200",
    high: "text-red-600",
    medium: "text-orange-500",
    low: "text-yellow-600",
    none: "text-gray-400",
  };
  return map[sev] ?? "text-gray-500";
}

function statusIcon(status: string) {
  const map: Record<string, ReactNode> = {
    open: <AlertTriangle className="w-4 h-4 text-orange-500" />,
    investigating: <Search className="w-4 h-4 text-blue-500" />,
    acknowledged: <User className="w-4 h-4 text-purple-500" />,
    resolved: <CheckCircle2 className="w-4 h-4 text-green-500" />,
  };
  return map[status] ?? <Clock className="w-4 h-4 text-gray-400" />;
}

function fmtDate(ts: string) {
  const d = new Date(ts);
  return isNaN(d.getTime()) ? ts : d.toLocaleString();
}

function fmtPct(v: number | null | undefined) {
  if (v == null) return "—";
  return (v * 100).toFixed(1) + "%";
}

function fmtNum(v: number | null | undefined, dp = 3) {
  if (v == null) return "—";
  return v.toFixed(dp);
}

function ConfidenceBar({ value }: { value: number }) {
  const pct = Math.round(value * 100);
  const color =
    pct >= 70 ? "bg-red-500" : pct >= 45 ? "bg-orange-400" : "bg-blue-400";
  return (
    <div className="flex items-center gap-2 mt-1">
      <div className="flex-1 h-2 bg-gray-100 rounded-full overflow-hidden">
        <div className={`h-full rounded-full ${color}`} style={{ width: `${pct}%` }} />
      </div>
      <span className="text-xs font-mono text-gray-600 w-10 text-right">{pct}%</span>
    </div>
  );
}

// ── Sub-components ────────────────────────────────────────────────────────────

function IncidentCard({
  incident,
  selected,
  onClick,
}: {
  incident: Incident;
  selected: boolean;
  onClick: () => void;
}) {
  return (
    <button
      onClick={onClick}
      className={`w-full text-left p-3 rounded-lg border transition-all ${
        selected
          ? "border-blue-400 bg-blue-50 shadow-sm"
          : "border-gray-200 bg-white hover:border-gray-300 hover:bg-gray-50"
      }`}
    >
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          {statusIcon(incident.status)}
          <span className="font-medium text-gray-800 text-sm truncate">
            {incident.model_name}
          </span>
        </div>
        <span
          className={`text-xs font-semibold px-1.5 py-0.5 rounded border flex-shrink-0 ${severityColor(incident.severity)}`}
        >
          {incident.severity}
        </span>
      </div>
      <p className="text-xs text-gray-500 mt-1 truncate">
        {incident.triggered_by} · {fmtDate(incident.created_at)}
      </p>
      {incident.tags.length > 0 && (
        <div className="flex gap-1 mt-1 flex-wrap">
          {incident.tags.slice(0, 3).map((t) => (
            <span key={t} className="text-xs bg-gray-100 text-gray-600 px-1.5 py-0.5 rounded">
              {t}
            </span>
          ))}
        </div>
      )}
    </button>
  );
}

function FeatureComparisonChart({
  evidence,
}: {
  evidence: FeatureEvidence[];
}) {
  const drifted = evidence.filter((e) => e.drift_detected).slice(0, 8);
  if (!drifted.length) {
    return (
      <p className="text-sm text-gray-500 italic py-4 text-center">
        No drifted features to display.
      </p>
    );
  }

  const data = drifted.map((e) => ({
    name: e.feature_name,
    "Reference Mean": e.reference_mean ?? 0,
    "Current Mean": e.current_mean ?? 0,
    PSI: e.psi_score ?? 0,
  }));

  return (
    <div className="space-y-4">
      <h4 className="text-sm font-semibold text-gray-700">
        Mean Shift — Reference vs Current (drifted features)
      </h4>
      <ResponsiveContainer width="100%" height={200}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="name"
            tick={{ fontSize: 11 }}
            angle={-30}
            textAnchor="end"
            interval={0}
          />
          <YAxis tick={{ fontSize: 11 }} />
          <Tooltip />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Bar dataKey="Reference Mean" fill="#93c5fd" radius={[3, 3, 0, 0]} />
          <Bar dataKey="Current Mean" fill="#f87171" radius={[3, 3, 0, 0]} />
        </BarChart>
      </ResponsiveContainer>

      <h4 className="text-sm font-semibold text-gray-700 mt-4">
        PSI Score (Population Stability Index)
      </h4>
      <ResponsiveContainer width="100%" height={160}>
        <BarChart data={data} margin={{ top: 4, right: 8, left: 0, bottom: 24 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="#f0f0f0" />
          <XAxis
            dataKey="name"
            tick={{ fontSize: 11 }}
            angle={-30}
            textAnchor="end"
            interval={0}
          />
          <YAxis tick={{ fontSize: 11 }} />
          <Tooltip />
          <Bar dataKey="PSI" radius={[3, 3, 0, 0]}>
            {data.map((d) => (
              <Cell
                key={d.name}
                fill={d.PSI >= 0.25 ? "#ef4444" : d.PSI >= 0.1 ? "#f97316" : "#22c55e"}
              />
            ))}
          </Bar>
        </BarChart>
      </ResponsiveContainer>
    </div>
  );
}

function HypothesisCard({ hyp }: { hyp: Hypothesis }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border border-gray-200 rounded-lg bg-white overflow-hidden">
      <button
        className="w-full text-left p-4 hover:bg-gray-50 transition-colors"
        onClick={() => setOpen(!open)}
      >
        <div className="flex items-start gap-3">
          <TrendingDown className="w-4 h-4 text-orange-500 flex-shrink-0 mt-0.5" />
          <div className="flex-1 min-w-0">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-mono text-gray-500 bg-gray-100 px-1.5 py-0.5 rounded">
                {hyp.hypothesis_type}
              </span>
              {open ? (
                <ChevronDown className="w-4 h-4 text-gray-400" />
              ) : (
                <ChevronRight className="w-4 h-4 text-gray-400" />
              )}
            </div>
            <p className="text-sm text-gray-800 mt-1 leading-snug">{hyp.description}</p>
            <ConfidenceBar value={hyp.confidence} />
          </div>
        </div>
      </button>

      {open && (
        <div className="border-t border-gray-100 p-4 space-y-3 bg-gray-50">
          {/* Causation disclaimer */}
          <div className="flex gap-2 items-start bg-amber-50 border border-amber-200 rounded p-2">
            <Info className="w-3.5 h-3.5 text-amber-500 flex-shrink-0 mt-0.5" />
            <p className="text-xs text-amber-700 italic">{hyp.causation_disclaimer}</p>
          </div>

          {hyp.supporting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-green-700 mb-1">Supporting evidence</p>
              <ul className="space-y-0.5">
                {hyp.supporting_evidence.map((e, i) => (
                  <li key={i} className="text-xs text-gray-700 flex gap-1.5">
                    <CheckCircle2 className="w-3 h-3 text-green-500 flex-shrink-0 mt-0.5" />
                    {e}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {hyp.contradicting_evidence.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-red-600 mb-1">Contradicting evidence</p>
              <ul className="space-y-0.5">
                {hyp.contradicting_evidence.map((e, i) => (
                  <li key={i} className="text-xs text-gray-700 flex gap-1.5">
                    <XCircle className="w-3 h-3 text-red-400 flex-shrink-0 mt-0.5" />
                    {e}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {hyp.recommended_investigations.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-blue-700 mb-1">Recommended investigations</p>
              <ul className="space-y-0.5">
                {hyp.recommended_investigations.map((r, i) => (
                  <li key={i} className="text-xs text-gray-700 flex gap-1.5">
                    <Search className="w-3 h-3 text-blue-400 flex-shrink-0 mt-0.5" />
                    {r}
                  </li>
                ))}
              </ul>
            </div>
          )}

          {hyp.recommended_actions.length > 0 && (
            <div>
              <p className="text-xs font-semibold text-purple-700 mb-1">Recommended actions</p>
              <ul className="space-y-0.5">
                {hyp.recommended_actions.map((a, i) => (
                  <li key={i} className="text-xs text-gray-700 flex gap-1.5">
                    <Zap className="w-3 h-3 text-purple-400 flex-shrink-0 mt-0.5" />
                    {a}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

function FeatureEvidenceTable({ evidence }: { evidence: FeatureEvidence[] }) {
  if (!evidence.length) return <p className="text-sm text-gray-500 italic">No feature evidence.</p>;
  return (
    <div className="overflow-x-auto">
      <table className="text-xs w-full border-collapse">
        <thead>
          <tr className="bg-gray-50 text-gray-600 text-left">
            <th className="px-2 py-2 font-semibold border-b">Feature</th>
            <th className="px-2 py-2 font-semibold border-b">Drift</th>
            <th className="px-2 py-2 font-semibold border-b">PSI</th>
            <th className="px-2 py-2 font-semibold border-b">KS Stat</th>
            <th className="px-2 py-2 font-semibold border-b">KS p-val</th>
            <th className="px-2 py-2 font-semibold border-b">Ref Mean</th>
            <th className="px-2 py-2 font-semibold border-b">Cur Mean</th>
            <th className="px-2 py-2 font-semibold border-b">Missing Δ</th>
          </tr>
        </thead>
        <tbody>
          {evidence.map((e) => (
            <tr
              key={e.feature_name}
              className={`border-b last:border-0 ${e.drift_detected ? "bg-red-50/40" : ""}`}
            >
              <td className="px-2 py-1.5 font-medium text-gray-800">{e.feature_name}</td>
              <td className={`px-2 py-1.5 font-semibold ${severityColor(e.drift_severity)}`}>
                {e.drift_severity}
              </td>
              <td className="px-2 py-1.5 font-mono">{fmtNum(e.psi_score)}</td>
              <td className="px-2 py-1.5 font-mono">{fmtNum(e.ks_statistic)}</td>
              <td className="px-2 py-1.5 font-mono">{fmtNum(e.ks_p_value, 4)}</td>
              <td className="px-2 py-1.5 font-mono">{fmtNum(e.reference_mean)}</td>
              <td className="px-2 py-1.5 font-mono">{fmtNum(e.current_mean)}</td>
              <td className="px-2 py-1.5 font-mono">
                {e.missing_rate_reference != null && e.missing_rate_current != null
                  ? `${fmtPct(e.missing_rate_reference)} → ${fmtPct(e.missing_rate_current)}`
                  : "—"}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function TimelinePanel({ events }: { events: TimelineEvent[] }) {
  if (!events.length) return <p className="text-sm text-gray-500 italic">No events yet.</p>;
  return (
    <ol className="relative border-l-2 border-gray-200 ml-3 space-y-4">
      {events.map((ev) => (
        <li key={ev.event_id} className="ml-4">
          <div className="absolute -left-1.5 w-3 h-3 rounded-full bg-blue-400 border-2 border-white" />
          <p className="text-xs text-gray-500">{fmtDate(ev.timestamp)} · {ev.source}</p>
          <p className="text-sm text-gray-800 font-medium">{ev.description}</p>
          <p className="text-xs text-gray-400 font-mono">{ev.event_type}</p>
        </li>
      ))}
    </ol>
  );
}

// ── Create Incident Panel ─────────────────────────────────────────────────────

interface CreateForm {
  model_name: string;
  model_version: string;
  triggered_by: string;
  severity: "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
  tags: string;
}

function CreateIncidentPanel({ onCreated }: { onCreated: (inc: Incident) => void }) {
  const [form, setForm] = useState<CreateForm>({
    model_name: "",
    model_version: "",
    triggered_by: "drift_alert",
    severity: "MEDIUM",
    tags: "",
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleCreate() {
    if (!form.model_name.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const inc = await apiFetch<Incident>("/incidents", {
        method: "POST",
        body: JSON.stringify({
          model_name: form.model_name.trim(),
          model_version: form.model_version.trim() || null,
          triggered_by: form.triggered_by.trim() || "manual",
          severity: form.severity,
          tags: form.tags
            .split(",")
            .map((t) => t.trim())
            .filter(Boolean),
        }),
      });
      onCreated(inc);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-3">
      <input
        className="w-full border border-gray-300 rounded px-3 py-1.5 text-sm"
        placeholder="Model name *"
        value={form.model_name}
        onChange={(e) => setForm((f) => ({ ...f, model_name: e.target.value }))}
      />
      <div className="flex gap-2">
        <input
          className="flex-1 border border-gray-300 rounded px-3 py-1.5 text-sm"
          placeholder="Model version (optional)"
          value={form.model_version}
          onChange={(e) => setForm((f) => ({ ...f, model_version: e.target.value }))}
        />
        <select
          className="border border-gray-300 rounded px-2 py-1.5 text-sm"
          value={form.severity}
          onChange={(e) =>
            setForm((f) => ({ ...f, severity: e.target.value as CreateForm["severity"] }))
          }
        >
          {["LOW", "MEDIUM", "HIGH", "CRITICAL"].map((s) => (
            <option key={s}>{s}</option>
          ))}
        </select>
      </div>
      <input
        className="w-full border border-gray-300 rounded px-3 py-1.5 text-sm"
        placeholder="Triggered by (e.g. drift_alert, performance_drop)"
        value={form.triggered_by}
        onChange={(e) => setForm((f) => ({ ...f, triggered_by: e.target.value }))}
      />
      <input
        className="w-full border border-gray-300 rounded px-3 py-1.5 text-sm"
        placeholder="Tags (comma-separated)"
        value={form.tags}
        onChange={(e) => setForm((f) => ({ ...f, tags: e.target.value }))}
      />
      {error && <p className="text-xs text-red-600">{error}</p>}
      <button
        onClick={handleCreate}
        disabled={loading || !form.model_name.trim()}
        className="w-full bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium py-2 rounded disabled:opacity-50 transition-colors"
      >
        {loading ? "Creating…" : "Create Incident"}
      </button>
    </div>
  );
}

// ── Resolve Panel ─────────────────────────────────────────────────────────────

function ResolvePanel({
  incident,
  onResolved,
}: {
  incident: Incident;
  onResolved: (inc: Incident) => void;
}) {
  const [summary, setSummary] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function handleResolve() {
    setLoading(true);
    setError(null);
    try {
      const updated = await apiFetch<Incident>(
        `/incidents/${incident.incident_id}/resolve`,
        { method: "POST", body: JSON.stringify({ resolution_summary: summary }) }
      );
      onResolved(updated);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  async function handleAcknowledge() {
    setLoading(true);
    setError(null);
    try {
      const updated = await apiFetch<Incident>(
        `/incidents/${incident.incident_id}/acknowledge`,
        { method: "POST" }
      );
      onResolved(updated);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-3 p-4 border border-gray-200 rounded-lg bg-white">
      <h4 className="text-sm font-semibold text-gray-700">Incident Controls</h4>
      <div className="flex gap-2">
        {incident.status !== "acknowledged" && incident.status !== "resolved" && (
          <button
            onClick={handleAcknowledge}
            disabled={loading}
            className="flex-1 border border-purple-300 text-purple-700 text-xs font-medium py-1.5 rounded hover:bg-purple-50 transition-colors disabled:opacity-50"
          >
            Acknowledge
          </button>
        )}
        {incident.status !== "resolved" && (
          <button
            onClick={handleResolve}
            disabled={loading || !summary.trim()}
            className="flex-1 bg-green-600 hover:bg-green-700 text-white text-xs font-medium py-1.5 rounded transition-colors disabled:opacity-50"
          >
            {loading ? "Resolving…" : "Mark Resolved"}
          </button>
        )}
      </div>
      {incident.status !== "resolved" && (
        <textarea
          rows={2}
          className="w-full border border-gray-300 rounded px-3 py-1.5 text-sm"
          placeholder="Resolution summary (required to resolve)"
          value={summary}
          onChange={(e) => setSummary(e.target.value)}
        />
      )}
      {incident.status === "resolved" && (
        <p className="text-xs text-green-700 italic">{incident.resolution_summary}</p>
      )}
      {error && <p className="text-xs text-red-600">{error}</p>}
    </div>
  );
}

// ── Main Workspace ────────────────────────────────────────────────────────────

type WorkspaceTab = "overview" | "features" | "hypotheses" | "ai" | "timeline" | "deps";

export default function RCAWorkspace() {
  const [incidents, setIncidents] = useState<Incident[]>([]);
  const [total, setTotal] = useState(0);
  const [selected, setSelected] = useState<Incident | null>(null);
  const [report, setReport] = useState<RCAReport | null>(null);
  const [timeline, setTimeline] = useState<TimelineEvent[]>([]);
  const [deps, setDeps] = useState<Record<string, unknown> | null>(null);
  const [activeTab, setActiveTab] = useState<WorkspaceTab>("overview");
  const [loading, setLoading] = useState(false);
  const [analyzing, setAnalyzing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [showCreate, setShowCreate] = useState(false);

  // Filter state
  const [filterStatus, setFilterStatus] = useState("");
  const [filterSeverity, setFilterSeverity] = useState("");

  const fetchIncidents = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ limit: "50" });
      if (filterStatus) params.set("status", filterStatus);
      if (filterSeverity) params.set("severity", filterSeverity);
      const data = await apiFetch<{ incidents: Incident[]; total: number }>(
        `/incidents?${params}`
      );
      setIncidents(data.incidents);
      setTotal(data.total);
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  }, [filterStatus, filterSeverity]);

  useEffect(() => {
    fetchIncidents();
  }, [fetchIncidents]);

  const selectIncident = useCallback(async (inc: Incident) => {
    setSelected(inc);
    setReport(null);
    setTimeline([]);
    setDeps(null);
    setActiveTab("overview");
    setError(null);

    // Load report (may 404 if not analysed yet)
    try {
      const r = await apiFetch<RCAReport>(`/incidents/${inc.incident_id}/report`);
      setReport(r);
    } catch {
      /* not yet analysed */
    }

    // Load timeline
    try {
      const t = await apiFetch<{ events: TimelineEvent[] }>(
        `/incidents/${inc.incident_id}/timeline`
      );
      setTimeline(t.events);
    } catch {
      /* ignore */
    }

    // Load deps
    try {
      const d = await apiFetch<Record<string, unknown>>(
        `/incidents/${inc.incident_id}/dependencies`
      );
      setDeps(d);
    } catch {
      /* ignore */
    }
  }, []);

  async function runAnalysis() {
    if (!selected) return;
    setAnalyzing(true);
    setError(null);
    try {
      // Use empty data as placeholder — real usage passes actual distributions
      const payload = {
        reference_data: {},
        current_data: {},
        provider: "heuristic",
      };
      const r = await apiFetch<RCAReport>(
        `/incidents/${selected.incident_id}/analyze`,
        { method: "POST", body: JSON.stringify(payload) }
      );
      setReport(r);
      // Refresh timeline
      const t = await apiFetch<{ events: TimelineEvent[] }>(
        `/incidents/${selected.incident_id}/timeline`
      );
      setTimeline(t.events);
      // Refresh incident status
      const updated = await apiFetch<Incident>(
        `/incidents/${selected.incident_id}`
      );
      setSelected(updated);
      setIncidents((prev) =>
        prev.map((i) => (i.incident_id === updated.incident_id ? updated : i))
      );
      setActiveTab("hypotheses");
    } catch (e) {
      setError(String(e));
    } finally {
      setAnalyzing(false);
    }
  }

  const workspaceTabs: { id: WorkspaceTab; label: string }[] = [
    { id: "overview", label: "Overview" },
    { id: "features", label: "Feature Evidence" },
    { id: "hypotheses", label: "Root Causes" },
    { id: "ai", label: "AI Explanation" },
    { id: "timeline", label: "Timeline" },
    { id: "deps", label: "Dependencies" },
  ];

  return (
    <div className="flex gap-4 h-full min-h-0">
      {/* ── Left sidebar: incident list ── */}
      <div className="w-72 flex-shrink-0 flex flex-col gap-3">
        {/* Header */}
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-base font-bold text-gray-900">RCA Incidents</h2>
            <p className="text-xs text-gray-500">{total} total</p>
          </div>
          <div className="flex gap-1">
            <button
              onClick={fetchIncidents}
              className="p-1.5 rounded hover:bg-gray-100 text-gray-500"
              title="Refresh"
            >
              <RefreshCw className="w-4 h-4" />
            </button>
            <button
              onClick={() => setShowCreate(!showCreate)}
              className="text-xs bg-blue-600 hover:bg-blue-700 text-white px-2 py-1 rounded transition-colors"
            >
              + New
            </button>
          </div>
        </div>

        {/* Filters */}
        <div className="flex gap-1.5">
          <select
            className="flex-1 border border-gray-200 rounded px-2 py-1 text-xs"
            value={filterStatus}
            onChange={(e) => setFilterStatus(e.target.value)}
          >
            <option value="">All statuses</option>
            {["open", "investigating", "acknowledged", "resolved"].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
          <select
            className="flex-1 border border-gray-200 rounded px-2 py-1 text-xs"
            value={filterSeverity}
            onChange={(e) => setFilterSeverity(e.target.value)}
          >
            <option value="">All severities</option>
            {["LOW", "MEDIUM", "HIGH", "CRITICAL"].map((s) => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </div>

        {/* Create form */}
        {showCreate && (
          <div className="border border-blue-200 rounded-lg p-3 bg-blue-50">
            <p className="text-xs font-semibold text-blue-700 mb-2">Create Incident</p>
            <CreateIncidentPanel
              onCreated={(inc) => {
                setIncidents((prev) => [inc, ...prev]);
                setTotal((t) => t + 1);
                setShowCreate(false);
                selectIncident(inc);
              }}
            />
          </div>
        )}

        {/* Incident list */}
        <div className="flex-1 overflow-y-auto space-y-2 min-h-0">
          {loading && (
            <p className="text-sm text-gray-500 text-center py-4">Loading…</p>
          )}
          {!loading && incidents.length === 0 && (
            <p className="text-sm text-gray-400 text-center py-8 italic">
              No incidents yet. Create one to begin.
            </p>
          )}
          {incidents.map((inc) => (
            <IncidentCard
              key={inc.incident_id}
              incident={inc}
              selected={selected?.incident_id === inc.incident_id}
              onClick={() => selectIncident(inc)}
            />
          ))}
        </div>
      </div>

      {/* ── Right: detail panel ── */}
      <div className="flex-1 min-w-0 flex flex-col gap-3 overflow-hidden">
        {!selected ? (
          <div className="flex-1 flex items-center justify-center text-gray-400">
            <div className="text-center">
              <AlertTriangle className="w-10 h-10 mx-auto mb-3 opacity-30" />
              <p className="text-sm">Select an incident to investigate.</p>
            </div>
          </div>
        ) : (
          <>
            {/* Incident header */}
            <div className="bg-white border border-gray-200 rounded-xl p-4">
              <div className="flex items-start gap-3">
                <div className="flex-1 min-w-0">
                  <div className="flex items-center gap-2 flex-wrap">
                    {statusIcon(selected.status)}
                    <h3 className="font-bold text-gray-900 text-base">{selected.model_name}</h3>
                    {selected.model_version && (
                      <span className="text-xs text-gray-500 font-mono">{selected.model_version}</span>
                    )}
                    <span
                      className={`text-xs font-semibold px-2 py-0.5 rounded border ${severityColor(selected.severity)}`}
                    >
                      {selected.severity}
                    </span>
                    <span className="text-xs text-gray-500 capitalize px-2 py-0.5 rounded bg-gray-100">
                      {selected.status}
                    </span>
                  </div>
                  <p className="text-xs text-gray-500 mt-1">
                    ID: <span className="font-mono">{selected.incident_id.slice(0, 8)}…</span>
                    {" · "}Triggered by: {selected.triggered_by}
                    {" · "}Created: {fmtDate(selected.created_at)}
                  </p>
                  {report && (
                    <p className="text-sm text-gray-700 mt-2">{report.incident_summary}</p>
                  )}
                </div>

                <div className="flex gap-2 flex-shrink-0">
                  <button
                    onClick={runAnalysis}
                    disabled={analyzing}
                    className="flex items-center gap-1.5 bg-blue-600 hover:bg-blue-700 text-white text-sm font-medium px-3 py-1.5 rounded transition-colors disabled:opacity-50"
                  >
                    <Play className="w-3.5 h-3.5" />
                    {analyzing ? "Analysing…" : "Run RCA"}
                  </button>
                </div>
              </div>

              {report && (
                <div className="flex gap-3 mt-3 pt-3 border-t border-gray-100 flex-wrap">
                  <div className="text-xs text-gray-600">
                    <span className="font-semibold">Severity:</span>{" "}
                    <span className={`font-bold ${severityColor(report.overall_severity)}`}>
                      {report.overall_severity}
                    </span>
                  </div>
                  <div className="text-xs text-gray-600">
                    <span className="font-semibold">Features drifted:</span>{" "}
                    {report.drift_summary.drifted_features ?? 0} /{" "}
                    {report.drift_summary.total_features ?? 0}
                  </div>
                  <div className="text-xs text-gray-600">
                    <span className="font-semibold">Hypotheses:</span>{" "}
                    {report.suspected_root_causes.length}
                  </div>
                  <div className="text-xs text-gray-600">
                    <span className="font-semibold">Evidence:</span>{" "}
                    <span className="capitalize">{report.evidence_completeness}</span>
                  </div>
                  <div className="text-xs text-gray-500">
                    Analysis: {fmtDate(report.analysis_timestamp)} via {report.llm_provider}
                  </div>
                </div>
              )}
            </div>

            {error && (
              <div className="bg-red-50 border border-red-200 rounded-lg px-4 py-2 text-sm text-red-700">
                {error}
              </div>
            )}

            {/* Tabs */}
            <div className="flex gap-1 border-b border-gray-200 overflow-x-auto">
              {workspaceTabs.map((t) => (
                <button
                  key={t.id}
                  onClick={() => setActiveTab(t.id)}
                  className={`text-sm px-3 py-1.5 rounded-t whitespace-nowrap transition-colors ${
                    activeTab === t.id
                      ? "border-b-2 border-blue-500 text-blue-600 font-medium"
                      : "text-gray-500 hover:text-gray-700"
                  }`}
                >
                  {t.label}
                </button>
              ))}
            </div>

            {/* Tab content */}
            <div className="flex-1 overflow-y-auto space-y-4 min-h-0">
              {/* Overview */}
              {activeTab === "overview" && (
                <div className="space-y-4">
                  <ResolvePanel
                    incident={selected}
                    onResolved={(updated) => {
                      setSelected(updated);
                      setIncidents((prev) =>
                        prev.map((i) => (i.incident_id === updated.incident_id ? updated : i))
                      );
                    }}
                  />

                  {report && (
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
                      {[
                        {
                          label: "Total Features",
                          value: report.drift_summary.total_features,
                        },
                        {
                          label: "Drifted",
                          value: report.drift_summary.drifted_features,
                          warn: true,
                        },
                        {
                          label: "High Severity",
                          value: report.drift_summary.high_severity,
                          crit: true,
                        },
                        {
                          label: "Hypotheses",
                          value: report.suspected_root_causes.length,
                        },
                      ].map((s) => (
                        <div
                          key={s.label}
                          className={`rounded-lg border p-3 ${
                            s.crit
                              ? "border-red-200 bg-red-50"
                              : s.warn
                              ? "border-orange-200 bg-orange-50"
                              : "border-gray-200 bg-white"
                          }`}
                        >
                          <p className="text-xs text-gray-500">{s.label}</p>
                          <p
                            className={`text-2xl font-bold ${
                              s.crit
                                ? "text-red-600"
                                : s.warn
                                ? "text-orange-600"
                                : "text-gray-800"
                            }`}
                          >
                            {String(s.value ?? 0)}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}

                  {!report && (
                    <div className="text-center py-10 text-gray-400">
                      <Play className="w-8 h-8 mx-auto mb-2 opacity-30" />
                      <p className="text-sm">
                        No analysis yet. Click <strong>Run RCA</strong> to begin.
                      </p>
                    </div>
                  )}
                </div>
              )}

              {/* Feature Evidence */}
              {activeTab === "features" && report && (
                <div className="space-y-4">
                  <FeatureComparisonChart evidence={report.feature_evidence} />
                  <FeatureEvidenceTable evidence={report.feature_evidence} />
                </div>
              )}

              {/* Hypotheses */}
              {activeTab === "hypotheses" && report && (
                <div className="space-y-3">
                  {report.suspected_root_causes.length === 0 ? (
                    <p className="text-sm text-gray-500 italic py-4">
                      No hypotheses generated — insufficient evidence.
                    </p>
                  ) : (
                    report.suspected_root_causes.map((h) => (
                      <HypothesisCard key={h.hypothesis_id} hyp={h} />
                    ))
                  )}

                  {report.contradicting_evidence.length > 0 && (
                    <div className="mt-4 p-3 bg-amber-50 border border-amber-200 rounded-lg">
                      <p className="text-sm font-semibold text-amber-700 mb-2">
                        Overall contradicting evidence
                      </p>
                      <ul className="space-y-1">
                        {report.contradicting_evidence.map((e, i) => (
                          <li key={i} className="text-xs text-amber-700 flex gap-1.5">
                            <XCircle className="w-3 h-3 flex-shrink-0 mt-0.5" />
                            {e}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {/* AI Explanation */}
              {activeTab === "ai" && report && (
                <div className="space-y-3">
                  <div className="bg-amber-50 border border-amber-200 rounded-lg p-3 flex gap-2">
                    <Info className="w-4 h-4 text-amber-500 flex-shrink-0 mt-0.5" />
                    <p className="text-xs text-amber-700">{report.confidence_note}</p>
                  </div>
                  <div className="bg-white border border-gray-200 rounded-lg p-4">
                    <div className="flex items-center gap-2 mb-3">
                      <span className="text-xs bg-gray-100 text-gray-600 px-2 py-0.5 rounded font-mono">
                        {report.llm_provider} · {report.llm_model}
                      </span>
                    </div>
                    <pre className="text-sm text-gray-800 whitespace-pre-wrap font-sans leading-relaxed">
                      {report.llm_explanation}
                    </pre>
                  </div>

                  {/* Recommendations */}
                  {report.recommended_actions.length > 0 && (
                    <div className="bg-blue-50 border border-blue-200 rounded-lg p-4">
                      <p className="text-sm font-semibold text-blue-800 mb-2">
                        Recommended Actions
                      </p>
                      <ul className="space-y-1.5">
                        {report.recommended_actions.map((a, i) => (
                          <li key={i} className="text-sm text-blue-800 flex gap-2">
                            <Zap className="w-3.5 h-3.5 text-blue-400 flex-shrink-0 mt-0.5" />
                            {a}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                  {report.recommended_investigations.length > 0 && (
                    <div className="bg-purple-50 border border-purple-200 rounded-lg p-4">
                      <p className="text-sm font-semibold text-purple-800 mb-2">
                        Recommended Investigations
                      </p>
                      <ul className="space-y-1.5">
                        {report.recommended_investigations.map((inv, i) => (
                          <li key={i} className="text-sm text-purple-800 flex gap-2">
                            <Search className="w-3.5 h-3.5 text-purple-400 flex-shrink-0 mt-0.5" />
                            {inv}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}

              {/* Timeline */}
              {activeTab === "timeline" && (
                <TimelinePanel events={timeline} />
              )}

              {/* Dependencies */}
              {activeTab === "deps" && (
                <div className="space-y-3">
                  <div className="bg-white border border-gray-200 rounded-lg p-4">
                    <div className="flex items-center gap-2 mb-3">
                      <GitBranch className="w-4 h-4 text-gray-500" />
                      <h4 className="text-sm font-semibold text-gray-700">
                        Dependency Graph
                      </h4>
                    </div>
                    {deps ? (
                      <div className="grid grid-cols-3 gap-4">
                        {(["upstream", "downstream", "related_incidents"] as const).map(
                          (key) => (
                            <div key={key}>
                              <p className="text-xs font-semibold text-gray-500 uppercase mb-1">
                                {key.replace("_", " ")}
                              </p>
                              {((deps[key] as string[]) ?? []).length === 0 ? (
                                <p className="text-xs text-gray-400 italic">None</p>
                              ) : (
                                <ul className="space-y-0.5">
                                  {(deps[key] as string[]).map((d) => (
                                    <li
                                      key={d}
                                      className="text-xs text-gray-700 bg-gray-50 px-2 py-1 rounded font-mono"
                                    >
                                      {d}
                                    </li>
                                  ))}
                                </ul>
                              )}
                            </div>
                          )
                        )}
                      </div>
                    ) : (
                      <p className="text-sm text-gray-400 italic">
                        No dependencies defined. Use the API to set upstream/downstream relationships.
                      </p>
                    )}
                  </div>
                  <div className="bg-blue-50 border border-blue-100 rounded p-3 flex gap-2">
                    <Info className="w-4 h-4 text-blue-400 flex-shrink-0" />
                    <p className="text-xs text-blue-700">
                      Dependency relationships are user-defined via{" "}
                      <code className="font-mono">POST /api/v1/rca/incidents/&#123;id&#125;/dependencies</code>.
                      Only explicitly provided relationships are shown — none are inferred.
                    </p>
                  </div>
                </div>
              )}

              {/* No report yet */}
              {activeTab !== "overview" &&
                activeTab !== "timeline" &&
                activeTab !== "deps" &&
                !report && (
                  <div className="text-center py-10 text-gray-400">
                    <Play className="w-8 h-8 mx-auto mb-2 opacity-30" />
                    <p className="text-sm">Run RCA analysis first to see results.</p>
                  </div>
                )}
            </div>
          </>
        )}
      </div>
    </div>
  );
}
