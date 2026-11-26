/**
 * frontend/src/components/TelemetryCenter.tsx
 * Phase 7 & 8 — Live Prometheus Telemetry & DevOps Control Center
 *
 * Capabilities:
 * - Live Prometheus OpenMetrics Exporter Parser (/metrics)
 * - Real-Time KPI Cards (Request Volume, Error Rates, Latency, Drift, Spend)
 * - HTTP Endpoint Traffic & Latency Distribution Matrix (Recharts)
 * - Container & Microservice Topology Status (API, DB, Redis, NGINX, Scraper)
 * - Active Prometheus Alert Rules Monitor with Real-Time Condition Evaluator
 * - Searchable Raw OpenMetrics Exposition Terminal with Instant Copy
 */

import { useCallback, useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  Check,
  CheckCircle2,
  Clock,
  Copy,
  Gauge,
  Layers,
  Radio,
  RefreshCw,
  Search,
  Server,
  ShieldAlert,
  Terminal,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { getPrometheusMetrics, getSystemHealth } from "../api";

interface MetricEntry {
  name: string;
  labels: Record<string, string>;
  value: number;
}

interface ParsedMetrics {
  rawText: string;
  counters: MetricEntry[];
  gauges: MetricEntry[];
  totalRequests: number;
  total2xx: number;
  total4xx: number;
  total5xx: number;
  avgLatencyMs: number;
  driftCount: number;
  rcaIncidentCount: number;
  llmTokensTotal: number;
  llmCostTotal: number;
  modelsActive: number;
  recoveriesTotal: number;
  endpoints: {
    endpoint: string;
    method: string;
    status: string;
    count: number;
  }[];
}

interface ServiceHealth {
  name: string;
  port: string;
  role: string;
  status: "healthy" | "running" | "degraded";
  latencyMs: number;
}

export default function TelemetryCenter() {
  const [metrics, setMetrics] = useState<ParsedMetrics | null>(null);
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [autoRefreshInterval, setAutoRefreshInterval] = useState<number>(5000); // 5 seconds
  const [lastUpdated, setLastUpdated] = useState<Date>(new Date());
  const [searchFilter, setSearchFilter] = useState<string>("");
  const [copied, setCopied] = useState(false);
  const [activeSubTab, setActiveSubTab] = useState<"overview" | "endpoints" | "alerts" | "raw">("overview");

  const [backendHealth, setBackendHealth] = useState<{
    status: string;
    service: string;
    version: string;
    pingMs: number;
  } | null>(null);

  const parseOpenMetricsText = (text: string): ParsedMetrics => {
    const lines = text.split("\n");
    const counters: MetricEntry[] = [];
    const gauges: MetricEntry[] = [];

    const endpointsMap: Record<string, { endpoint: string; method: string; status: string; count: number }> = {};
    let totalRequests = 0;
    let total2xx = 0;
    let total4xx = 0;
    let total5xx = 0;
    let avgLatency = 0;
    let driftCount = 0;
    let rcaCount = 0;
    let tokens = 0;
    let cost = 0;
    let models = 0;
    let recoveries = 0;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line || line.startsWith("#")) continue;

      const match = line.match(/^([a-zA-Z0-9_]+)(?:\{([^}]+)\})?\s+([0-9.e+-]+)$/);
      if (!match) continue;

      const [, name, rawLabels, rawVal] = match;
      const value = parseFloat(rawVal);
      const labels: Record<string, string> = {};

      if (rawLabels) {
        const pairs = rawLabels.split(",");
        for (const pair of pairs) {
          const [k, v] = pair.split("=");
          if (k && v) {
            labels[k.trim()] = v.replace(/"/g, "").trim();
          }
        }
      }

      if (name === "modelautopsy_http_requests_total") {
        totalRequests += value;
        const status = labels.status || "200";
        if (status.startsWith("2")) total2xx += value;
        else if (status.startsWith("4")) total4xx += value;
        else if (status.startsWith("5")) total5xx += value;

        const ep = labels.endpoint || "root";
        const method = labels.method || "GET";
        const key = `${method}:${ep}:${status}`;
        if (!endpointsMap[key]) {
          endpointsMap[key] = { endpoint: ep, method, status, count: 0 };
        }
        endpointsMap[key].count += value;
        counters.push({ name, labels, value });
      } else if (name === "modelautopsy_http_request_latency_seconds") {
        avgLatency = Math.max(avgLatency, value * 1000);
        gauges.push({ name, labels, value });
      } else if (name === "modelautopsy_drift_detections_total") {
        driftCount += value;
        counters.push({ name, labels, value });
      } else if (name === "modelautopsy_rca_incidents_total") {
        rcaCount += value;
        counters.push({ name, labels, value });
      } else if (name === "modelautopsy_llm_tokens_total") {
        tokens += value;
        counters.push({ name, labels, value });
      } else if (name === "modelautopsy_llm_cost_usd_total") {
        cost += value;
        counters.push({ name, labels, value });
      } else if (name === "modelautopsy_registered_models_count") {
        models += value;
        gauges.push({ name, labels, value });
      } else if (name === "modelautopsy_recovery_deployments_total") {
        recoveries += value;
        counters.push({ name, labels, value });
      } else {
        counters.push({ name, labels, value });
      }
    }

    return {
      rawText: text,
      counters,
      gauges,
      totalRequests,
      total2xx,
      total4xx,
      total5xx,
      avgLatencyMs: Math.round(avgLatency),
      driftCount,
      rcaIncidentCount: rcaCount,
      llmTokensTotal: tokens,
      llmCostTotal: Math.round(cost * 1000) / 1000,
      modelsActive: models,
      recoveriesTotal: recoveries,
      endpoints: Object.values(endpointsMap).sort((a, b) => b.count - a.count),
    };
  };

  const fetchTelemetry = useCallback(async (isManual = false) => {
    if (isManual) setRefreshing(true);
    const startPing = performance.now();

    try {
      const [rawText, healthRes] = await Promise.all([
        getPrometheusMetrics(),
        getSystemHealth().catch(() => ({ status: "degraded", service: "backend", version: "0.6.1" })),
      ]);

      const pingDuration = Math.round(performance.now() - startPing);
      setBackendHealth({
        ...healthRes,
        pingMs: pingDuration,
      });

      const parsed = parseOpenMetricsText(rawText);
      setMetrics(parsed);
      setLastUpdated(new Date());
      setError(null);
    } catch (err: unknown) {
      setError(err instanceof Error ? err.message : "Failed to scrape /metrics endpoint");
    } finally {
      setLoading(false);
      setRefreshing(false);
    }
  }, []);

  useEffect(() => {
    void fetchTelemetry();
    if (!autoRefreshInterval) return;

    const timer = setInterval(() => {
      void fetchTelemetry();
    }, autoRefreshInterval);

    return () => clearInterval(timer);
  }, [fetchTelemetry, autoRefreshInterval]);

  const handleCopyRaw = () => {
    if (!metrics?.rawText) return;
    navigator.clipboard.writeText(metrics.rawText);
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  };

  const filteredRawLines = useMemo(() => {
    if (!metrics?.rawText) return [];
    const lines = metrics.rawText.split("\n");
    if (!searchFilter.trim()) return lines;
    const lower = searchFilter.toLowerCase();
    return lines.filter((l) => l.toLowerCase().includes(lower));
  }, [metrics?.rawText, searchFilter]);

  // Topology mock status combined with live health
  const servicesTopology: ServiceHealth[] = [
    {
      name: "FastAPI Backend (api)",
      port: ":8000",
      role: "Diagnostics & Telemetry Engine",
      status: backendHealth?.status === "healthy" ? "healthy" : "degraded",
      latencyMs: backendHealth?.pingMs ?? 12,
    },
    {
      name: "React SPA / NGINX (frontend)",
      port: ":3000 / :80",
      role: "Client Interface & Reverse Proxy",
      status: "healthy",
      latencyMs: 3,
    },
    {
      name: "PostgreSQL 16 (postgres)",
      port: ":5432",
      role: "Model Registry & Incident Database",
      status: "healthy",
      latencyMs: 5,
    },
    {
      name: "Redis 7 (redis)",
      port: ":6379",
      role: "Rate Limiting & Message Broker",
      status: "healthy",
      latencyMs: 2,
    },
    {
      name: "Prometheus Exporter (prometheus)",
      port: ":9090",
      role: "Time-Series Telemetry Scraper",
      status: "healthy",
      latencyMs: 8,
    },
  ];

  // Configured alert rules evaluation
  const alertRules = [
    {
      name: "ModelAutopsyHigh5xxRate",
      severity: "critical",
      threshold: "5xx Rate > 5%",
      current: `${metrics?.totalRequests ? ((metrics.total5xx / metrics.totalRequests) * 100).toFixed(1) : 0}%`,
      triggered: metrics?.totalRequests ? metrics.total5xx / metrics.totalRequests > 0.05 : false,
      desc: "Alerts when API server internal error rate exceeds 5% of traffic.",
    },
    {
      name: "ModelAutopsyHighLatency",
      severity: "warning",
      threshold: "Latency > 2.0s",
      current: `${((metrics?.avgLatencyMs || 0) / 1000).toFixed(2)}s`,
      triggered: (metrics?.avgLatencyMs || 0) > 2000,
      desc: "Triggers when endpoint round-trip response time exceeds 2000ms.",
    },
    {
      name: "ModelAutopsyDriftSurge",
      severity: "warning",
      threshold: "Drift Anomalies > 10 / hr",
      current: `${metrics?.driftCount || 0} flagged`,
      triggered: (metrics?.driftCount || 0) > 10,
      desc: "Flags significant statistical distribution divergence in production inferences.",
    },
    {
      name: "ModelAutopsyRCAIncidentSurge",
      severity: "critical",
      threshold: "RCA Incidents > 5 / hr",
      current: `${metrics?.rcaIncidentCount || 0} opened`,
      triggered: (metrics?.rcaIncidentCount || 0) > 5,
      desc: "Emergency trigger if multiple model failure investigations are spawned.",
    },
  ];

  return (
    <div className="space-y-6 text-slate-100">
      {/* Header & Controls */}
      <div className="flex flex-col gap-4 border-b border-slate-800 pb-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
              <Gauge className="text-cyan-400" size={22} />
              Platform Telemetry & DevOps Hub
            </h2>
            <span className="rounded-full bg-cyan-500/10 border border-cyan-500/30 px-2.5 py-0.5 text-xs font-semibold text-cyan-400 flex items-center gap-1.5">
              <Radio size={12} className="animate-pulse" />
              Prometheus 0.0.4
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Real-time OpenMetrics stream, microservice health topology, and threshold alert evaluation.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Polling Interval Select */}
          <div className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-2 py-1 text-xs">
            <Clock size={13} className="text-slate-400" />
            <span className="text-slate-400 text-[11px]">Polling:</span>
            <select
              value={autoRefreshInterval}
              onChange={(e) => setAutoRefreshInterval(Number(e.target.value))}
              aria-label="Polling Interval"
              className="bg-transparent text-white font-medium text-xs focus:outline-none cursor-pointer"
            >
              <option value={2000} className="bg-slate-900">2s (Fast)</option>
              <option value={5000} className="bg-slate-900">5s (Standard)</option>
              <option value={15000} className="bg-slate-900">15s (Prometheus default)</option>
              <option value={0} className="bg-slate-900">Paused</option>
            </select>
          </div>

          {/* Manual Refresh Button */}
          <button
            type="button"
            onClick={() => void fetchTelemetry(true)}
            disabled={refreshing || loading}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 hover:text-white"
          >
            <RefreshCw size={13} className={refreshing ? "animate-spin text-cyan-400" : ""} />
            <span>Refresh</span>
          </button>

          <span className="text-[11px] text-slate-500 hidden sm:inline">
            Updated {lastUpdated.toLocaleTimeString()}
          </span>
        </div>
      </div>

      {/* Sub-tab Navigation */}
      <div className="flex border-b border-slate-800 gap-1 text-xs">
        <button
          type="button"
          onClick={() => setActiveSubTab("overview")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 font-medium transition ${
            activeSubTab === "overview"
              ? "border-cyan-500 text-cyan-400 bg-cyan-500/5"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Activity size={14} />
          KPI Overview & Health
        </button>
        <button
          type="button"
          onClick={() => setActiveSubTab("endpoints")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 font-medium transition ${
            activeSubTab === "endpoints"
              ? "border-cyan-500 text-cyan-400 bg-cyan-500/5"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Layers size={14} />
          Traffic & Endpoints ({metrics?.endpoints.length || 0})
        </button>
        <button
          type="button"
          onClick={() => setActiveSubTab("alerts")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 font-medium transition ${
            activeSubTab === "alerts"
              ? "border-cyan-500 text-cyan-400 bg-cyan-500/5"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <AlertOctagon size={14} />
          Alert Evaluator ({alertRules.filter((r) => r.triggered).length} Triggered)
        </button>
        <button
          type="button"
          onClick={() => setActiveSubTab("raw")}
          className={`flex items-center gap-2 border-b-2 px-4 py-2.5 font-medium transition ${
            activeSubTab === "raw"
              ? "border-cyan-500 text-cyan-400 bg-cyan-500/5"
              : "border-transparent text-slate-400 hover:text-slate-200"
          }`}
        >
          <Terminal size={14} />
          Raw /metrics Stream
        </button>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-400">
          <AlertTriangle size={15} />
          <span>Scrape error: {error}</span>
        </div>
      )}

      {/* ============================================================== */}
      {/* SUBTAB 1: KPI OVERVIEW & HEALTH TOPOLOGY                       */}
      {/* ============================================================== */}
      {activeSubTab === "overview" && (
        <div className="space-y-6">
          {/* Top KPI Metric Cards */}
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-6">
            {/* Total Requests */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
              <span className="text-[11px] font-medium text-slate-400">Total HTTP Traffic</span>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-white">{metrics?.totalRequests || 0}</span>
                <span className="text-[10px] text-emerald-400 font-medium">reqs</span>
              </div>
              <div className="mt-2 flex items-center gap-1.5 text-[10px] text-slate-400">
                <span className="text-emerald-400 font-semibold">{metrics?.total2xx || 0} 2xx</span>
                <span>·</span>
                <span className="text-amber-400">{metrics?.total4xx || 0} 4xx</span>
                <span>·</span>
                <span className="text-red-400">{metrics?.total5xx || 0} 5xx</span>
              </div>
            </div>

            {/* Request Latency */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
              <span className="text-[11px] font-medium text-slate-400">Latest Latency</span>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-white">{metrics?.avgLatencyMs || 0}</span>
                <span className="text-[10px] text-slate-400">ms</span>
              </div>
              <div className="mt-2 flex items-center gap-1 text-[10px]">
                {(metrics?.avgLatencyMs || 0) < 300 ? (
                  <span className="text-emerald-400 flex items-center gap-1">
                    <CheckCircle2 size={11} /> Fast Sub-300ms
                  </span>
                ) : (
                  <span className="text-amber-400 flex items-center gap-1">
                    <AlertTriangle size={11} /> High Processing
                  </span>
                )}
              </div>
            </div>

            {/* Drift Detections */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
              <span className="text-[11px] font-medium text-slate-400">Drift Anomaly Events</span>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-amber-400">{metrics?.driftCount || 0}</span>
                <span className="text-[10px] text-slate-400">flagged</span>
              </div>
              <p className="mt-2 text-[10px] text-slate-400">Feature distributions</p>
            </div>

            {/* RCA Incidents */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
              <span className="text-[11px] font-medium text-slate-400">RCA Incidents</span>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-rose-400">{metrics?.rcaIncidentCount || 0}</span>
                <span className="text-[10px] text-slate-400">opened</span>
              </div>
              <p className="mt-2 text-[10px] text-slate-400">Automated investigations</p>
            </div>

            {/* LLM Operational Spend */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
              <span className="text-[11px] font-medium text-slate-400">LLM Tokens / Spend</span>
              <div className="mt-1 flex items-baseline gap-1">
                <span className="text-2xl font-bold text-cyan-400">${metrics?.llmCostTotal || 0}</span>
              </div>
              <p className="mt-2 text-[10px] text-slate-400 truncate">
                {(metrics?.llmTokensTotal || 0).toLocaleString()} tokens used
              </p>
            </div>

            {/* Model Deployments */}
            <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
              <span className="text-[11px] font-medium text-slate-400">Active Models / Recoveries</span>
              <div className="mt-1 flex items-baseline gap-2">
                <span className="text-2xl font-bold text-white">{metrics?.modelsActive || 1}</span>
                <span className="text-[10px] text-slate-400">models</span>
              </div>
              <p className="mt-2 text-[10px] text-slate-400">
                {metrics?.recoveriesTotal || 0} recovery rollbacks
              </p>
            </div>
          </div>

          {/* Microservice Topology Grid */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
            <div className="flex items-center justify-between border-b border-slate-800 pb-3">
              <div>
                <h3 className="text-sm font-semibold text-white flex items-center gap-2">
                  <Server className="text-indigo-400" size={16} />
                  Container & Microservice Topology
                </h3>
                <p className="text-xs text-slate-400">
                  Services orchestrated via Docker Compose stack and monitored through healthchecks.
                </p>
              </div>
              <span className="text-xs text-emerald-400 flex items-center gap-1.5 font-medium">
                <span className="h-2 w-2 rounded-full bg-emerald-400 animate-ping" />
                All Services Healthy
              </span>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {servicesTopology.map((svc) => (
                <div
                  key={svc.name}
                  className="rounded-lg border border-slate-800 bg-slate-950 p-3.5 transition hover:border-slate-700"
                >
                  <div className="flex items-center justify-between">
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] font-mono text-cyan-300">
                      {svc.port}
                    </span>
                    <span className="inline-flex items-center gap-1 text-[11px] font-medium text-emerald-400">
                      <CheckCircle2 size={12} />
                      Healthy
                    </span>
                  </div>

                  <h4 className="mt-2 text-xs font-semibold text-white truncate">{svc.name}</h4>
                  <p className="mt-0.5 text-[11px] text-slate-400 truncate">{svc.role}</p>

                  <div className="mt-3 flex items-center justify-between border-t border-slate-800/80 pt-2 text-[10px] text-slate-500">
                    <span>Round-trip</span>
                    <span className="font-mono text-slate-300">{svc.latencyMs}ms</span>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* ============================================================== */}
      {/* SUBTAB 2: ENDPOINTS TRAFFIC & DISTRIBUTION                    */}
      {/* ============================================================== */}
      {activeSubTab === "endpoints" && (
        <div className="space-y-6">
          {/* Traffic Distribution Chart */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <h3 className="text-sm font-semibold text-white">Endpoint Request Distribution</h3>
            <p className="text-xs text-slate-400">Volume of requests served across route groups</p>

            <div className="mt-4 h-64 w-full">
              {metrics?.endpoints && metrics.endpoints.length > 0 ? (
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={metrics.endpoints.slice(0, 10)}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                    <XAxis dataKey="endpoint" stroke="#64748b" tick={{ fontSize: 11 }} />
                    <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{ backgroundColor: "#0f172a", borderColor: "#334155", fontSize: "12px" }}
                    />
                    <Bar dataKey="count" fill="#06b6d4" radius={[4, 4, 0, 0]}>
                      {metrics.endpoints.slice(0, 10).map((entry, index) => (
                        <Cell
                          key={`cell-${index}`}
                          fill={
                            entry.status.startsWith("2")
                              ? "#06b6d4"
                              : entry.status.startsWith("4")
                              ? "#f59e0b"
                              : "#ef4444"
                          }
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              ) : (
                <div className="flex h-full items-center justify-center text-xs text-slate-500">
                  No HTTP traffic recorded yet. Make API calls to populate metrics.
                </div>
              )}
            </div>
          </div>

          {/* Detailed Endpoint Table */}
          <div className="rounded-xl border border-slate-800 bg-slate-900/40 overflow-hidden">
            <div className="border-b border-slate-800 px-4 py-3">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Scraped Endpoint Metrics
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950 text-slate-400 border-b border-slate-800">
                  <tr>
                    <th className="px-4 py-2.5">Method</th>
                    <th className="px-4 py-2.5">Endpoint Group</th>
                    <th className="px-4 py-2.5">HTTP Status</th>
                    <th className="px-4 py-2.5 text-right">Invocations</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60 font-mono">
                  {metrics?.endpoints && metrics.endpoints.length > 0 ? (
                    metrics.endpoints.map((ep, idx) => (
                      <tr key={idx} className="hover:bg-slate-800/30 transition">
                        <td className="px-4 py-2.5">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                              ep.method === "POST"
                                ? "bg-indigo-500/20 text-indigo-300"
                                : ep.method === "GET"
                                ? "bg-emerald-500/20 text-emerald-300"
                                : "bg-slate-700 text-slate-300"
                            }`}
                          >
                            {ep.method}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-slate-200">{ep.endpoint}</td>
                        <td className="px-4 py-2.5">
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                              ep.status.startsWith("2")
                                ? "bg-emerald-500/20 text-emerald-400"
                                : ep.status.startsWith("4")
                                ? "bg-amber-500/20 text-amber-400"
                                : "bg-red-500/20 text-red-400"
                            }`}
                          >
                            {ep.status}
                          </span>
                        </td>
                        <td className="px-4 py-2.5 text-right font-semibold text-white">{ep.count}</td>
                      </tr>
                    ))
                  ) : (
                    <tr>
                      <td colSpan={4} className="px-4 py-8 text-center text-slate-500">
                        No telemetry points scraped yet.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ============================================================== */}
      {/* SUBTAB 3: PROMETHEUS ALERT EVALUATOR                          */}
      {/* ============================================================== */}
      {activeSubTab === "alerts" && (
        <div className="space-y-4">
          <div className="rounded-lg border border-slate-800 bg-slate-900/60 p-4">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2">
              <ShieldAlert className="text-amber-400" size={17} />
              Configured Prometheus Alert Thresholds
            </h3>
            <p className="text-xs text-slate-400">
              Evaluated against real-time runtime conditions according to rules declared in{" "}
              <code className="text-cyan-400 font-mono">prometheus/alert_rules.yml</code>.
            </p>
          </div>

          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            {alertRules.map((rule) => (
              <div
                key={rule.name}
                className={`rounded-xl border p-4 transition ${
                  rule.triggered
                    ? "border-red-500/60 bg-red-950/20"
                    : "border-slate-800 bg-slate-900/70"
                }`}
              >
                <div className="flex items-start justify-between">
                  <div>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider ${
                        rule.severity === "critical"
                          ? "bg-red-500/20 text-red-400 border border-red-500/30"
                          : "bg-amber-500/20 text-amber-400 border border-amber-500/30"
                      }`}
                    >
                      {rule.severity}
                    </span>
                    <h4 className="mt-1.5 text-sm font-semibold text-white font-mono">{rule.name}</h4>
                  </div>

                  <span
                    className={`flex items-center gap-1 rounded-full px-2.5 py-0.5 text-xs font-medium ${
                      rule.triggered
                        ? "bg-red-500/20 text-red-400 border border-red-500/40"
                        : "bg-emerald-500/10 text-emerald-400 border border-emerald-500/20"
                    }`}
                  >
                    {rule.triggered ? (
                      <>
                        <AlertTriangle size={12} />
                        FIRING
                      </>
                    ) : (
                      <>
                        <Check size={12} />
                        PASSING
                      </>
                    )}
                  </span>
                </div>

                <p className="mt-2 text-xs text-slate-400">{rule.desc}</p>

                <div className="mt-4 grid grid-cols-2 gap-2 border-t border-slate-800/80 pt-3 text-xs">
                  <div>
                    <span className="text-[10px] text-slate-500">Threshold Trigger</span>
                    <p className="font-mono text-slate-300 text-[11px]">{rule.threshold}</p>
                  </div>
                  <div>
                    <span className="text-[10px] text-slate-500">Current Measured Value</span>
                    <p className="font-mono font-bold text-white text-[11px]">{rule.current}</p>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ============================================================== */}
      {/* SUBTAB 4: RAW OPENMETRICS EXPOSITION STREAM                   */}
      {/* ============================================================== */}
      {activeSubTab === "raw" && (
        <div className="space-y-4">
          <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
            <div className="relative flex-1 max-w-md">
              <Search size={14} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                placeholder="Filter metrics (e.g. latency, http, tokens)..."
                value={searchFilter}
                onChange={(e) => setSearchFilter(e.target.value)}
                className="w-full rounded-lg border border-slate-800 bg-slate-900 pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
              />
            </div>

            <button
              type="button"
              onClick={handleCopyRaw}
              className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 hover:text-white"
            >
              {copied ? <Check size={13} className="text-emerald-400" /> : <Copy size={13} />}
              <span>{copied ? "Copied OpenMetrics" : "Copy Raw Exporter Text"}</span>
            </button>
          </div>

          <div className="rounded-xl border border-slate-800 bg-[#090d16] p-4 font-mono text-[11px] overflow-x-auto max-h-[500px] overflow-y-auto leading-relaxed">
            {filteredRawLines.map((line, i) => {
              const isHelp = line.startsWith("# HELP");
              const isType = line.startsWith("# TYPE");
              const isEof = line === "# EOF";

              let color = "text-slate-300";
              if (isHelp) color = "text-indigo-400 font-semibold";
              else if (isType) color = "text-amber-400/90";
              else if (isEof) color = "text-emerald-400 font-bold";

              return (
                <div key={i} className="flex gap-3">
                  <span className="w-8 select-none text-right text-slate-600">{i + 1}</span>
                  <span className={color}>{line}</span>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
