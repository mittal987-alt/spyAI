/**
 * frontend/src/components/LiveStreamingConsole.tsx
 * Phase 10 — Real-Time WebSocket Streaming Console
 *
 * Real-time views:
 * - Live LangGraph Agent Thought Stream (reasoning, tool calls, approvals)
 * - Live Candidate Retraining Progress Bar & Loss Tracker
 * - Real-Time Drift Alert Feed
 * - Active WebSocket Hub Connection Telemetry
 * - Interactive Channel Switcher (Global, Agent Sessions, Training Runs)
 */

import { useCallback, useEffect, useState } from "react";
import {
  Cpu,
  Radio,
  Terminal,
  Zap,
} from "lucide-react";
import axios from "axios";

import { useWebSocket, type WebSocketMessage } from "../hooks/useWebSocket";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  timeout: 10000,
});

interface StreamLogItem {
  id: string;
  type: "agent" | "training" | "drift" | "system";
  title: string;
  content: string;
  timestamp: string;
  badge?: string;
  level?: "info" | "warning" | "error" | "success";
}

interface TrainingStreamState {
  run_id: string;
  epoch: number;
  total_epochs: number;
  percent: number;
  loss: number;
  val_accuracy?: number;
  status: string;
  step_description?: string;
}

export default function LiveStreamingConsole() {
  const [streamLogs, setStreamLogs] = useState<StreamLogItem[]>([]);
  const [trainingState, setTrainingState] = useState<TrainingStreamState | null>(null);
  const [selectedChannel, setSelectedChannel] = useState<string>("global");
  const [customSessionId, setCustomSessionId] = useState<string>("");
  const [filterType, setFilterType] = useState<string>("all");
  const [hubStats, setHubStats] = useState<Record<string, any> | null>(null);
  const [triggering, setTriggering] = useState(false);

  const handleIncomingMessage = useCallback((msg: WebSocketMessage) => {
    const now = new Date().toLocaleTimeString();

    if (msg.type === "agent_thought") {
      const item: StreamLogItem = {
        id: `agent-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
        type: "agent",
        title: `${msg.agent_role?.toUpperCase()} Reasoning · Step ${msg.step_index ?? 0}`,
        content: msg.thought || JSON.stringify(msg.tool_call || {}),
        timestamp: now,
        badge: msg.node || msg.agent_role,
        level: "info",
      };
      setStreamLogs((prev) => [item, ...prev].slice(0, 100));
    } else if (msg.type === "agent_state_update") {
      const isApproval = msg.human_approval_required;
      const item: StreamLogItem = {
        id: `state-${Date.now()}`,
        type: "agent",
        title: `Workflow State: ${msg.status?.toUpperCase()}`,
        content: isApproval
          ? `⚠️ Action requires Human-in-the-Loop review: ${msg.approval_details?.action || "Consequential action"}`
          : `Active agent: ${msg.current_agent}`,
        timestamp: now,
        badge: msg.status,
        level: isApproval ? "warning" : "success",
      };
      setStreamLogs((prev) => [item, ...prev].slice(0, 100));
    } else if (msg.type === "training_progress") {
      setTrainingState({
        run_id: msg.run_id,
        epoch: msg.epoch,
        total_epochs: msg.total_epochs,
        percent: msg.percent_complete,
        loss: msg.loss,
        val_accuracy: msg.val_accuracy,
        status: msg.status,
        step_description: msg.step_description,
      });

      const item: StreamLogItem = {
        id: `train-${Date.now()}`,
        type: "training",
        title: `Retraining Step: Epoch ${msg.epoch}/${msg.total_epochs}`,
        content: `Loss: ${msg.loss} · Val Accuracy: ${msg.val_accuracy ? (msg.val_accuracy * 100).toFixed(1) + "%" : "N/A"} · ${msg.step_description || ""}`,
        timestamp: now,
        badge: `${msg.percent_complete}%`,
        level: msg.status === "completed" ? "success" : "info",
      };
      setStreamLogs((prev) => [item, ...prev].slice(0, 100));
    } else if (msg.type === "drift_alert") {
      const item: StreamLogItem = {
        id: `drift-${Date.now()}`,
        type: "drift",
        title: `🚨 Instant Drift Alert: ${msg.feature}`,
        content: `Model: ${msg.model_name} · Drift KS: ${msg.drift_score} · p-value: ${msg.p_value} · Severity: ${msg.severity?.toUpperCase()}`,
        timestamp: now,
        badge: msg.severity,
        level: msg.severity === "high" ? "error" : "warning",
      };
      setStreamLogs((prev) => [item, ...prev].slice(0, 100));
    } else if (msg.type === "system_notification") {
      const item: StreamLogItem = {
        id: `sys-${Date.now()}`,
        type: "system",
        title: msg.title || "System Event",
        content: msg.message || "",
        timestamp: now,
        badge: msg.level,
        level: msg.level === "error" ? "error" : "info",
      };
      setStreamLogs((prev) => [item, ...prev].slice(0, 100));
    }
  }, []);

  const { isConnected, status, subscribe } = useWebSocket({
    path: "/ws/live",
    channel: selectedChannel,
    onMessage: handleIncomingMessage,
  });

  const fetchHubStats = useCallback(async () => {
    try {
      const res = await api.get("/api/v1/realtime/status");
      setHubStats(res.data);
    } catch {
      // silent
    }
  }, []);

  useEffect(() => {
    void fetchHubStats();
    const timer = setInterval(() => void fetchHubStats(), 5000);
    return () => clearInterval(timer);
  }, [fetchHubStats]);

  const handleSubscribeCustom = () => {
    if (!customSessionId.trim()) return;
    const channelName = customSessionId.startsWith("wf-")
      ? `agent:${customSessionId.trim()}`
      : `training:${customSessionId.trim()}`;
    subscribe(channelName);
    setSelectedChannel(channelName);
  };

  const handleSendTestBroadcast = async () => {
    setTriggering(true);
    try {
      await api.post("/api/v1/realtime/broadcast", null, {
        params: {
          title: "Real-Time WebSocket Sync",
          message: `Live broadcast test delivered at ${new Date().toLocaleTimeString()} over WebSocket hub`,
          level: "info",
        },
      });
    } catch (err) {
      console.warn("Failed to trigger broadcast test:", err);
    } finally {
      setTriggering(false);
    }
  };

  const filteredLogs = streamLogs.filter((log) => {
    if (filterType === "all") return true;
    return log.type === filterType;
  });

  return (
    <div className="space-y-6 text-slate-100">
      {/* Header */}
      <div className="flex flex-col gap-4 border-b border-slate-800 pb-5 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="flex items-center gap-2.5">
            <h2 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
              <Radio className="text-cyan-400 animate-pulse" size={22} />
              Real-Time WebSocket Streaming Console
            </h2>
            <span
              className={`rounded-full px-2.5 py-0.5 text-xs font-semibold flex items-center gap-1.5 border ${
                isConnected
                  ? "bg-emerald-500/10 border-emerald-500/30 text-emerald-400"
                  : "bg-red-500/10 border-red-500/30 text-red-400"
              }`}
            >
              <span
                className={`h-2 w-2 rounded-full ${
                  isConnected ? "bg-emerald-400 animate-ping" : "bg-red-400"
                }`}
              />
              {status === "connected" ? "Live Connected" : status.toUpperCase()}
            </span>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Bidirectional streaming of LangGraph agent reasoning, candidate retraining epochs, and instant drift push alerts.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={handleSendTestBroadcast}
            disabled={triggering}
            className="flex items-center gap-1.5 rounded-lg border border-cyan-500/30 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-300 transition hover:bg-cyan-500/20"
          >
            <Zap size={13} className={triggering ? "animate-spin" : ""} />
            <span>Send Test Event</span>
          </button>
        </div>
      </div>

      {/* Top Status & Telemetry Row */}
      <div className="grid grid-cols-2 gap-4 sm:grid-cols-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <span className="text-[11px] font-medium text-slate-400">Hub Connection State</span>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-lg font-bold text-white capitalize">{status}</span>
            <span className="text-[10px] text-emerald-400">ws://:8000</span>
          </div>
          <p className="mt-2 text-[10px] text-slate-500">Auto-reconnect with exponential backoff</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <span className="text-[11px] font-medium text-slate-400">Dispatched Messages</span>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-lg font-bold text-cyan-400">
              {hubStats?.total_messages_dispatched ?? streamLogs.length}
            </span>
            <span className="text-[10px] text-slate-400">events</span>
          </div>
          <p className="mt-2 text-[10px] text-slate-500">Live pub/sub multiplexer</p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <span className="text-[11px] font-medium text-slate-400">Active Topic Channels</span>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-lg font-bold text-indigo-400">
              {hubStats?.active_channels_count ?? 1}
            </span>
            <span className="text-[10px] text-slate-400">channels</span>
          </div>
          <p className="mt-2 text-[10px] text-slate-500">
            Current: <code className="text-slate-300 font-mono text-[10px]">{selectedChannel}</code>
          </p>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/80 p-4">
          <span className="text-[11px] font-medium text-slate-400">Active Sockets</span>
          <div className="mt-1 flex items-baseline gap-2">
            <span className="text-lg font-bold text-emerald-400">
              {hubStats?.active_connections_count ?? 1}
            </span>
            <span className="text-[10px] text-slate-400">clients</span>
          </div>
          <p className="mt-2 text-[10px] text-slate-500">Uptime: {hubStats?.uptime_seconds ?? 0}s</p>
        </div>
      </div>

      {/* Live Training Progress Card (Dynamic when training is active) */}
      {trainingState && (
        <div className="rounded-xl border border-indigo-500/40 bg-indigo-950/20 p-5 space-y-3">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Cpu className="text-indigo-400 animate-spin" size={18} />
              <h3 className="text-sm font-semibold text-white">
                Live Retraining Progress: <span className="font-mono text-cyan-300">{trainingState.run_id}</span>
              </h3>
            </div>
            <span className="rounded-full bg-indigo-500/20 border border-indigo-500/30 px-2.5 py-0.5 text-xs font-semibold text-indigo-300">
              {trainingState.status.toUpperCase()}
            </span>
          </div>

          {/* Progress Bar */}
          <div className="space-y-1">
            <div className="flex justify-between text-xs text-slate-300">
              <span>Epoch {trainingState.epoch} of {trainingState.total_epochs}</span>
              <span className="font-bold">{trainingState.percent}%</span>
            </div>
            <div className="h-2.5 w-full rounded-full bg-slate-800 overflow-hidden">
              <div
                className="h-full rounded-full bg-gradient-to-r from-indigo-500 to-cyan-400 transition-all duration-300"
                style={{ width: `${Math.min(trainingState.percent, 100)}%` }}
              />
            </div>
          </div>

          <div className="grid grid-cols-3 gap-3 border-t border-slate-800/80 pt-3 text-xs">
            <div>
              <span className="text-[10px] text-slate-400">Current Loss</span>
              <p className="font-mono font-bold text-white text-sm">{trainingState.loss}</p>
            </div>
            <div>
              <span className="text-[10px] text-slate-400">Validation Accuracy</span>
              <p className="font-mono font-bold text-emerald-400 text-sm">
                {trainingState.val_accuracy ? (trainingState.val_accuracy * 100).toFixed(1) + "%" : "Evaluating..."}
              </p>
            </div>
            <div>
              <span className="text-[10px] text-slate-400">Pipeline Step</span>
              <p className="font-mono text-slate-300 text-xs truncate">
                {trainingState.step_description || "Optimizing weights"}
              </p>
            </div>
          </div>
        </div>
      )}

      {/* Channel Switcher & Filter Controls */}
      <div className="flex flex-col gap-3 rounded-xl border border-slate-800 bg-slate-900/60 p-4 sm:flex-row sm:items-center sm:justify-between">
        <div className="flex items-center gap-2">
          <span className="text-xs font-medium text-slate-400">Filter Stream:</span>
          <div className="flex rounded-lg border border-slate-800 bg-slate-950 p-0.5 text-xs">
            {["all", "agent", "training", "drift", "system"].map((type) => (
              <button
                key={type}
                type="button"
                onClick={() => setFilterType(type)}
                className={`rounded-md px-2.5 py-1 text-xs capitalize transition ${
                  filterType === type
                    ? "bg-indigo-600 text-white font-medium"
                    : "text-slate-400 hover:text-white"
                }`}
              >
                {type}
              </button>
            ))}
          </div>
        </div>

        <div className="flex items-center gap-2">
          <input
            type="text"
            placeholder="Subscribe session (e.g. wf-abc12345)"
            value={customSessionId}
            onChange={(e) => setCustomSessionId(e.target.value)}
            className="w-56 rounded-lg border border-slate-800 bg-slate-950 px-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-cyan-500 focus:outline-none"
          />
          <button
            type="button"
            onClick={handleSubscribeCustom}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700"
          >
            Subscribe
          </button>
          <button
            type="button"
            onClick={() => setStreamLogs([])}
            className="rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-400 transition hover:text-white"
          >
            Clear
          </button>
        </div>
      </div>

      {/* Live Stream Terminal Feed */}
      <div className="rounded-xl border border-slate-800 bg-[#090d16] p-4 font-mono text-xs overflow-hidden shadow-2xl">
        <div className="flex items-center justify-between border-b border-slate-800/80 pb-3 mb-3">
          <div className="flex items-center gap-2 text-slate-400 text-xs">
            <Terminal size={14} className="text-cyan-400" />
            <span className="font-semibold text-slate-200">WebSocket Ingestion Feed</span>
            <span>·</span>
            <span>{filteredLogs.length} events logged</span>
          </div>
          <div className="flex items-center gap-1.5 text-[11px] text-slate-500">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-400 animate-ping" />
            <span>Listening on channel: {selectedChannel}</span>
          </div>
        </div>

        <div className="space-y-2.5 max-h-[500px] overflow-y-auto pr-2">
          {filteredLogs.length > 0 ? (
            filteredLogs.map((item) => (
              <div
                key={item.id}
                className="group rounded-lg border border-slate-800/80 bg-slate-950/70 p-3 transition hover:border-slate-700"
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <span className="text-[10px] text-slate-500">{item.timestamp}</span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] font-bold uppercase tracking-wider ${
                        item.type === "agent"
                          ? "bg-indigo-500/20 text-indigo-300"
                          : item.type === "training"
                          ? "bg-cyan-500/20 text-cyan-300"
                          : item.type === "drift"
                          ? "bg-red-500/20 text-red-300"
                          : "bg-slate-800 text-slate-300"
                      }`}
                    >
                      {item.type}
                    </span>
                    <span className="font-semibold text-white text-xs">{item.title}</span>
                  </div>

                  {item.badge && (
                    <span className="rounded bg-slate-800 px-2 py-0.5 text-[10px] text-slate-300">
                      {item.badge}
                    </span>
                  )}
                </div>

                <p className="mt-2 text-[11px] leading-relaxed text-slate-300 whitespace-pre-wrap">
                  {item.content}
                </p>
              </div>
            ))
          ) : (
            <div className="flex flex-col items-center justify-center py-12 text-slate-500 space-y-2">
              <Radio size={24} className="text-slate-600 animate-pulse" />
              <p>Waiting for real-time events on WebSocket stream...</p>
              <p className="text-[11px] text-slate-600">
                Trigger an agent workflow, candidate retraining, or click "Send Test Event" above.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
