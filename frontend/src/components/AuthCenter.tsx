/**
 * frontend/src/components/AuthCenter.tsx
 * Phase 9 — Enterprise Authentication, RBAC & Cryptographic Audit Log UI
 *
 * Capabilities:
 * - Login form with JWT Bearer token management
 * - Role dashboard: permission matrix for all 4 RBAC roles
 * - Paginated, filterable audit log explorer with chain integrity indicator
 * - API key issuance console with copy-once key display
 * - User roster (Admin-visible) with role badges
 * - Audit chain cryptographic verification trigger
 */

import { useCallback, useEffect, useState } from "react";
import {
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Eye,
  EyeOff,
  FileText,
  Key,
  Layers,
  Lock,
  LogIn,
  RefreshCw,
  Search,
  Shield,
  ShieldCheck,
  Users,
  Zap,
} from "lucide-react";
import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
  timeout: 20000,
});

// ── Types ─────────────────────────────────────────────────────────────────────

interface TokenPair {
  access_token: string;
  refresh_token: string;
  token_type: string;
  expires_in: number;
  role: string;
  username: string;
}

interface UserProfile {
  user_id: string;
  username: string;
  email: string;
  role: string;
  full_name: string;
  is_active: boolean;
  created_at: string;
}

interface AuditRecord {
  log_id: string;
  timestamp: string;
  actor: string;
  role: string;
  action: string;
  target_type: string;
  target_id: string;
  details: Record<string, unknown>;
  client_ip: string;
  current_hash: string;
}

interface ChainVerification {
  is_valid: boolean;
  total_records: number;
  verified_at: string;
  genesis_hash: string;
  latest_hash: string;
  tampered_indices: number[];
  message: string;
}

interface ApiKeyResult {
  key_id: string;
  name: string;
  api_key: string;
  prefix: string;
  role: string;
  created_at: string;
  expires_at: string;
}

const ROLE_COLORS: Record<string, string> = {
  admin: "bg-red-500/20 text-red-400 border-red-500/30",
  mlops_engineer: "bg-indigo-500/20 text-indigo-400 border-indigo-500/30",
  llm_evaluator: "bg-cyan-500/20 text-cyan-400 border-cyan-500/30",
  viewer: "bg-slate-600/40 text-slate-300 border-slate-500/30",
};

const ROLE_PERMISSIONS: Record<string, string[]> = {
  admin: ["admin:all", "models:read/write/deploy/rollback", "rca:read/write", "experiments:read/write", "recovery:execute", "rag:read/write", "prompts:read/write/rollback", "security:read/write", "audit:read/verify", "users:manage", "apikeys:manage"],
  mlops_engineer: ["models:read/write/deploy/rollback", "rca:read/write", "experiments:read/write", "recovery:execute", "rag:read", "prompts:read", "security:read", "audit:read", "apikeys:manage"],
  llm_evaluator: ["rag:read/write", "prompts:read/write/rollback", "security:read/write", "models:read", "rca:read", "experiments:read", "audit:read"],
  viewer: ["models:read", "rca:read", "experiments:read", "rag:read", "prompts:read", "security:read", "audit:read"],
};

// ── Component ─────────────────────────────────────────────────────────────────

export default function AuthCenter() {
  const [token, setToken] = useState<string | null>(localStorage.getItem("ma_access_token"));
  const [profile, setProfile] = useState<UserProfile | null>(null);
  const [subTab, setSubTab] = useState<"login" | "rbac" | "audit" | "apikeys" | "users">("login");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  // Login form
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);

  // Audit
  const [auditRecords, setAuditRecords] = useState<AuditRecord[]>([]);
  const [auditTotal, setAuditTotal] = useState(0);
  const [auditFilter, setAuditFilter] = useState("");
  const [chainVerification, setChainVerification] = useState<ChainVerification | null>(null);
  const [verifying, setVerifying] = useState(false);

  // API Keys
  const [keyName, setKeyName] = useState("");
  const [keyRole, setKeyRole] = useState("mlops_engineer");
  const [keyDays, setKeyDays] = useState(90);
  const [issuedKey, setIssuedKey] = useState<ApiKeyResult | null>(null);
  const [keyCopied, setKeyCopied] = useState(false);

  // Users
  const [users, setUsers] = useState<UserProfile[]>([]);

  const authHeaders = { Authorization: `Bearer ${token}` };

  const fetchProfile = useCallback(async (tok: string) => {
    try {
      const res = await api.get<UserProfile>("/api/v1/auth/me", {
        headers: { Authorization: `Bearer ${tok}` },
      });
      setProfile(res.data);
      setSubTab("rbac");
    } catch {
      // token may be expired - clear it
      localStorage.removeItem("ma_access_token");
      setToken(null);
    }
  }, []);

  useEffect(() => {
    if (token) {
      void fetchProfile(token);
    }
  }, [token, fetchProfile]);

  const handleLogin = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await api.post<TokenPair>("/api/v1/auth/login", { username, password });
      const { access_token } = res.data;
      localStorage.setItem("ma_access_token", access_token);
      setToken(access_token);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : "Login failed";
      const axiosErr = err as { response?: { data?: { detail?: string } } };
      setError(axiosErr.response?.data?.detail ?? msg);
    } finally {
      setLoading(false);
    }
  };

  const handleLogout = () => {
    localStorage.removeItem("ma_access_token");
    setToken(null);
    setProfile(null);
    setSubTab("login");
  };

  const fetchAuditLogs = useCallback(async () => {
    if (!token) return;
    try {
      const filter = auditFilter.trim();
      const params: Record<string, string> = { limit: "50" };
      if (filter) params.action = filter;
      const res = await api.get<{ records: AuditRecord[]; total: number }>("/api/v1/auth/audit", {
        headers: authHeaders,
        params,
      });
      setAuditRecords(res.data.records);
      setAuditTotal(res.data.total);
    } catch {/* silent */}
  }, [token, auditFilter]);

  const verifyChain = async () => {
    if (!token) return;
    setVerifying(true);
    try {
      const res = await api.post<ChainVerification>("/api/v1/auth/audit/verify", {}, { headers: authHeaders });
      setChainVerification(res.data);
    } catch {/* silent */}
    finally { setVerifying(false); }
  };

  useEffect(() => {
    if (subTab === "audit") void fetchAuditLogs();
  }, [subTab, fetchAuditLogs]);

  const fetchUsers = useCallback(async () => {
    if (!token) return;
    try {
      const res = await api.get<UserProfile[]>("/api/v1/auth/users", { headers: authHeaders });
      setUsers(res.data);
    } catch {/* silent - 403 for non-admins */}
  }, [token]);

  useEffect(() => {
    if (subTab === "users") void fetchUsers();
  }, [subTab, fetchUsers]);

  const issueApiKey = async () => {
    if (!token || !keyName.trim()) return;
    setLoading(true);
    try {
      const res = await api.post<ApiKeyResult>(
        "/api/v1/auth/apikeys",
        { name: keyName.trim(), role: keyRole, expires_in_days: keyDays },
        { headers: authHeaders },
      );
      setIssuedKey(res.data);
    } catch {/* silent */}
    finally { setLoading(false); }
  };

  const copyKey = (val: string) => {
    navigator.clipboard.writeText(val);
    setKeyCopied(true);
    setTimeout(() => setKeyCopied(false), 2000);
  };

  // ── Login form ───────────────────────────────────────────────────────────

  if (!token || !profile) {
    return (
      <div className="flex flex-col items-center justify-center min-h-[500px]">
        <div className="w-full max-w-sm space-y-5 rounded-2xl border border-slate-800 bg-slate-900/80 p-8 shadow-xl">
          <div className="text-center">
            <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-xl bg-indigo-600/20 border border-indigo-600/30">
              <Lock className="text-indigo-400" size={22} />
            </div>
            <h2 className="mt-3 text-lg font-bold text-white">Platform Sign-In</h2>
            <p className="text-xs text-slate-400 mt-1">ModelAutopsy AI — Enterprise RBAC Authentication</p>
          </div>

          {error && (
            <div className="flex items-center gap-2 rounded-lg border border-red-500/30 bg-red-500/10 p-3 text-xs text-red-400">
              <AlertTriangle size={14} />
              <span>{error}</span>
            </div>
          )}

          <div className="space-y-3">
            <div>
              <label className="text-xs font-medium text-slate-400">Username</label>
              <input
                type="text"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="admin"
                className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div>
              <label className="text-xs font-medium text-slate-400">Password</label>
              <div className="relative mt-1">
                <input
                  type={showPassword ? "text" : "password"}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && void handleLogin()}
                  placeholder="••••••••"
                  className="w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 pr-10 text-sm text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-500 hover:text-white"
                >
                  {showPassword ? <EyeOff size={15} /> : <Eye size={15} />}
                </button>
              </div>
            </div>
          </div>

          <button
            type="button"
            onClick={() => void handleLogin()}
            disabled={loading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
          >
            <LogIn size={16} />
            {loading ? "Signing In…" : "Sign In"}
          </button>

          <div className="mt-3 rounded-lg border border-slate-800 bg-slate-950 p-3 text-[11px] text-slate-400 space-y-1">
            <p className="font-semibold text-slate-300">Demo Credentials:</p>
            <p><span className="text-indigo-400">admin</span> / AdminPassword123!</p>
            <p><span className="text-indigo-400">mlops_engineer</span> / MLOpsPassword123!</p>
            <p><span className="text-indigo-400">llm_evaluator</span> / EvaluatorPassword123!</p>
            <p><span className="text-indigo-400">viewer</span> / ViewerPassword123!</p>
          </div>
        </div>
      </div>
    );
  }

  // ── Authenticated dashboard ──────────────────────────────────────────────

  return (
    <div className="space-y-6 text-slate-100">
      {/* Header */}
      <div className="flex items-center justify-between border-b border-slate-800 pb-4">
        <div>
          <h2 className="text-xl font-bold tracking-tight text-white flex items-center gap-2">
            <ShieldCheck className="text-indigo-400" size={22} />
            Enterprise Authentication & RBAC
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            Role-Based Access Control, JWT tokens, cryptographic audit ledger, and API key management.
          </p>
        </div>
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs">
            <div className="h-2 w-2 rounded-full bg-emerald-400" />
            <span className="text-slate-300 font-medium">{profile.username}</span>
            <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${ROLE_COLORS[profile.role] ?? "bg-slate-700 text-slate-300 border-slate-600"}`}>
              {profile.role}
            </span>
          </div>
          <button
            type="button"
            onClick={handleLogout}
            className="rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700 hover:text-white transition"
          >
            Sign Out
          </button>
        </div>
      </div>

      {/* Sub-tabs */}
      <div className="flex gap-1 border-b border-slate-800 text-xs">
        {[
          { id: "rbac" as const, label: "Role & Permissions", icon: Shield },
          { id: "audit" as const, label: "Audit Ledger", icon: FileText },
          { id: "apikeys" as const, label: "API Keys", icon: Key },
          { id: "users" as const, label: "User Roster", icon: Users },
        ].map(({ id, label, icon: Icon }) => (
          <button
            key={id}
            type="button"
            onClick={() => setSubTab(id)}
            className={`flex items-center gap-2 border-b-2 px-4 py-2.5 font-medium transition ${
              subTab === id
                ? "border-indigo-500 text-indigo-400 bg-indigo-500/5"
                : "border-transparent text-slate-400 hover:text-slate-200"
            }`}
          >
            <Icon size={14} />
            {label}
          </button>
        ))}
      </div>

      {/* ── RBAC Permission Matrix ─────────────────────────────────────────── */}
      {subTab === "rbac" && (
        <div className="space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-4">
            {Object.entries(ROLE_PERMISSIONS).map(([role, perms]) => (
              <div
                key={role}
                className={`rounded-xl border p-4 ${
                  profile.role === role
                    ? "border-indigo-500/60 bg-indigo-500/10 shadow-lg shadow-indigo-500/5"
                    : "border-slate-800 bg-slate-900/60"
                }`}
              >
                <div className="flex items-center gap-2 mb-3">
                  <span className={`rounded border px-2 py-0.5 text-[11px] font-bold uppercase ${ROLE_COLORS[role] ?? "bg-slate-700 text-slate-300 border-slate-600"}`}>
                    {role.replace("_", " ")}
                  </span>
                  {profile.role === role && (
                    <span className="text-[10px] text-indigo-400 font-semibold">← Your Role</span>
                  )}
                </div>
                <ul className="space-y-1">
                  {perms.map((p) => (
                    <li key={p} className="flex items-start gap-1.5 text-[11px] text-slate-300">
                      <Check size={11} className="mt-0.5 text-emerald-400 shrink-0" />
                      <span className="font-mono">{p}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* ── Audit Ledger ───────────────────────────────────────────────────── */}
      {subTab === "audit" && (
        <div className="space-y-4">
          <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
            <div className="relative flex-1 max-w-xs">
              <Search size={13} className="absolute left-3 top-1/2 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                placeholder="Filter by action (e.g. auth.login)"
                value={auditFilter}
                onChange={(e) => setAuditFilter(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && void fetchAuditLogs()}
                className="w-full rounded-lg border border-slate-700 bg-slate-900 pl-8 pr-3 py-1.5 text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
              />
            </div>
            <div className="flex gap-2">
              <button
                type="button"
                onClick={() => void fetchAuditLogs()}
                className="flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition"
              >
                <RefreshCw size={13} />
                Refresh
              </button>
              <button
                type="button"
                onClick={() => void verifyChain()}
                disabled={verifying}
                className="flex items-center gap-1.5 rounded-lg border border-indigo-600/50 bg-indigo-600/20 px-3 py-1.5 text-xs font-medium text-indigo-300 hover:bg-indigo-600/30 transition"
              >
                <Zap size={13} className={verifying ? "animate-pulse" : ""} />
                {verifying ? "Verifying…" : "Verify Chain Integrity"}
              </button>
            </div>
          </div>

          {chainVerification && (
            <div className={`flex items-start gap-3 rounded-xl border p-4 ${
              chainVerification.is_valid
                ? "border-emerald-500/40 bg-emerald-500/10"
                : "border-red-500/40 bg-red-500/10"
            }`}>
              {chainVerification.is_valid
                ? <CheckCircle2 size={18} className="text-emerald-400 mt-0.5 shrink-0" />
                : <AlertTriangle size={18} className="text-red-400 mt-0.5 shrink-0" />}
              <div>
                <p className={`text-sm font-semibold ${chainVerification.is_valid ? "text-emerald-300" : "text-red-300"}`}>
                  {chainVerification.is_valid ? "Cryptographic Audit Chain: INTACT" : "TAMPER DETECTED in Audit Chain!"}
                </p>
                <p className="text-xs text-slate-400 mt-1">{chainVerification.message}</p>
                <div className="mt-2 flex gap-4 text-[11px] text-slate-400 font-mono">
                  <span>Records verified: {chainVerification.total_records}</span>
                  <span>Latest hash: {chainVerification.latest_hash.slice(0, 16)}…</span>
                </div>
              </div>
            </div>
          )}

          <div className="rounded-xl border border-slate-800 bg-slate-900/40 overflow-hidden">
            <div className="border-b border-slate-800 px-4 py-2.5 flex justify-between items-center">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
                Tamper-Evident Audit Records
              </span>
              <span className="text-xs text-slate-500">{auditTotal} total entries</span>
            </div>
            <div className="overflow-x-auto max-h-[420px] overflow-y-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-slate-950 text-slate-400 border-b border-slate-800 sticky top-0">
                  <tr>
                    <th className="px-4 py-2.5">Timestamp</th>
                    <th className="px-4 py-2.5">Actor</th>
                    <th className="px-4 py-2.5">Role</th>
                    <th className="px-4 py-2.5">Action</th>
                    <th className="px-4 py-2.5">Target</th>
                    <th className="px-4 py-2.5">Hash (prefix)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/60">
                  {auditRecords.length > 0 ? auditRecords.map((rec) => (
                    <tr key={rec.log_id} className="hover:bg-slate-800/30 transition">
                      <td className="px-4 py-2.5 font-mono text-slate-400 whitespace-nowrap">
                        {new Date(rec.timestamp).toLocaleTimeString()}
                      </td>
                      <td className="px-4 py-2.5 font-semibold text-slate-200">{rec.actor}</td>
                      <td className="px-4 py-2.5">
                        <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${ROLE_COLORS[rec.role] ?? "bg-slate-700 text-slate-300 border-slate-600"}`}>
                          {rec.role}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 font-mono text-cyan-400">{rec.action}</td>
                      <td className="px-4 py-2.5 text-slate-400">
                        {rec.target_type}:{rec.target_id.slice(0, 12)}
                      </td>
                      <td className="px-4 py-2.5 font-mono text-[10px] text-slate-500">
                        {rec.current_hash.slice(0, 16)}…
                      </td>
                    </tr>
                  )) : (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center text-slate-500">
                        No audit records found.
                      </td>
                    </tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}

      {/* ── API Keys ───────────────────────────────────────────────────────── */}
      {subTab === "apikeys" && (
        <div className="space-y-4">
          <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-5">
            <h3 className="text-sm font-semibold text-white flex items-center gap-2 mb-4">
              <Key className="text-amber-400" size={16} />
              Issue New Scoped API Key
            </h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div>
                <label className="text-xs font-medium text-slate-400">Key Name / Purpose</label>
                <input
                  type="text"
                  value={keyName}
                  onChange={(e) => setKeyName(e.target.value)}
                  placeholder="ci-pipeline-key"
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-white placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
                />
              </div>
              <div>
                <label className="text-xs font-medium text-slate-400">Role Scope</label>
                <select
                  value={keyRole}
                  onChange={(e) => setKeyRole(e.target.value)}
                  aria-label="Key Role"
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none cursor-pointer"
                >
                  <option value="admin" className="bg-slate-900">Admin</option>
                  <option value="mlops_engineer" className="bg-slate-900">MLOps Engineer</option>
                  <option value="llm_evaluator" className="bg-slate-900">LLM Evaluator</option>
                  <option value="viewer" className="bg-slate-900">Viewer</option>
                </select>
              </div>
              <div>
                <label className="text-xs font-medium text-slate-400">Expiry (Days)</label>
                <input
                  type="number"
                  value={keyDays}
                  min={1}
                  max={365}
                  onChange={(e) => setKeyDays(Number(e.target.value))}
                  className="mt-1 w-full rounded-lg border border-slate-700 bg-slate-800 px-3 py-2 text-xs text-white focus:border-indigo-500 focus:outline-none"
                />
              </div>
            </div>
            <button
              type="button"
              onClick={() => void issueApiKey()}
              disabled={loading || !keyName.trim()}
              className="mt-4 flex items-center gap-2 rounded-xl bg-indigo-600 px-4 py-2 text-xs font-semibold text-white transition hover:bg-indigo-500 disabled:opacity-50"
            >
              <Layers size={14} />
              {loading ? "Issuing…" : "Issue API Key"}
            </button>
          </div>

          {issuedKey && (
            <div className="rounded-xl border border-amber-500/40 bg-amber-500/10 p-5 space-y-3">
              <div className="flex items-center gap-2">
                <AlertTriangle size={16} className="text-amber-400 shrink-0" />
                <p className="text-sm font-semibold text-amber-300">
                  Copy this key now — it will NOT be shown again!
                </p>
              </div>
              <div className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-950 p-3">
                <code className="flex-1 font-mono text-xs text-emerald-300 break-all">{issuedKey.api_key}</code>
                <button
                  type="button"
                  onClick={() => copyKey(issuedKey.api_key)}
                  className="shrink-0 rounded border border-slate-700 bg-slate-800 p-1.5 text-slate-300 hover:text-white transition"
                >
                  {keyCopied ? <Check size={14} className="text-emerald-400" /> : <Copy size={14} />}
                </button>
              </div>
              <div className="grid grid-cols-3 gap-2 text-[11px]">
                <div>
                  <span className="text-slate-500">Role</span>
                  <p className="font-semibold text-slate-200">{issuedKey.role}</p>
                </div>
                <div>
                  <span className="text-slate-500">Prefix</span>
                  <p className="font-mono text-slate-200">{issuedKey.prefix}</p>
                </div>
                <div>
                  <span className="text-slate-500">Expires</span>
                  <p className="text-slate-200">{new Date(issuedKey.expires_at).toLocaleDateString()}</p>
                </div>
              </div>
            </div>
          )}
        </div>
      )}

      {/* ── User Roster ────────────────────────────────────────────────────── */}
      {subTab === "users" && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/40 overflow-hidden">
          <div className="border-b border-slate-800 px-4 py-3 flex items-center justify-between">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Registered Platform Users
            </h3>
            <span className="text-xs text-slate-500">{users.length} accounts</span>
          </div>
          {users.length === 0 ? (
            <div className="px-4 py-8 text-center text-xs text-slate-500">
              {profile.role === "admin"
                ? "No users found."
                : "User roster is restricted to Admin role."}
            </div>
          ) : (
            <div className="divide-y divide-slate-800/60">
              {users.map((u) => (
                <div key={u.user_id} className="flex items-center gap-4 px-5 py-3.5 hover:bg-slate-800/30 transition">
                  <div className="flex h-9 w-9 items-center justify-center rounded-full bg-slate-800 font-bold text-slate-300 text-sm border border-slate-700">
                    {u.username[0].toUpperCase()}
                  </div>
                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-2">
                      <span className="font-semibold text-sm text-white">{u.username}</span>
                      <span className={`rounded border px-1.5 py-0.5 text-[10px] font-bold ${ROLE_COLORS[u.role] ?? "bg-slate-700 text-slate-300 border-slate-600"}`}>
                        {u.role}
                      </span>
                      {!u.is_active && (
                        <span className="text-[10px] text-red-400 font-medium">Deactivated</span>
                      )}
                    </div>
                    <p className="text-xs text-slate-400 truncate">{u.email}</p>
                  </div>
                  <div className="text-right hidden sm:block">
                    <p className="text-[11px] text-slate-500">
                      {u.full_name || "—"}
                    </p>
                    <p className="text-[10px] text-slate-600 font-mono">
                      {new Date(u.created_at).toLocaleDateString()}
                    </p>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
