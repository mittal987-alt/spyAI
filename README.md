# ModelAutopsy AI (spyAI) 🔬🤖

> **Enterprise Machine Learning & LLMOps Observability, Root Cause Analysis, Multi-Agent Reliability, and Autonomous Model Recovery Platform.**

ModelAutopsy AI is an end-to-end platform engineered for diagnosing model degradation, evaluating retrieval-augmented generation (RAG) pipelines, simulating adversarial red-teaming attacks, and orchestrating autonomous recovery workflows with strict human-in-the-loop safety gates.

---

## 🌟 Core Platform Pillars

```
                     ┌─────────────────────────────────────────────────────────┐
                     │                 ModelAutopsy AI Platform                │
                     └────────────────────────────┬────────────────────────────┘
                                                  │
         ┌───────────────────┬────────────────────┼───────────────────┬───────────────────┐
         │                   │                    │                   │                   │
         ▼                   ▼                    ▼                   ▼                   ▼
┌─────────────────┐ ┌─────────────────┐ ┌───────────────────┐ ┌─────────────────┐ ┌─────────────────┐
│ Statistical &   │ │ AI Root Cause   │ │ LangGraph Multi-  │ │ Autonomous      │ │ Advanced        │
│ Semantic Drift  │ │ Analysis (RCA)  │ │ Agent System      │ │ Model Recovery  │ │ LLMOps & RAG    │
│ KS, PSI, Outlier│ │ Feature Drift,  │ │ Supervisor, Diag, │ │ Champion vs     │ │ Traces, Prompts,│
│ Remediation     │ │ Hypotheses & LLM│ │ Sec, HITL Gating  │ │ Challenger, Roll│ │ Citations, RedTm│
└─────────────────┘ └─────────────────┘ └───────────────────┘ └─────────────────┘ └─────────────────┘
```

### 1. Statistical Drift & Data Remediation
- **Distribution Shift Detection**: Two-sample Kolmogorov-Smirnov (KS) tests, Population Stability Index (PSI), and Wasserstein distance.
- **Data Quality Profiling**: Outlier identification (IQR / Z-score), missing value tracking, and schema validation.
- **Automated Remediation**: Imputation strategies, outlier clipping, and downloadable remediation datasets.

### 2. AI-Powered Root Cause Analysis (RCA)
- **Incident Lifecycle**: Automated incident generation upon metric degradation or drift alerts with severity levels (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- **Feature Attribution & Importance**: SHAP-aligned feature drift ranking, correlation shifts, and prediction distribution divergence.
- **Hypothesis Engine**: Generates evidence-backed hypotheses distinguishing statistical correlation from direct causation.
- **AI-Assisted Summaries**: Evidence-grounded incident summaries without hallucinated metrics.

### 3. Stateful Multi-Agent System (LangGraph)
- **Specialized Cooperative Agents**:
  - **Supervisor Agent**: Decomposes user queries and incidents into stateful execution plans.
  - **Monitoring Agent**: Polls health signals and detects anomalies.
  - **Diagnostic Agent**: Investigates drift anomalies and constructs root cause hypotheses.
  - **RAG Evaluation Agent**: Audits retrieval context and generation faithfulness.
  - **Security Agent**: Scans for prompt injections, jailbreaks, and PII leaks.
  - **Experiment Agent**: Configures candidate training workflows.
  - **Reporting Agent**: Compiles technical incident and postmortem reports.
- **Human-in-the-Loop (HITL)**: Interrupts workflow execution before critical actions (e.g. model retraining, deployment), awaiting operator approval or rejection.

### 4. Autonomous Model Recovery & Experimentation
- **Modular Training Pipeline**: Supports Tabular Classification (Logistic Regression, Random Forest, Gradient Boosting), Tabular Regression (Linear, Ridge, Random Forest), and PyTorch Neural Networks (`PyTorchMLPClassifier`).
- **Deterministic Reproducibility**: Strict global random seed enforcement across Python, NumPy, and PyTorch.
- **Champion vs. Challenger Comparator**: Computes metric deltas across Accuracy, F1 Score, Precision, Recall, Latency ($p95$), Model Size (KB), and Disparate Impact (Fairness).
- **Gated Deployment Workflow**: `Development` $\to$ `Staging` (automated deserialization and latency smoke tests) $\to$ `Production` (requires mandatory human authorization).
- **Emergency Rollback**: One-click rollback restoring the previous verified production champion.

### 5. Advanced LLMOps & RAG Reliability
- **Telemetry & Traces**: Live tracking of model, provider, prompt version, input/output tokens, latency, cost, and errors across multiple adapters (**Mock**, **OpenAI**, **Anthropic**, **Gemini**, **Ollama**).
- **Advanced RAG Metrics**:
  - *Retrieval*: Recall@K, Precision@K, Hit Rate@K, Mean Reciprocal Rank (MRR), NDCG@K, Context Relevance, Latency.
  - *Generation*: Answer Relevance, Faithfulness, Groundedness, Context Utilization, Hallucination Rate, Citation Correctness.
- **Prompt Studio**: Schema validation for `{var}` and `{{var}}`, commit versioning, unified diffs, instant rollback, and secret sanitization (`sk-`, `ghp_`, `AIza` tokens are redacted).
- **Golden Datasets & Regression Testing**: Batch evaluation over ground-truth QA datasets with automatic regression detection.
- **Hallucination & Citation Inspector**: Sentence-level claim segmentation, context support verification, citation grounding checks, and LLM-as-a-judge scoring with uncertainty intervals.
- **Red Teaming & Security**: Automated adversarial vulnerability scans for prompt injection, DAN jailbreaks, system prompt disclosure, PII harvesting, insecure XSS/shell outputs, and tool misuse.
- **Cost Intelligence**: Configurable model pricing, project and user spend tracking, and budget limit threshold alerts (`OK`, `WARNING`, `CRITICAL`, `EXCEEDED`).

---

## 🏗️ Technical Architecture

### Backend Stack
- **Framework**: FastAPI (Asynchronous Python 3.10+)
- **Database & ORM**: PostgreSQL / SQLite (zero-config local default), SQLAlchemy 2.x, Alembic migrations
- **Orchestration**: LangGraph, AnyIO
- **ML / Diagnostics**: Scikit-Learn, PyTorch, NumPy, Pandas, SciPy, Joblib
- **Testing**: Pytest, AsyncIO, TestClient (400+ automated tests)

### Frontend Stack
- **Framework**: React 19 + TypeScript
- **Tooling**: Vite, PostCSS, Tailwind CSS
- **Visualization**: Recharts, Lucide React icons
- **Build Quality**: Strict TypeScript type-checking with zero build errors

---

## 🚀 Quickstart Guide

### Prerequisites
- Python 3.10 or higher
- Node.js 18 or higher (with `npm`)

### 1. Repository Setup
```bash
git clone https://github.com/mittal987-alt/spyAI.git
cd spyAI
```

### 2. Backend Installation & Startup
```bash
# Create and activate virtual environment
python -m venv .venv

# On Linux/macOS:
source .venv/bin/activate
# On Windows (PowerShell):
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt

# Run database migrations (optional for Postgres, SQLite auto-initializes)
alembic upgrade head

# Start FastAPI backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
Backend API interactive docs will be available at:
- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

### 3. Frontend Installation & Startup
```bash
cd frontend
npm install
npm run dev
```
The React dashboard will be running at [http://localhost:5173](http://localhost:5173).

---

## 🧪 Running Automated Tests

ModelAutopsy AI includes a test suite with **over 400 tests** covering all six architectural phases:

```bash
# Run all tests
python -m pytest tests/ -q --tb=no

# Run specific subsystem suites
python -m pytest tests/test_rca_engine.py -v         # Root Cause Analysis
python -m pytest tests/test_multi_agent.py -v        # LangGraph Multi-Agent
python -m pytest tests/test_recovery_engine.py -v    # Model Recovery & Experiments
python -m pytest tests/test_llmops_platform.py -v    # LLMOps & RAG Reliability

# Verify frontend build
cd frontend
npm run build
```

---

## 📡 Key REST API Routes

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/rca/incidents` | `GET`, `POST` | Create or list root cause analysis incidents |
| `/api/v1/rca/incidents/{id}/investigate` | `POST` | Trigger automated feature-level RCA diagnosis |
| `/api/v1/multi-agent/workflow/run` | `POST` | Execute LangGraph multi-agent diagnostic graph |
| `/api/v1/multi-agent/workflow/resume` | `POST` | Resume execution after human approval/rejection |
| `/api/v1/recovery/experiments/train` | `POST` | Launch reproducible candidate training run |
| `/api/v1/recovery/compare` | `POST` | Head-to-head Champion vs. Challenger evaluation |
| `/api/v1/recovery/lifecycle/promote` | `POST` | Promote candidate (requires `approved_by` for production) |
| `/api/v1/recovery/lifecycle/rollback` | `POST` | Emergency rollback to previous champion |
| `/api/v1/llmops/traces` | `GET`, `POST` | Ingest and query LLM execution traces |
| `/api/v1/llmops/prompts` | `GET`, `POST` | Manage prompt templates, versions, and rollback |
| `/api/v1/llmops/rag/evaluate` | `POST` | Evaluate RAG retrieval & generation quality |
| `/api/v1/llmops/hallucination/analyze` | `POST` | Sentence claim verification and citation checks |
| `/api/v1/llmops/security/scan` | `POST` | Run automated adversarial red-team penetration test |
| `/api/v1/llmops/cost/summary` | `GET` | Spend analytics by model, project, and budget alerts |
| `/api/v1/auth/login` | `POST` | Authenticate with username & password, returns JWT token pair |
| `/api/v1/auth/me` | `GET` | Get authenticated user profile and active RBAC role |
| `/api/v1/auth/audit` | `GET` | Query tamper-evident cryptographic audit ledger |
| `/api/v1/auth/audit/verify` | `POST` | Cryptographically verify SHA-256 audit ledger hash chain |
| `/api/v1/realtime/status` | `GET` | Active WebSocket connections, topic channels, and metrics |
| `/ws/live` | `WebSocket` | Real-time platform stream: drift alerts, telemetry, system events |
| `/ws/agent/{session_id}` | `WebSocket` | Dedicated LangGraph agent thought stream & approval notifications |
| `/ws/training/{run_id}` | `WebSocket` | Real-time candidate retraining progress & validation metrics |
| `/metrics` | `GET` | Prometheus/OpenMetrics telemetry exposition format |
| `/health` | `GET` | System health check endpoint |

---

## ⚡ Real-Time WebSocket Streaming Engine (Phase 10)

ModelAutopsy AI provides high-throughput, bidirectional WebSocket channels for mission-critical monitoring:
- **Live Platform Stream (`/ws/live`)**: Subscribable broadcast channel pushing statistical drift alerts, system toasts, and live telemetry without polling.
- **LangGraph Agent Thought Stream (`/ws/agent/{session_id}`)**: Streams multi-agent reasoning steps, active node transitions, tool calls, and human-in-the-loop interruption gates in real time.
- **Retraining Progress Stream (`/ws/training/{run_id}`)**: Real-time progress bars reporting epoch-by-epoch training loss, validation accuracy, and canary smoke test milestones.

---

## 🔐 Enterprise Authentication & RBAC (Phase 9)

- **Pure-Python JWT & PBKDF2**: Zero external cryptographic dependencies. HMAC-SHA256 JWT tokens with 100k iteration PBKDF2 password hashing.
- **Role-Based Access Control**:
  - `Admin`: Full cluster governance, user management, audit verification.
  - `MLOps Engineer`: Model registry deployment, candidate retraining, automated recovery.
  - `LLM Evaluator`: Prompt engineering, RAG benchmark suites, red-team penetration testing.
  - `Viewer`: Read-only access across diagnostics, dashboards, and metrics.
- **Cryptographic Chained Audit Ledger**: Every consequential action (deployment, rollback, approval) is hashed in an immutable SHA-256 chain linked to the Genesis block. Tamper detection verified at `/api/v1/auth/audit/verify`.

---

## 🐳 Containerization & DevOps (Phase 7)

### Multi-Service Docker Compose Topology
ModelAutopsy AI includes a complete containerized architecture with zero external runtime dependencies:
- **FastAPI API**: Multi-stage minimal container (`Dockerfile`) running under non-root user `appuser` (UID 10001).
- **React SPA Frontend**: Multi-stage Vite / TypeScript build served via hardened NGINX Alpine (`frontend/Dockerfile`, `frontend/nginx.conf`).
- **PostgreSQL 16**: Persistent transactional database for registry, traces, and incident storage.
- **Redis 7**: Distributed caching, message broker, and rate-limiting queue.
- **Prometheus**: Automated telemetry scraper monitoring `/metrics` with production alerting rules (`prometheus/alert_rules.yml`).

```bash
# Start complete local development stack
docker compose up -d

# Deploy with production resource constraints and logging policies
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d
```

### Telemetry & Monitoring
The `/metrics` endpoint exports standard Prometheus text format with zero external library overhead:
- `modelautopsy_http_requests_total`: Request counts partitioned by method, endpoint group, and status code.
- `modelautopsy_http_request_latency_seconds`: Endpoint latency tracking.
- `modelautopsy_drift_detections_total`: Cumulative statistical drift anomalies.
- `modelautopsy_rca_incidents_total`: Incident creation counters.
- `modelautopsy_llm_tokens_total` & `modelautopsy_llm_cost_usd_total`: Token and cost spend telemetry.

---

## 🛡️ Security & Privacy
- **Zero Credential Exposure**: Automatic regex redaction of API keys and bearer tokens in prompts and traces.
- **Safe Sandboxing**: Offline-first architecture with mock provider fallback ensures testability without leaking data to external services.
- **Input Sanitization**: Guardrails against prompt injections, system prompt disclosures, and unauthorized tool calls.

---

## 📄 License
This project is licensed under the Apache License 2.0. See the [LICENSE](LICENSE) file for details.
