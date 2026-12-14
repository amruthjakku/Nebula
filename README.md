# Project Nebula 🚀

> Automate ML model deployment with Docker, Kubernetes, CI/CD, and monitoring — a self-scaling MLOps platform.

> **Status: implemented end-to-end** — FastAPI serving, versioned sklearn models with lineage and rollback, Redis cache, PostgreSQL logging + ground-truth feedback, live accuracy/drift monitoring with webhook alerts, API keys with quotas, canary releases with automatic rollback, gated retraining from labelled feedback, durable model artifacts in PostgreSQL, Prometheus/Grafana, an admin dashboard at `/admin`, a key-scoped developer dashboard at `/dev`, Docker Compose stack, Helm chart, and GitHub Actions CI/CD.
>
> The served model forecasts next-interval CPU load (`low`/`medium`/`high`) from recent CPU and memory utilization, trained on a real production data-center trace (CC-BY 4.0, see [`data/README.md`](data/README.md)). Run `python model/train.py --dataset data/datacenter_workload_300s.csv && pytest -q` to verify locally; `docker compose up` for the full stack.

---

## Architecture Overview

```mermaid
graph TB
    subgraph "GitHub"
        GH[GitHub Repository]
        GA[GitHub Actions CI/CD]
    end

    subgraph "Docker Registry"
        DR[(ghcr.io / Docker Hub)]
    end

    subgraph "Kubernetes Cluster"
        ING[NGINX Ingress]
        SVC[Service]
        HPA[Horizontal Pod Autoscaler]
        POD1[Pod: FastAPI App]
        POD2[Pod: FastAPI App]
        PODN[Pod: FastAPI App ...]
        REDIS[(Redis - Cache)]
        PG[(PostgreSQL - Logs)]
    end

    subgraph "Monitoring Stack"
        PM[Prometheus]
        GF[Grafana Dashboard]
    end

    USER[Client / User]

    USER -->|REST Request| ING
    ING --> SVC
    SVC --> POD1
    SVC --> POD2
    SVC --> PODN

    POD1 --> REDIS
    POD1 --> PG
    POD1 -->|metrics| PM

    PM --> GF
    HPA -.->|scale| POD2
    HPA -.->|scale| PODN

    GH -->|push| GA
    GA -->|test & build| DR
    DR -->|pull| POD1
    DR -->|pull| POD2
    DR -->|pull| PODN
```

---

## Pipeline Flow

```mermaid
graph LR
    DEV[Developer Push] --> LINT[Lint / Type Check]
    LINT --> TEST[Run Tests]
    TEST --> BUILD[Docker Build]
    BUILD --> PUSH[Push to Registry]
    PUSH --> DEPLOY[Helm Upgrade]
    DEPLOY --> K8S[Kubernetes]
    K8S --> MONITOR[Prometheus + Grafana]

    style DEV fill:#4a9eff,color:#fff
    style K8S fill:#326ce5,color:#fff
    style MONITOR fill:#e6522c,color:#fff
```

---

## Request Lifecycle

```mermaid
sequenceDiagram
    participant C as Client
    participant I as NGINX Ingress
    participant A as FastAPI App
    participant R as Redis
    participant P as PostgreSQL
    participant M as Prometheus

    C->>I: POST /predict
    I->>A: Forward request
    A->>R: Check cache (sha256(input))
    alt Cache Hit
        R-->>A: Return cached prediction
    else Cache Miss
        A->>A: Load model & predict
        A->>R: Store result in cache
        A->>P: Log prediction (version, input, output, latency)
    end
    A-->>C: Return prediction
    A->>M: Update metrics (latency, count, cache hit ratio)
```

---

## Component Stack

| Layer | Technology | Role |
|-------|------------|------|
| **API** | FastAPI (Python 3.11) | Model serving via REST |
| **Containerization** | Docker | Reproducible environments |
| **Orchestration** | Kubernetes + HPA | Autoscaling, zero-downtime deploys |
| **Packaging** | Helm | Deploy as a single chart |
| **CI/CD** | GitHub Actions | Automated test → build → deploy |
| **Caching** | Redis | Reduce compute on repeated requests |
| **Logging** | PostgreSQL | Prediction audit trail and version tracking |
| **Monitoring** | Prometheus + Grafana | Real-time observability dashboards |

---

## Project Structure

```
Nebula/
├── app/                    # FastAPI application
│   ├── api/               # Route handlers
│   ├── core/              # Config, model loading, registry
│   ├── schemas/           # Pydantic models
│   ├── services/          # Redis cache, PostgreSQL logger
│   └── monitoring/        # Prometheus metrics
├── model/                 # Training script + artifacts
├── tests/                 # Test suite
├── docker/                # Dockerfile
├── helm/                  # Kubernetes Helm chart
├── prometheus/            # Prometheus config
├── grafana/               # Grafana dashboards
└── .github/workflows/     # CI/CD pipeline
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Kubernetes cluster (minikube/kind for local)
- Helm 3+
- kubectl

### Local Development (Standalone)

```bash
# Install dependencies
pip install -e ".[dev]"

# Train on the real workload dataset (CPU lags -> next-interval load)
python model/train.py --dataset data/datacenter_workload_300s.csv

# Run the app
uvicorn app.main:app --reload --port 8000
```

### Local Development (Full Stack)

```bash
# Start all services
docker compose up

# App at http://localhost:8000
# Prometheus at http://localhost:9090
# Grafana at http://localhost:3000
```

### Developer quickstart (self-serve)

No admin-issued key needed: register, mint your own key, upload a model, predict, then watch Grafana. Rules: username ≥3 chars, password ≥6 chars.

```bash
export BASE=http://localhost:8000          # your Render URL / localhost:8000
export USERNAME=demo_user PASSWORD=demo-pass-123

# 1) Create account (returns a session token) — or POST /dev/api/login if you already have one
curl -s -X POST $BASE/dev/api/register -H 'Content-Type: application/json' \
  -d "{\"username\":\"$USERNAME\",\"password\":\"$PASSWORD\"}"
export TOKEN=$(curl -s -X POST $BASE/dev/api/login -H 'Content-Type: application/json' \
  -d "{\"username\":\"$USERNAME\",\"password\":\"$PASSWORD\"}" \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["token"])')

# 2) Mint an API key (shown once — save it)
export KEY=$(curl -s -X POST $BASE/dev/api/mint-key -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{}' \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["api_key"])')

# 3) Upload the bundled tiny demo model (easiest).
#    Your own model: POST /dev/api/models as multipart, e.g.
#    curl -F name=my-model -F file=@model.joblib -H "Authorization: Bearer $TOKEN" $BASE/dev/api/models
export MODEL_ID=$(curl -s -X POST $BASE/dev/api/models/demo -H "Authorization: Bearer $TOKEN" \
  | python3 -c 'import sys,json;print(json.load(sys.stdin)["id"])')

# 4) Predict the uploaded model (model_id in the body; or X-Model-Id header)
curl -s -X POST $BASE/predict -H "X-API-Key: $KEY" -H 'Content-Type: application/json' \
  -d "{\"model_id\": $MODEL_ID, \"features\": [0.42, 0.55, 0.61, 0.48]}"

# 5) Simulate traffic, then open Grafana filtered to your tenant/model
curl -s -X POST $BASE/dev/api/models/$MODEL_ID/traffic -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' -d '{"total_requests": 120, "duration_seconds": 30}'
export GRAFANA_BASE=http://localhost:3000  # Grafana on compose; on Render use your Grafana URL
echo "$GRAFANA_BASE/d/nebula?var-tenant=$USERNAME&var-model=tiny-cpu-demo"
```

The demo model is named `tiny-cpu-demo`; for your own upload use its `name`. The tenant label is your username (minted keys are named `user:<username>`), so the Grafana *Uploaded-model* panels light up under that filter.

### Deploy to Kubernetes

```bash
# Package and deploy with Helm
helm install nebula ./helm

# Or upgrade
helm upgrade nebula ./helm
```

The CI `deploy` job is opt-in: set the `ENABLE_K8S_DEPLOY` repository variable to `true` and provide `KUBECONFIG_B64` + `NEBULA_ACTIVATE_API_KEY` secrets once a cluster exists. Without them the job is skipped, so lint, test, and image build stay green while Render serves `main`.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check |
| `GET` | `/ready` | Readiness probe |
| `POST` | `/predict` | Run model inference (returns `prediction_id`, numeric CPU forecast, replica advice) |
| `POST` | `/feedback` | Attach the true label to a prediction |
| `GET` | `/models` | List available model versions |
| `POST` | `/models/activate` | Switch active model version |
| `GET` | `/metrics` | Prometheus metrics |
| `GET` | `/admin` | Admin dashboard UI (manage & monitor everything) |
| `GET` | `/dev` | Developer dashboard UI (self-register/login, mint key, upload models, usage, quality) |
| `POST` | `/dev/api/register` | Create a developer account (username ≥3, password ≥6); returns a Bearer session token |
| `POST` | `/dev/api/login` | Log in with username/password; returns a Bearer session token |
| `POST` | `/dev/api/mint-key` | Mint your own `nbl_…` API key (Bearer token or existing key); raw key shown once |
| `POST` | `/dev/api/models` | Upload a model file (multipart `name` + `file`) |
| `POST` | `/dev/api/models/demo` | Clone the bundled `tiny-cpu-demo` model under your account |
| `POST` | `/dev/api/models/{id}/predict` | Predict with an uploaded model via the portal API |
| `POST`/`GET` | `/dev/api/models/{id}/traffic` | Start / poll simulated traffic against an uploaded model |
| `GET` | `/dev/api/me` | Key identity, quota used this minute, own prediction totals |
| `GET` | `/dev/api/predictions` | Predictions made with the caller's key only |
| `GET` | `/dev/api/usage` | Hourly request counts for the caller's key |
| `GET` | `/dev/api/quality` | Live model quality/drift plus the caller's own accuracy |
| `POST` | `/admin/api/login` | Exchange the admin key for an HttpOnly session cookie |
| `POST` | `/admin/api/logout` | Clear the admin session |
| `GET` | `/admin/api/session` | Report whether the caller is authenticated |
| `GET` | `/admin/api/overview` | Backends, versions + lineage, routing, metrics, quality, retrains |
| `GET` | `/admin/api/quality` | Live accuracy, drift score, baseline, alert thresholds |
| `GET` | `/admin/api/predictions` | Recent prediction log rows |
| `DELETE` | `/admin/api/predictions` | Clear the prediction log (demo/verification cleanup) |
| `POST` | `/admin/api/retrain` | Retrain from labelled feedback; promote only if accuracy improves |
| `GET` | `/admin/api/retrain/history` | Recent retraining runs and promotion decisions |
| `POST` | `/admin/api/canary` | Send a share of traffic to a candidate version |
| `DELETE` | `/admin/api/canary` | Stop the canary release |
| `POST` | `/admin/api/artifacts/backup` | Mirror model bundles into PostgreSQL |
| `GET` | `/admin/api/artifacts` | List versions stored durably |
| `POST` | `/admin/api/cache/flush` | Flush prediction cache |
| `GET` | `/admin/api/keys` | List API keys with per-key prediction counts |
| `POST` | `/admin/api/keys` | Create a key; the raw value is shown once |
| `DELETE` | `/admin/api/keys/{id}` | Revoke a key |

The admin UI (`/admin`) shows system status cards, live activity charts, model quality/lineage, retraining, canary controls, artifact backup, log cleanup, API-key management, model activation/rollback, cache flush, and recent predictions + metrics.

The developer UI (`/dev`) is self-serve: register or log in with a username/password (no admin-issued key needed), mint your own `nbl_…` API key from the portal, then upload a model (or use the bundled demo model), predict, and simulate traffic. A signed-in developer sees their minute quota with consumption, total/24h predictions, cache hits, average latency, their own accuracy from feedback, hourly usage, live model quality/drift, and only their own recent predictions — plus a *View in Grafana* link filtered to their tenant/model. An existing tenant key (`X-API-Key`) also works for the same endpoints; dashboard reads do not consume inference quota, and an admin identity is rejected so the two views stay separate. When `ACTIVATE_API_KEY` is set, admin data and mutating endpoints accept either the `X-API-Key` header or an HttpOnly session cookie from `/admin/api/login`; the dashboard signs in once instead of storing the key in the browser.

### Access control and model quality

- Set `ACTIVATE_API_KEY` to protect admin endpoints, and `REQUIRE_API_KEY=true` to require tenant keys on `/predict` and `/feedback`.
- Keys carry a per-minute quota enforced in Redis, so limits hold across replicas. Raw keys are never stored — only SHA-256 hashes.
- `POST /feedback` records delayed ground truth; `nebula_model_accuracy` and `nebula_feature_drift_score` expose live quality, and `nebula_alert_*` gauges flag threshold breaches for Grafana.
- Set `ALERT_WEBHOOK_URL` to push accuracy/drift breaches (and canary rollbacks) to Slack, Discord, Teams, or any JSON endpoint. Prometheus also evaluates `monitoring/alerts.yml`.
- `POST /admin/api/retrain` (or `RETRAIN_INTERVAL_SECONDS`) trains on labelled predictions plus the base dataset and promotes only when held-out accuracy beats the active version. Every run is recorded in `retrain_runs` with its dataset hash.
- Canary releases route a percentage of traffic to a candidate; the quality loop pulls the canary automatically once it has `CANARY_MIN_FEEDBACK` labels and misses the accuracy threshold.
- `/predict` returns `forecast.predicted_cpu` (probability-weighted from the load bands), a trend, and `scale_up` / `hold` / `scale_down` advice with a recommended replica count for `TARGET_CPU_UTILIZATION`.
- Model bundles are mirrored to PostgreSQL (`model_artifacts`) at boot and after retraining, then restored when the ephemeral container filesystem loses them. Set `ARTIFACT_BACKUP_ENABLED=false` on hosts whose database cannot take the binary write (the free Render Postgres restarts under it); the API then reports `{"backed_up": [], "skipped": "artifact backup disabled"}` instead of failing.
- Train on real data with `python model/train.py --dataset data.csv` (header row, numeric features, label last). Lineage (dataset hash, params, baseline) is written to `meta.json` and synced to PostgreSQL. Datasets are validated (row count, finite features, at least two classes) before fitting.

---

## Monitoring

### Key Metrics

| Metric | Type | Description |
|--------|------|-------------|
| `nebula_requests_total` | Counter | Total prediction requests |
| `nebula_request_duration_seconds` | Histogram | Request latency distribution |
| `nebula_cache_hits_total` | Counter | Cache hit count |
| `nebula_cache_misses_total` | Counter | Cache miss count |
| `nebula_cache_hit_ratio` | Gauge | Current cache hit ratio |
| `nebula_predictions_by_version` | Counter | Predictions per model version |

### Grafana Dashboard Panels

- How-to-demo panel (portal upload → simulate traffic → watch the burst; Render scaling advice vs kind HPA)
- Request Rate (RPS)
- Latency p50 / p95 / p99
- Model accuracy, feature drift, quality alerts
- Predictions by Model Version, Cache Hits vs Misses + Hit Ratio
- Feedback rate, confidence distribution, process CPU / memory
- Requests by endpoint
- Uploaded-model panels (filterable by Tenant/Model): request rate, latency p95, cache outcomes
- Predicted CPU forecast + scaling recommendations by action (advisory on Render; the Helm HPA is the real autoscaler on Kubernetes)

---

## CI/CD Pipeline

```mermaid
graph TD
    PUSH[git push] --> LINT[Job: lint]
    PUSH --> TEST[Job: test]
    LINT --> BUILD[Job: build & push]
    TEST --> BUILD
    BUILD --> STAGING[Deploy to Staging]
    STAGING --> APPROVAL{Manual Approval}
    APPROVAL -->|Approved| PROD[Deploy to Production]
    APPROVAL -->|Rejected| STOP[🚫 Stop]

    style PROD fill:#28a745,color:#fff
    style STOP fill:#dc3545,color:#fff
```

---

## Literature Survey Summary

| Paper | Key Insight | Relevance |
|-------|-------------|-----------|
| Augustyn et al. (2024) — HPA Tuning | Statistical method for better HPA thresholds | Informs our multi-metric HPA configuration |
| MLOps Integration (2024) | CI/CD + version control for ML pipelines | Directly maps to our GitHub Actions pipeline |
| Zarour et al. (2025) — MLOps Best Practices | 9 key MLOps practices, maturity models | Validates our feature set (automation, monitoring, collaboration) |

---

## Future Work

- [x] Canary deployments (gradual traffic shifting)
- [x] Model drift detection (data distribution monitoring)
- [x] Automated model retraining trigger
- [x] Webhook-based model update notifications
- [ ] A/B testing between model versions with per-arm reporting
- [ ] Multi-model serving (deploy >1 model per cluster)
