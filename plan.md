# Project Nebula — Implementation Plan

An MLOps platform for automated ML model deployment using Docker, Kubernetes, Helm, GitHub Actions, FastAPI, Redis, PostgreSQL, Prometheus, and Grafana.

---

## Project Structure

```
Nebula/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI entry point
│   ├── api/
│   │   ├── __init__.py
│   │   └── predict.py           # /predict endpoint
│   ├── core/
│   │   ├── __init__.py
│   │   ├── config.py            # Settings via pydantic-settings
│   │   ├── model_loader.py      # Load/serve ML model
│   │   └── model_registry.py    # Model version tracking & rollback
│   ├── schemas/
│   │   ├── __init__.py
│   │   └── prediction.py        # Request/response schemas
│   ├── services/
│   │   ├── __init__.py
│   │   ├── cache.py             # Redis cache client
│   │   └── logger.py            # PostgreSQL prediction logger
│   └── monitoring/
│       ├── __init__.py
│       └── metrics.py           # Prometheus metrics
├── model/
│   ├── train.py                 # sklearn iris training script
│   └── artifacts/               # Trained model version artifacts
├── tests/
│   ├── test_api.py
│   ├── test_cache.py
│   └── test_metrics.py
├── docker/
│   ├── Dockerfile
│   └── .dockerignore
├── helm/
│   ├── Chart.yaml
│   ├── values.yaml
│   ├── templates/
│   │   ├── deployment.yaml
│   │   ├── service.yaml
│   │   ├── hpa.yaml
│   │   ├── ingress.yaml
│   │   ├── configmap.yaml
│   │   ├── secret.yaml
│   │   ├── pvc.yaml
│   │   └── tests/
│   │       └── test-connection.yaml
│   └── charts/
│       ├── redis/
│       └── postgresql/
├── docker-compose.yml
├── pyproject.toml
├── .github/workflows/
│   └── ci-cd.yml
├── prometheus/
│   └── prometheus.yml
├── grafana/
│   └── dashboards/
│       └── nebula-dashboard.json
├── .gitignore
├── .env.example
├── plan.md
└── README.md
```

---

## Phases

### Phase 1 — Core Application (FastAPI + Model Serving)

| Step | Description | Files |
|------|-------------|-------|
| 1.1 | Initialize Python project with dependencies | `pyproject.toml` |
| 1.2 | Environment configuration via pydantic-settings | `app/core/config.py` |
| 1.3 | Pydantic request/response schemas | `app/schemas/prediction.py` |
| 1.4 | Abstract model loader (pickle/ONNX support) | `app/core/model_loader.py` |
| 1.5 | POST /predict endpoint | `app/api/predict.py` |
| 1.6 | FastAPI app with lifespan, CORS, routers | `app/main.py` |
| 1.7 | Sklearn iris training script + saved model | `model/train.py`, `model/artifacts/` |
| 1.8 | API tests | `tests/test_api.py` |

### Phase 2 — Caching & Logging

| Step | Description | Files |
|------|-------------|-------|
| 2.1 | Redis cache (sha256 input hash, configurable TTL) | `app/services/cache.py` |
| 2.2 | PostgreSQL async logger (model_version, input, output, latency, timestamp) | `app/services/logger.py` |
| 2.3 | Cache hit/miss metrics | `app/monitoring/metrics.py` |
| 2.4 | Integration tests for cache + logger | `tests/test_cache.py` |

### Phase 3 — Model Versioning & Rollback

| Step | Description | Files |
|------|-------------|-------|
| 3.1 | Model registry — reads model artifact directory, maps versions | `app/core/model_registry.py` |
| 3.2 | GET /models — list available versions | `app/api/predict.py` |
| 3.3 | POST /models/activate — switch active version (zero-downtime) | `app/api/predict.py` |
| 3.4 | Version audit trail via prediction logs | `app/services/logger.py` |

### Phase 4 — Monitoring (Prometheus + Grafana)

| Step | Description | Files |
|------|-------------|-------|
| 4.1 | Custom Prometheus metrics (request count, latency histogram, prediction distribution, cache hit ratio) | `app/monitoring/metrics.py` |
| 4.2 | Prometheus middleware in FastAPI | `app/main.py` |
| 4.3 | Prometheus scrape config | `prometheus/prometheus.yml` |
| 4.4 | Grafana dashboard (request rate, latency p50/p95/p99, cache hit ratio, pod resources, prediction distribution) | `grafana/dashboards/nebula-dashboard.json` |

### Phase 5 — Containerization (Docker)

| Step | Description | Files |
|------|-------------|-------|
| 5.1 | Multi-stage Dockerfile (dependencies → app → slim runtime) | `docker/Dockerfile` |
| 5.2 | .dockerignore | `docker/.dockerignore` |
| 5.3 | docker-compose.yml (app + redis + postgres + prometheus + grafana) | `docker-compose.yml` |
| 5.4 | Validate full stack locally | — |

### Phase 6 — Kubernetes (Helm Charts)

| Step | Description | Files |
|------|-------------|-------|
| 6.1 | Helm Chart.yaml | `helm/Chart.yaml` |
| 6.2 | Configurable values.yaml | `helm/values.yaml` |
| 6.3 | Deployment (resource limits, probes, Prometheus annotations) | `helm/templates/deployment.yaml` |
| 6.4 | ClusterIP Service | `helm/templates/service.yaml` |
| 6.5 | HorizontalPodAutoscaler (CPU 50%, memory 70%, min 2, max 10) | `helm/templates/hpa.yaml` |
| 6.6 | NGINX Ingress | `helm/templates/ingress.yaml` |
| 6.7 | ConfigMap | `helm/templates/configmap.yaml` |
| 6.8 | Secrets | `helm/templates/secret.yaml` |
| 6.9 | PVC for PostgreSQL | `helm/templates/pvc.yaml` |
| 6.10 | Redis + PostgreSQL subcharts | `helm/charts/` |
| 6.11 | Helm test pod | `helm/templates/tests/test-connection.yaml` |

### Phase 7 — CI/CD (GitHub Actions)

| Step | Description | Files |
|------|-------------|-------|
| 7.1 | Lint job (ruff, mypy) | `.github/workflows/ci-cd.yml` |
| 7.2 | Test job (pytest + coverage, service containers for Redis/PostgreSQL) | `.github/workflows/ci-cd.yml` |
| 7.3 | Build job (Docker build + push to ghcr.io) | `.github/workflows/ci-cd.yml` |
| 7.4 | Deploy job (helm upgrade --install via kubectl) | `.github/workflows/ci-cd.yml` |

### Phase 8 — Polish

| Step | Description | Files |
|------|-------------|-------|
| 8.1 | .env.example | `.env.example` |
| 8.2 | .gitignore | `.gitignore` |
| 8.3 | Health + readiness endpoints | `app/main.py` |
| 8.4 | Graceful shutdown handler | `app/main.py` |

---

## Architecture Decisions

| Area | Decision | Rationale |
|------|----------|-----------|
| Cache key | `sha256(serialize(input))` | Deterministic, handles any input shape |
| Cache TTL | Configurable, default 1 hour | Balances freshness vs hit rate |
| Model loading | Abstract base class + concrete implementations | Model-agnostic |
| HPA metrics | CPU + memory + custom Prometheus (request rate) | Multi-metric autoscaling |
| Secrets | Kubernetes Secrets + GitHub Actions secrets | No hardcoded credentials |
| DB schema | `predictions(id, model_version, input_json, output_json, latency_ms, created_at)` | Simple, queryable for rollback |

---

## Estimated Effort

| Phase | Files | Complexity |
|-------|-------|------------|
| 1. Core App | 6-8 | Medium |
| 2. Cache + Log | 3-4 | Medium |
| 3. Versioning | 2-3 | Medium |
| 4. Monitoring | 2-3 | Medium |
| 5. Docker | 3 | Low |
| 6. Helm | 10-12 | High |
| 7. CI/CD | 1 | Medium |
| 8. Polish | 4-5 | Low |
| **Total** | **~35-40** | |
