"""Prometheus metrics for Nebula.

Metric names follow the README/dashboard contract:
``nebula_requests_total``, ``nebula_request_duration_seconds``,
``nebula_cache_hits_total``, ``nebula_cache_misses_total``,
``nebula_cache_hit_ratio``, ``nebula_predictions_by_version``.
"""

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

REQUESTS = Counter("nebula_requests_total", "Total prediction requests", ["endpoint"])
DURATION = Histogram(
    "nebula_request_duration_seconds",
    "Prediction request latency in seconds",
    ["endpoint"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
CACHE_HITS = Counter("nebula_cache_hits_total", "Prediction cache hits")
CACHE_MISSES = Counter("nebula_cache_misses_total", "Prediction cache misses")
CACHE_HIT_RATIO = Gauge("nebula_cache_hit_ratio", "Cache hit ratio (hits / total lookups)")
PREDICTIONS_BY_VERSION = Counter(
    "nebula_predictions_by_version", "Predictions served per model version", ["model_version"]
)
CONFIDENCE = Histogram(
    "nebula_prediction_confidence",
    "Confidence of served predictions",
    buckets=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0),
)
FEEDBACK_TOTAL = Counter("nebula_feedback_total", "Ground-truth feedback submissions")
MODEL_ACCURACY = Gauge("nebula_model_accuracy", "Accuracy over labeled predictions")
DRIFT_SCORE = Gauge(
    "nebula_feature_drift_score", "Mean feature z-shift vs training baseline"
)
ALERT_ACCURACY_LOW = Gauge(
    "nebula_alert_accuracy_low", "1 when live accuracy is below the threshold"
)
ALERT_DRIFT_HIGH = Gauge(
    "nebula_alert_drift_high", "1 when feature drift exceeds the threshold"
)
SCALING_RECOMMENDATIONS = Counter(
    "nebula_scaling_recommendations_total",
    "Advisory scaling recommendations by action",
    ["action"],
)
PREDICTED_CPU = Gauge("nebula_predicted_cpu", "Last forecast CPU utilization (0-1)")
CANARY_REQUESTS = Counter(
    "nebula_canary_requests_total", "Predictions served by a canary version"
)
# Per-tenant uploaded models (portal/Grafana filtering by tenant + model).
MODEL_REQUESTS = Counter(
    "nebula_model_requests_total",
    "Uploaded-model prediction requests",
    ["tenant", "model", "version"],
)
MODEL_DURATION = Histogram(
    "nebula_model_request_duration_seconds",
    "Uploaded-model prediction latency",
    ["tenant", "model", "version"],
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0),
)
MODEL_CACHE = Counter(
    "nebula_model_cache_total",
    "Uploaded-model cache outcomes",
    ["tenant", "model", "version", "result"],
)


def _refresh_hit_ratio() -> None:
    hits = CACHE_HITS._value.get()  # prometheus_client internal value access
    misses = CACHE_MISSES._value.get()
    total = hits + misses
    CACHE_HIT_RATIO.set(hits / total if total else 0.0)


def observe_prediction(
    endpoint: str, latency_seconds: float, model_version: str, cache_hit: bool
) -> None:
    REQUESTS.labels(endpoint=endpoint).inc()
    DURATION.labels(endpoint=endpoint).observe(latency_seconds)
    if cache_hit:
        CACHE_HITS.inc()
    else:
        CACHE_MISSES.inc()
        PREDICTIONS_BY_VERSION.labels(model_version=model_version).inc()
    _refresh_hit_ratio()


def observe_canary() -> None:
    CANARY_REQUESTS.inc()


def observe_model_prediction(
    tenant: str, model: str, version: str, latency_seconds: float, cache_hit: bool
) -> None:
    labels = {"tenant": tenant, "model": model, "version": version}
    MODEL_REQUESTS.labels(**labels).inc()
    MODEL_DURATION.labels(**labels).observe(latency_seconds)
    MODEL_CACHE.labels(**labels, result="hit" if cache_hit else "miss").inc()


def observe_confidence(confidence: float) -> None:
    CONFIDENCE.observe(float(confidence))


def observe_feedback() -> None:
    FEEDBACK_TOTAL.inc()


def observe_scaling(action: str, predicted_cpu: float | None = None) -> None:
    SCALING_RECOMMENDATIONS.labels(action=action).inc()
    if predicted_cpu is not None:
        PREDICTED_CPU.set(float(predicted_cpu))


def set_quality_gauges(
    *, accuracy: float | None, drift: float | None, labeled: int,
    accuracy_low: bool, drift_high: bool
) -> None:
    MODEL_ACCURACY.set(float(accuracy) if accuracy is not None else 0.0)
    DRIFT_SCORE.set(float(drift) if drift is not None else 0.0)
    ALERT_ACCURACY_LOW.set(1.0 if accuracy_low else 0.0)
    ALERT_DRIFT_HIGH.set(1.0 if drift_high else 0.0)


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST


def snapshot_metrics() -> dict:
    """Point-in-time values for the admin dashboard (no Prometheus scrape)."""
    from prometheus_client import REGISTRY

    out: dict[str, float] = {}
    by_version: dict[str, float] = {}
    for family in REGISTRY.collect():
        for sample in family.samples:
            if sample.name == "nebula_predictions_by_version_total":
                by_version[sample.labels.get("model_version", "?")] = float(sample.value)
            elif sample.name.startswith("nebula_") and sample.name.endswith(("_total", "_count")):
                out[sample.name] = out.get(sample.name, 0.0) + float(sample.value)
    out["nebula_predictions_by_version"] = by_version  # type: ignore[assignment]
    out["nebula_cache_hit_ratio"] = float(CACHE_HIT_RATIO._value.get())
    out["nebula_model_accuracy"] = float(MODEL_ACCURACY._value.get())
    out["nebula_feature_drift_score"] = float(DRIFT_SCORE._value.get())
    out["nebula_alert_accuracy_low"] = float(ALERT_ACCURACY_LOW._value.get())
    out["nebula_alert_drift_high"] = float(ALERT_DRIFT_HIGH._value.get())
    out["nebula_feedback_total"] = float(FEEDBACK_TOTAL._value.get())
    out["nebula_predicted_cpu"] = float(PREDICTED_CPU._value.get())
    return out
