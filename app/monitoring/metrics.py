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
    return out
