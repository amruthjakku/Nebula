"""Metrics tests: counters move, hit-ratio gauge tracks lookups."""

from prometheus_client import REGISTRY

from app.monitoring.metrics import (
    CACHE_HIT_RATIO,
    CACHE_HITS,
    CACHE_MISSES,
    observe_prediction,
)


def _value(metric) -> float:
    return metric._value.get()


def test_observe_prediction_updates_metrics():
    hits_before = _value(CACHE_HITS)
    misses_before = _value(CACHE_MISSES)

    observe_prediction("/predict", 0.01, "v2", cache_hit=False)
    observe_prediction("/predict", 0.002, "v2", cache_hit=True)

    assert _value(CACHE_HITS) == hits_before + 1
    assert _value(CACHE_MISSES) == misses_before + 1
    assert 0.0 <= CACHE_HIT_RATIO._value.get() <= 1.0
    assert REGISTRY.get_sample_value(
        "nebula_predictions_by_version_total", {"model_version": "v2"}
    ) is not None
