"""Model-quality and drift evaluation.

Quality comes from delayed ground-truth feedback stored with predictions.
Drift compares the mean of recent inputs against the training baseline captured
in each model's meta.json (mean/std per feature), reporting the average
z-distance in baseline standard deviations.
"""

import logging

from app.monitoring.metrics import set_quality_gauges

logger = logging.getLogger(__name__)


def compute_drift(
    recent_features: list[list[float]], baseline: dict | None
) -> float | None:
    """Average per-feature |mean_shift| / baseline_std over recent inputs."""
    if not baseline or len(recent_features) < 5:
        return None
    means = baseline.get("mean") or []
    stds = baseline.get("std") or []
    if not means or len(means) != len(stds):
        return None

    usable = [row for row in recent_features if len(row) == len(means)]
    if len(usable) < 5:
        return None

    scores: list[float] = []
    for idx, (base_mean, base_std) in enumerate(zip(means, stds, strict=True)):
        recent_mean = sum(row[idx] for row in usable) / len(usable)
        denom = float(base_std) if abs(float(base_std)) > 1e-9 else 1.0
        scores.append(abs(recent_mean - float(base_mean)) / denom)
    return round(sum(scores) / len(scores), 4)


async def compute_quality(app) -> dict:
    """Collect quality + drift, update gauges, and return the dashboard payload."""
    logger_ = app.state.prediction_logger
    registry = app.state.registry
    settings = app.state.settings

    try:
        active = registry.get_active_version()
        baseline = registry.get_baseline(active)
    except Exception:
        active, baseline = None, None

    try:
        quality = await logger_.quality()
    except Exception:
        logger.warning("Quality aggregation failed", exc_info=True)
        quality = {
            "total_predictions": 0,
            "labeled": 0,
            "correct": 0,
            "accuracy": None,
            "avg_confidence": 0.0,
            "by_version": {},
        }

    # Score the model that is actually serving traffic, not historical versions.
    scoped = (quality.get("by_version") or {}).get(active) if active else None
    if scoped and scoped.get("labeled"):
        quality["accuracy"] = scoped["accuracy"]
        quality["labeled"] = scoped["labeled"]
    quality["scope"] = active

    try:
        recent = await logger_.recent_inputs(200, active)
    except Exception:
        recent = []

    drift = compute_drift(recent, baseline)
    accuracy = quality.get("accuracy")
    labeled = int(quality.get("labeled") or 0)

    accuracy_low = bool(
        accuracy is not None
        and labeled >= settings.quality_min_feedback
        and accuracy < settings.quality_accuracy_threshold
    )
    drift_high = bool(
        drift is not None and drift > settings.quality_drift_threshold
    )

    set_quality_gauges(
        accuracy=accuracy,
        drift=drift,
        labeled=labeled,
        accuracy_low=accuracy_low,
        drift_high=drift_high,
    )

    return {
        **quality,
        "active_version": active,
        "drift_score": drift,
        "baseline": baseline,
        "thresholds": {
            "accuracy": settings.quality_accuracy_threshold,
            "drift": settings.quality_drift_threshold,
            "min_feedback": settings.quality_min_feedback,
        },
        "alerts": {
            "accuracy_low": accuracy_low,
            "drift_high": drift_high,
            "any": accuracy_low or drift_high,
        },
    }
