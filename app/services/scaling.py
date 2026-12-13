"""Numeric CPU forecast and an advisory scaling recommendation.

The served model is a three-band classifier over the next interval's CPU
utilization. Its class probabilities are converted into an expected utilization
by weighting each band's representative center, which gives callers a number
and a concrete replica recommendation instead of a bare ``low/medium/high``.

The recommendation is advisory: it assumes load is spread evenly over the
caller's replicas and sizes the fleet so each replica stays under
``TARGET_UTILIZATION``.
"""

import math

BAND_CENTERS = {"low": 0.30, "medium": 0.60, "high": 0.90}
DEFAULT_CENTER = 0.60


def forecast_cpu(
    probabilities: dict[str, float] | None,
    features: list[float],
    *,
    current_replicas: int = 1,
    target_utilization: float = 0.70,
) -> dict | None:
    if not probabilities:
        return None

    total = sum(float(p) for p in probabilities.values())
    if total <= 0:
        return None
    predicted = sum(
        BAND_CENTERS.get(label, DEFAULT_CENTER) * float(prob)
        for label, prob in probabilities.items()
    ) / total

    target = min(max(float(target_utilization), 0.05), 1.0)
    replicas = max(int(current_replicas), 1)
    # Load is proportional to the fleet; more replicas mean less per replica.
    required = max(1, math.ceil(predicted * replicas / target))
    if required > replicas:
        action = "scale_up"
    elif required < replicas:
        action = "scale_down"
    else:
        action = "hold"

    trend = float(features[2]) - float(features[0]) if len(features) >= 3 else 0.0
    return {
        "predicted_cpu": round(predicted, 4),
        "predicted_cpu_pct": round(predicted * 100, 2),
        "trend": round(trend, 4),
        "action": action,
        "recommended_replicas": required,
        "current_replicas": replicas,
        "target_utilization": target,
        "reason": (
            f"probability-weighted next-interval CPU is {predicted:.0%} at {replicas} "
            f"replica(s); {required} keeps per-replica load under {target:.0%}"
        ),
        "method": "probability-weighted band centers",
    }
