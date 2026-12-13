"""Numeric forecast and advisory scaling recommendation."""

from app.services.scaling import forecast_cpu


def test_high_probability_scales_up():
    forecast = forecast_cpu(
        {"low": 0.0, "medium": 0.0, "high": 1.0},
        [0.5, 0.6, 0.7, 0.5],
        current_replicas=1,
        target_utilization=0.7,
    )
    assert forecast is not None
    assert forecast["predicted_cpu"] == 0.9
    assert forecast["action"] == "scale_up"
    assert forecast["recommended_replicas"] == 2
    assert forecast["trend"] == 0.2


def test_low_probability_holds():
    forecast = forecast_cpu(
        {"low": 1.0, "medium": 0.0, "high": 0.0},
        [0.3, 0.25, 0.2, 0.3],
        current_replicas=1,
    )
    assert forecast is not None
    assert forecast["action"] == "hold"
    assert forecast["predicted_cpu"] == 0.3


def test_extra_replicas_allow_scale_down():
    forecast = forecast_cpu(
        {"low": 0.0, "medium": 1.0, "high": 0.0},
        [0.5, 0.5, 0.5, 0.5],
        current_replicas=4,
    )
    assert forecast is not None
    assert forecast["recommended_replicas"] == 4  # 0.6*4/0.7 = 3.43 -> 4
    assert forecast["action"] == "hold"


def test_missing_probabilities_returns_none():
    assert forecast_cpu(None, [0.5, 0.5, 0.5, 0.5]) is None
