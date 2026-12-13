"""Model-quality tests: feedback, accuracy aggregation, drift."""

from app.monitoring.quality import compute_drift


async def test_feedback_updates_accuracy(client):
    response = await client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    prediction_id = response.json()["prediction_id"]
    assert prediction_id is not None

    feedback = await client.post(
        "/feedback", json={"prediction_id": prediction_id, "actual_label": "setosa"}
    )
    assert feedback.status_code == 200
    body = feedback.json()
    assert body["correct"] is True
    assert body["accuracy"] == 1.0

    quality = await client.get("/admin/api/quality")
    assert quality.status_code == 200
    payload = quality.json()
    assert payload["labeled"] >= 1
    assert payload["accuracy"] == 1.0
    assert payload["alerts"]["any"] is False


async def test_feedback_incorrect_label(client):
    response = await client.post("/predict", json={"features": [6.7, 3.1, 4.7, 1.5]})
    prediction_id = response.json()["prediction_id"]
    feedback = await client.post(
        "/feedback", json={"prediction_id": prediction_id, "actual_label": "virginica"}
    )
    assert feedback.status_code == 200
    assert feedback.json()["correct"] is False


async def test_feedback_unknown_prediction(client):
    response = await client.post(
        "/feedback", json={"prediction_id": 999999, "actual_label": "setosa"}
    )
    assert response.status_code == 404


def test_drift_matches_baseline():
    baseline = {"mean": [1.0, 2.0, 3.0, 4.0], "std": [1.0, 1.0, 1.0, 1.0]}
    assert compute_drift([[1, 2, 3, 4]] * 5, baseline) == 0.0
    assert compute_drift([[2, 2, 3, 4]] * 5, baseline) == 0.25
    assert compute_drift([[1, 2, 3, 4]] * 5, None) is None
    assert compute_drift([[1, 2, 3, 4]], baseline) is None
