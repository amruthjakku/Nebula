"""API tests: health/readiness, predict (miss then hit), versioning/rollback."""


async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


async def test_ready(client):
    resp = await client.get("/ready")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ready"
    assert body["model"] == "v2"


async def test_predict_miss_then_hit(client):
    payload = {"features": [5.1, 3.5, 1.4, 0.2]}
    first = await client.post("/predict", json=payload)
    assert first.status_code == 200
    body = first.json()
    assert body["label"] in ("setosa", "versicolor", "virginica")
    assert body["cache_hit"] is False
    assert body["model_version"] == "v2"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["latency_ms"] >= 0

    second = await client.post("/predict", json=payload)
    assert second.status_code == 200
    assert second.json()["cache_hit"] is True
    assert second.json()["label"] == body["label"]


async def test_predict_explicit_version(client):
    resp = await client.post(
        "/predict", json={"features": [5.1, 3.5, 1.4, 0.2], "model_version": "v1"}
    )
    assert resp.status_code == 200
    assert resp.json()["model_version"] == "v1"


async def test_predict_unknown_version(client):
    resp = await client.post(
        "/predict", json={"features": [5.1, 3.5, 1.4, 0.2], "model_version": "nope"}
    )
    assert resp.status_code == 503


async def test_predict_rejects_wrong_feature_count(client):
    resp = await client.post("/predict", json={"features": [1.0, 2.0]})
    assert resp.status_code == 422


async def test_list_and_rollback_models(client):
    listing = await client.get("/models")
    assert listing.status_code == 200
    versions = {m["version"]: m for m in listing.json()}
    assert set(versions) == {"v1", "v2"}
    assert versions["v2"]["is_active"] is True

    # Roll back to v1; the same input must not serve the stale v2 cache entry
    # because the cache key includes the model version.
    payload = {"features": [6.0, 2.9, 4.5, 1.5]}
    await client.post("/predict", json=payload)  # warm v2 cache
    activated = await client.post("/models/activate", json={"version": "v1"})
    assert activated.status_code == 200
    assert activated.json() == {"active_version": "v1", "previous_version": "v2"}

    after = await client.post("/predict", json=payload)
    assert after.json()["model_version"] == "v1"
    assert after.json()["cache_hit"] is False

    # Restore v2 for any later tests sharing the session-scoped artifacts.
    await client.post("/models/activate", json={"version": "v2"})


async def test_activate_unknown_version(client):
    resp = await client.post("/models/activate", json={"version": "ghost"})
    assert resp.status_code == 404


async def test_metrics_endpoint(client):
    await client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    resp = await client.get("/metrics")
    assert resp.status_code == 200
    text = resp.text
    assert "nebula_requests_total" in text
    assert "nebula_cache_hits_total" in text
    assert "nebula_predictions_by_version" in text
