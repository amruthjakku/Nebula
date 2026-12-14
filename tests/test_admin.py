"""Admin API + UI tests."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


async def test_admin_page_served(client):
    resp = await client.get("/admin")
    assert resp.status_code == 200
    assert "Nebula" in resp.text and "admin/api/overview" in resp.text
    assert 'placeholder="Admin password"' in resp.text  # clear sign-in affordance


async def test_admin_overview_and_predictions(client):
    await client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    overview = await client.get("/admin/api/overview")
    assert overview.status_code == 200
    body = overview.json()
    assert body["active_version"] == "v2"
    assert {v["version"] for v in body["versions"]} == {"v1", "v2"}
    assert body["cache_backend"] == "memory"
    assert "nebula_requests_total" in body["metrics"]

    preds = await client.get("/admin/api/predictions?limit=5")
    assert preds.status_code == 200
    assert preds.json()["count"] >= 1
    assert preds.json()["predictions"][0]["model_version"] == "v2"


async def test_admin_clear_prediction_log(client):
    await client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert (await client.get("/admin/api/predictions")).json()["count"] >= 1
    cleared = await client.delete("/admin/api/predictions")
    assert cleared.status_code == 200
    assert cleared.json()["deleted"] >= 1
    assert (await client.get("/admin/api/predictions")).json()["count"] == 0


async def test_admin_flush_cache(client):
    await client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    flushed = await client.post("/admin/api/cache/flush")
    assert flushed.status_code == 200
    assert flushed.json()["flushed_keys"] >= 1
    # Next identical prediction is a miss again.
    again = await client.post("/predict", json={"features": [5.1, 3.5, 1.4, 0.2]})
    assert again.json()["cache_hit"] is False


async def test_admin_api_key_required_when_configured(artifacts_dir):
    settings = Settings(
        model_artifacts_dir=artifacts_dir,
        redis_url="",
        postgres_dsn="",
        activate_api_key="s3cret",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            assert (await c.get("/admin/api/overview")).status_code == 401
            ok = await c.get("/admin/api/overview", headers={"X-API-Key": "s3cret"})
            assert ok.status_code == 200
            assert (await c.post("/models/activate", json={"version": "v1"})).status_code == 401
