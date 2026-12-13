"""Canary traffic split through the admin API."""

import shutil

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


async def test_canary_receives_all_traffic_then_stops(artifacts_dir, tmp_path):
    local = tmp_path / "artifacts"
    shutil.copytree(artifacts_dir, local)
    settings = Settings(model_artifacts_dir=str(local), redis_url="", postgres_dsn="")
    app = create_app(settings)
    payload = {"features": [5.1, 3.5, 1.4, 0.2]}
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            started = await client.post(
                "/admin/api/canary", json={"version": "v1", "weight": 100}
            )
            assert started.status_code == 200
            assert started.json()["canary"] == "v1"

            served = await client.post("/predict", json=payload)
            assert served.json()["model_version"] == "v1"
            assert served.json()["canary"] is True

            stopped = await client.delete("/admin/api/canary")
            assert stopped.json()["canary"] is None
            again = await client.post("/predict", json=payload)
            assert again.json()["model_version"] == "v2"
            assert again.json()["canary"] is False


async def test_canary_rejects_unknown_version(artifacts_dir):
    settings = Settings(model_artifacts_dir=artifacts_dir, redis_url="", postgres_dsn="")
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post(
                "/admin/api/canary", json={"version": "ghost", "weight": 10}
            )
            assert response.status_code == 404
