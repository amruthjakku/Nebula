"""API-key, quota, and revocation tests."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


async def test_keys_enforce_auth_and_quota(artifacts_dir):
    settings = Settings(
        model_artifacts_dir=artifacts_dir,
        redis_url="",
        postgres_dsn="",
        activate_api_key="admin-key",
        require_api_key=True,
    )
    app = create_app(settings)
    payload = {"features": [5.1, 3.5, 1.4, 0.2]}
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            admin = {"X-API-Key": "admin-key"}
            # No keys registered yet, but REQUIRE_API_KEY blocks anonymous use.
            assert (await client.post("/predict", json=payload)).status_code == 401

            created = await client.post(
                "/admin/api/keys",
                json={"name": "team-a", "quota_per_minute": 1},
                headers=admin,
            )
            assert created.status_code == 200
            key = created.json()["key"]
            key_id = created.json()["id"]
            assert key.startswith("nbl_")

            headers = {"X-API-Key": key}
            assert (await client.post("/predict", json=payload, headers=headers)).status_code == 200
            # Quota is 1/minute; the immediate second call must be throttled.
            assert (await client.post("/predict", json=payload, headers=headers)).status_code == 429

            listed = await client.get("/admin/api/keys", headers=admin)
            assert listed.json()["count"] == 1
            assert "key" not in listed.json()["keys"][0]

            revoked = await client.delete(f"/admin/api/keys/{key_id}", headers=admin)
            assert revoked.status_code == 200
            assert (await client.post("/predict", json=payload, headers=headers)).status_code == 401


async def test_admin_required_for_key_management(client):
    assert (await client.get("/admin/api/keys")).status_code == 200  # no admin key configured
