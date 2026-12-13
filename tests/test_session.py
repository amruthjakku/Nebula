"""Admin dashboard session login."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app


async def test_login_grants_session_access(artifacts_dir):
    settings = Settings(
        model_artifacts_dir=artifacts_dir,
        redis_url="",
        postgres_dsn="",
        activate_api_key="admin-key",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/admin/api/overview")).status_code == 401
            assert (
                await client.post("/admin/api/login", json={"password": "wrong"})
            ).status_code == 401

            login = await client.post("/admin/api/login", json={"password": "admin-key"})
            assert login.status_code == 200
            assert login.json()["authenticated"] is True
            assert "nebula_admin" in client.cookies

            assert (await client.get("/admin/api/overview")).status_code == 200

            await client.post("/admin/api/logout")
            assert (await client.get("/admin/api/overview")).status_code == 401
