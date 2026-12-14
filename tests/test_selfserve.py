"""Self-service accounts: register/login with username+password, mint keys,
bearer-token access to /dev, and admin username/password login."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app

PAYLOAD = {"features": [5.1, 3.5, 1.4, 0.2]}


async def test_register_login_mint_and_use_key(client):
    reg = await client.post(
        "/dev/api/register", json={"username": "dev-one", "password": "hunter22"}
    )
    assert reg.status_code == 201
    token = reg.json()["token"]
    bearer = {"Authorization": f"Bearer {token}"}

    # Dashboard works before any key exists (zeros, synthetic key card).
    me = (await client.get("/dev/api/me", headers=bearer)).json()
    assert me["key"]["name"] == "dev-one"
    assert me["usage"]["total_predictions"] == 0
    assert me["user"]["username"] == "dev-one"

    minted = await client.post("/dev/api/mint-key", json={}, headers=bearer)
    assert minted.status_code == 200
    raw = minted.json()["api_key"]
    assert raw.startswith("nbl_")

    # The minted key authorizes predictions and scopes /dev reads.
    pred = await client.post("/predict", json=PAYLOAD, headers={"X-API-Key": raw})
    assert pred.status_code == 200
    me2 = (await client.get("/dev/api/me", headers=bearer)).json()
    assert me2["key"]["name"] == "user:dev-one"
    assert me2["usage"]["total_predictions"] == 1

    # Bearer token also scopes reads directly.
    mine = (await client.get("/dev/api/predictions", headers=bearer)).json()
    assert mine["count"] == 1


async def test_register_duplicate_and_bad_login(client):
    body = {"username": "dupuser", "password": "hunter22"}
    assert (await client.post("/dev/api/register", json=body)).status_code == 201
    assert (await client.post("/dev/api/register", json=body)).status_code == 409
    bad = await client.post(
        "/dev/api/login", json={"username": "dupuser", "password": "wrong-pass"}
    )
    assert bad.status_code == 401
    good = await client.post(
        "/dev/api/login", json={"username": "dupuser", "password": "hunter22"}
    )
    assert good.status_code == 200
    assert good.json()["role"] == "developer"


async def test_mint_with_tenant_key(client):
    created = (
        await client.post("/admin/api/keys", json={"name": "parent", "quota_per_minute": 30})
    ).json()
    minted = await client.post(
        "/dev/api/mint-key", json={"quota_per_minute": 999},
        headers={"X-API-Key": created["key"]},
    )
    assert minted.status_code == 200
    body = minted.json()
    assert body["quota_per_minute"] == 30  # capped by parent quota
    pred = await client.post(
        "/predict", json=PAYLOAD, headers={"X-API-Key": body["api_key"]}
    )
    assert pred.status_code == 200


async def test_admin_username_password_login(artifacts_dir):
    settings = Settings(
        model_artifacts_dir=artifacts_dir,
        redis_url="",
        postgres_dsn="",
        activate_api_key="admin-secret-key",
        admin_username="admin",
        admin_password="",
    )
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as c:
            # Username + activate-key-as-password works and sets the cookie.
            ok = await c.post(
                "/admin/api/login",
                json={"username": "admin", "password": "admin-secret-key"},
            )
            assert ok.status_code == 200
            assert (await c.get("/admin/api/overview")).status_code == 200
            # Wrong username rejected.
            bad = await c.post(
                "/admin/api/login",
                json={"username": "nobody", "password": "admin-secret-key"},
            )
            assert bad.status_code == 401
            # Dev login issues a bearer token; admin role is rejected by /dev.
            dev_login = await c.post(
                "/dev/api/login",
                json={"username": "admin", "password": "admin-secret-key"},
            )
            assert dev_login.status_code == 200
            assert dev_login.json()["role"] == "admin"
            bearer = {"Authorization": f"Bearer {dev_login.json()['token']}"}
            assert (await c.get("/dev/api/me", headers=bearer)).status_code == 403
