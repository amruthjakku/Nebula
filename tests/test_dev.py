"""Developer dashboard: per-key auth, scoping, quota, usage, and quality."""

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app

PAYLOAD = {"features": [5.1, 3.5, 1.4, 0.2]}


async def test_dev_page_served(client):
    resp = await client.get("/dev")
    assert resp.status_code == 200
    assert "Nebula Developer" in resp.text
    assert "/dev/api/me" in resp.text
    # Dashboard sign-in is username/password only — no pasted API key friction.
    assert "Sign in with your API key" not in resp.text
    assert "Create account" in resp.text
    assert "/dev/api/register" in resp.text
    assert "formatValidation" in resp.text  # friendly 422 messages, not raw JSON
    assert "Unexpected HTML response" in resp.text  # never dump proxy login HTML


async def test_dev_requires_key(client):
    assert (await client.get("/dev/api/me")).status_code == 401
    assert (await client.get("/dev/api/predictions")).status_code == 401
    assert (await client.get("/dev/api/usage")).status_code == 401
    assert (await client.get("/dev/api/quality")).status_code == 401


async def test_dev_scopes_predictions_and_quota_to_caller(client):
    key_a = (
        await client.post(
            "/admin/api/keys", json={"name": "team-a", "quota_per_minute": 60}
        )
    ).json()
    key_b = (
        await client.post(
            "/admin/api/keys", json={"name": "team-b", "quota_per_minute": 60}
        )
    ).json()
    headers_a = {"X-API-Key": key_a["key"]}
    headers_b = {"X-API-Key": key_b["key"]}

    for _ in range(2):
        assert (
            await client.post("/predict", json=PAYLOAD, headers=headers_a)
        ).status_code == 200
    assert (
        await client.post("/predict", json=PAYLOAD, headers=headers_b)
    ).status_code == 200

    me = (await client.get("/dev/api/me", headers=headers_a)).json()
    assert me["key"]["name"] == "team-a"
    assert me["usage"]["total_predictions"] == 2
    assert me["usage"]["predictions_24h"] == 2
    assert me["usage"]["used_this_minute"] == 2
    assert me["usage"]["remaining_this_minute"] == 58
    assert me["active_version"] == "v2"

    mine = (await client.get("/dev/api/predictions", headers=headers_a)).json()
    assert mine["count"] == 2
    assert all(p["model_version"] == "v2" for p in mine["predictions"])

    theirs = (await client.get("/dev/api/me", headers=headers_b)).json()
    assert theirs["usage"]["total_predictions"] == 1

    # Reading the dashboard must not masquerade as prediction traffic.
    listed = (await client.get("/admin/api/keys")).json()["keys"]
    team_a = next(k for k in listed if k["name"] == "team-a")
    assert team_a["predictions_24h"] == 2


async def test_dev_label_feedback_counts_for_the_key(client):
    created = (
        await client.post("/admin/api/keys", json={"name": "team-a", "quota_per_minute": 60})
    ).json()
    headers = {"X-API-Key": created["key"]}
    predicted = (await client.post("/predict", json=PAYLOAD, headers=headers)).json()
    await client.post(
        "/feedback",
        json={"prediction_id": predicted["prediction_id"], "actual_label": predicted["label"]},
        headers=headers,
    )

    quality = (await client.get("/dev/api/quality", headers=headers)).json()
    assert quality["yours"]["labeled"] == 1
    assert quality["yours"]["correct"] == 1
    assert quality["yours"]["accuracy"] == 1.0


async def test_dev_usage_buckets_and_quality_shape(client):
    created = (await client.post("/admin/api/keys", json={"name": "team-a"})).json()
    headers = {"X-API-Key": created["key"]}
    await client.post("/predict", json=PAYLOAD, headers=headers)

    usage = (await client.get("/dev/api/usage?hours=24", headers=headers)).json()
    assert usage["hours"] == 24
    assert len(usage["buckets"]) == 24
    assert usage["total"] == 1
    assert sum(b["count"] for b in usage["buckets"]) == 1

    quality = (await client.get("/dev/api/quality", headers=headers)).json()
    assert quality["active_version"] == "v2"
    assert "accuracy" in quality
    assert "drift_score" in quality
    assert quality["thresholds"]["accuracy"] > 0
    assert quality["alerts"]["any"] in (True, False)


async def test_dev_rejects_admin_key(artifacts_dir):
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
            resp = await client.get(
                "/dev/api/me", headers={"X-API-Key": "admin-key"}
            )
            assert resp.status_code == 403
