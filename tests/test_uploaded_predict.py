"""Root portal routing + uploaded-model prediction via /predict."""

import joblib
import pytest
from httpx import ASGITransport, AsyncClient
from sklearn.tree import DecisionTreeClassifier

from app.core.config import Settings
from app.main import create_app


async def test_root_serves_developer_portal(client):
    resp = await client.get("/")
    assert resp.status_code == 200
    assert "Nebula Developer" in resp.text
    admin = await client.get("/admin")
    assert admin.status_code == 200
    assert "Admin" in admin.text


@pytest.fixture
async def uploaded_client(artifacts_dir, tmp_path):
    settings = Settings(
        model_artifacts_dir=artifacts_dir, redis_url="", postgres_dsn=""
    )
    app = create_app(settings)
    model = DecisionTreeClassifier(max_depth=2)
    model.fit([[0, 0, 0, 0], [1, 1, 1, 1], [2, 2, 2, 2]], ["low", "medium", "high"])
    artifact = tmp_path / "tiny.joblib"
    joblib.dump({"model": model, "classes": ["low", "medium", "high"]}, artifact)
    async with app.router.lifespan_context(app):
        record = await app.state.prediction_logger.create_uploaded_model(
            {
                "owner_user_id": None,
                "owner_key_id": None,
                "name": "tiny-test",
                "version": "v1",
                "storage_key": "testtiny1",
                "artifact_path": str(artifact),
                "feature_count": 4,
                "classes": ["low", "medium", "high"],
                "accuracy": 1.0,
            }
        )
        assert record is not None
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client, record["id"]


async def test_predict_uploaded_model_by_id(uploaded_client):
    client, model_id = uploaded_client
    resp = await client.post(
        "/predict", json={"features": [0, 0, 0, 0], "model_id": model_id}
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["label"] == "low"
    assert body["model_id"] == model_id

    bad_len = await client.post(
        "/predict", json={"features": [1, 2], "model_id": model_id}
    )
    assert bad_len.status_code == 422

    missing = await client.post(
        "/predict", json={"features": [0, 0, 0, 0], "model_id": 999999}
    )
    assert missing.status_code == 404
