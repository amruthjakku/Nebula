"""Feedback-driven retraining: gated promotion and no-op cases."""

import shutil

from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from app.services.logger import NoopLogger, PredictionLogRow
from app.services.retrain import retrain


def _settings(artifacts_dir: str, **overrides) -> Settings:
    values = {
        "model_artifacts_dir": artifacts_dir,
        "redis_url": "",
        "postgres_dsn": "",
        "retrain_dataset_path": "",
        "retrain_min_labels": 20,
    }
    values.update(overrides)
    return Settings(**values)


async def _seed_feedback(client, rows: int = 24) -> None:
    for index in range(rows):
        cpu = round(0.1 + 0.8 * index / (rows - 1), 4)
        response = await client.post("/predict", json={"features": [cpu, 0.2, 0.3, 0.4]})
        assert response.status_code == 200
        prediction_id = response.json()["prediction_id"]
        label = "high" if cpu > 0.5 else "low"
        feedback = await client.post(
            "/feedback", json={"prediction_id": prediction_id, "actual_label": label}
        )
        assert feedback.status_code == 200


async def test_retrain_promotes_only_on_improvement(artifacts_dir, tmp_path):
    local = tmp_path / "artifacts"
    shutil.copytree(artifacts_dir, local)
    app = create_app(_settings(str(local)))
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await _seed_feedback(client)
            report = await client.post("/admin/api/retrain")
            assert report.status_code == 200
            body = report.json()
            assert body["trained"] is True
            assert body["promoted"] is True
            assert body["candidate_accuracy"] >= body["active_accuracy"]
            assert body["active_version"] == body["candidate_version"]

            # Promoted candidate now serves traffic.
            served = await client.post("/predict", json={"features": [0.9, 0.2, 0.2, 0.3]})
            assert served.json()["model_version"] == body["candidate_version"]

            history = await client.get("/admin/api/retrain/history")
            assert history.json()["count"] == 1
            assert history.json()["runs"][0]["promoted"] is True


class _VersionAwareStore(NoopLogger):
    """Mirror PostgreSQL: activating an unregistered version fails."""

    def __init__(self):
        super().__init__()
        self.known: set[str] = {"v1", "v2"}

    async def sync_versions(self, versions) -> None:
        self.known.update(v.version for v in versions)
        await super().sync_versions(versions)

    async def set_active_version(self, version: str) -> str | None:
        if version not in self.known:
            raise ValueError(f"Unknown model version: {version!r}")
        return await super().set_active_version(version)


async def test_retrain_registers_candidate_before_activating(artifacts_dir, tmp_path):
    local = tmp_path / "artifacts"
    shutil.copytree(artifacts_dir, local)
    app = create_app(_settings(str(local)))
    async with app.router.lifespan_context(app):
        store = _VersionAwareStore()
        for index in range(24):
            cpu = round(0.1 + 0.8 * index / 23, 4)
            prediction_id = await store.log(
                PredictionLogRow(
                    model_version="v2",
                    input_features=[cpu, 0.2, 0.3, 0.4],
                    output_label="low",
                    confidence=0.9,
                    latency_ms=1.0,
                    cache_hit=False,
                )
            )
            await store.feedback(prediction_id, "high" if cpu > 0.5 else "low")
        app.state.prediction_logger = store

        report = await retrain(app, reason="test", force=True)
        assert report["promoted"] is True
        assert await store.active_version() == report["candidate_version"]


async def test_retrain_skips_without_enough_feedback(artifacts_dir, tmp_path):
    local = tmp_path / "artifacts"
    shutil.copytree(artifacts_dir, local)
    app = create_app(_settings(str(local), retrain_min_labels=100))
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            await _seed_feedback(client, rows=6)
            body = (await client.post("/admin/api/retrain")).json()
            assert body["trained"] is False
            assert body["promoted"] is False
            assert "need 100" in body["reason"]
