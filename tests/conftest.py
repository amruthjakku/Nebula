"""Hermetic test fixtures: temp-trained artifacts, in-memory cache, no-op DB."""

import pytest
from httpx import ASGITransport, AsyncClient

from app.core.config import Settings
from app.main import create_app
from model.train import train_all


@pytest.fixture(scope="session")
def artifacts_dir(tmp_path_factory) -> str:
    path = tmp_path_factory.mktemp("artifacts")
    train_all(path)
    # Tests exercise serving/rollback semantics, not the promotion gate; pin the
    # iris smoke model to v2 so they do not depend on split-noise accuracy.
    (path / "active.txt").write_text("v2", encoding="utf-8")
    return str(path)


@pytest.fixture
def settings(artifacts_dir: str) -> Settings:
    return Settings(
        model_artifacts_dir=artifacts_dir,
        redis_url="",
        postgres_dsn="",
        cache_ttl_seconds=3600,
    )


@pytest.fixture
async def client(settings: Settings):
    app = create_app(settings)
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            yield client
