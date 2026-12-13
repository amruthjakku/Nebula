"""Application settings via pydantic-settings.

Every external dependency (Redis, PostgreSQL) is optional: when its URL/DSN
is empty or unreachable the app degrades gracefully (in-memory cache / no-op
logger) instead of failing to boot. This keeps local development and tests
hermetic while production (docker-compose / Helm) wires the real services.
"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    app_name: str = "nebula"
    environment: str = "local"
    log_level: str = "INFO"

    # Model artifacts: <dir>/<version>/model.joblib + meta.json,
    # plus an <dir>/active.txt pointer shared across replicas via PVC.
    model_artifacts_dir: str = "model/artifacts"

    # Redis cache. Empty disables Redis and falls back to in-memory.
    redis_url: str = ""
    cache_ttl_seconds: int = 3600
    cache_connect_timeout_seconds: float = 2.0

    # PostgreSQL prediction log. Empty disables logging (no-op logger).
    postgres_dsn: str = ""

    # If set, POST /models/activate requires header "X-API-Key: <value>".
    activate_api_key: str = ""


@lru_cache
def get_settings() -> Settings:
    return Settings()
