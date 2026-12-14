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

    # Mirror model bundles into PostgreSQL (model_artifacts BYTEA). Disabled
    # where large binary writes destabilize the database: free Render Postgres
    # restarts under the artifact write, so production runs with it off and
    # artifacts stay on the (ephemeral) container disk.
    artifact_backup_enabled: bool = True

    # If set, admin endpoints and POST /models/activate require X-API-Key.
    activate_api_key: str = ""
    # When true, prediction endpoints require a registered API key even if
    # none exist yet (production hardening)."
    require_api_key: bool = False

    # Model-quality thresholds used for alert gauges and the admin dashboard.
    quality_accuracy_threshold: float = 0.85
    quality_drift_threshold: float = 3.0
    quality_min_feedback: int = 20

    # Outbound alerting: JSON POST on accuracy/drift breaches (Slack-compatible).
    alert_webhook_url: str = ""
    alert_cooldown_seconds: int = 900

    # Automated retraining: labelled-prediction driven, promotion-gated.
    retrain_dataset_path: str = "data/datacenter_workload_300s.csv"
    retrain_interval_seconds: int = 0  # 0 disables the background loop
    retrain_min_labels: int = 10

    # Advisory scaling recommendation computed from predicted CPU utilization.
    target_cpu_utilization: float = 0.70

    # Canary releases: share of traffic sent to the candidate version.
    canary_min_feedback: int = 5

    # Admin dashboard session lifetime (seconds).
    admin_session_ttl_seconds: int = 43200

    # Simple username/password accounts. The admin account comes from env
    # (legacy fallback: ADMIN_PASSWORD unset -> the activate key is the
    # password, username defaults to "admin"). Developer accounts live in the
    # `users` table and can self-register + mint low-quota API keys from /dev.
    admin_username: str = "admin"
    admin_password: str = ""
    auth_secret: str = ""  # HMAC secret for account tokens; falls back to activate_api_key
    auth_token_ttl_seconds: int = 86400
    selfserve_enabled: bool = True
    selfserve_quota_per_minute: int = 60
    selfserve_daily_cap_per_ip: int = 5  # minted keys per IP per day
    selfserve_daily_cap_per_user: int = 10  # minted keys per account/key per day
    register_daily_cap_per_ip: int = 20

    @property
    def signing_secret(self) -> str:
        return self.auth_secret or self.activate_api_key

    # Developer-uploaded models (portal at /) and Grafana deep links.
    upload_max_bytes: int = 5_000_000
    demo_model_path: str = "model/samples/tiny_cpu_model.joblib"
    grafana_public_url: str = "http://localhost:3000/d/nebula"
    traffic_max_requests: int = 600
    traffic_max_duration_seconds: int = 120
    traffic_max_rps: int = 20


@lru_cache
def get_settings() -> Settings:
    return Settings()
