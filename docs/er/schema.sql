-- Project Nebula — PostgreSQL schema (current scope)
CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    version TEXT UNIQUE NOT NULL,
    artifact_path TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    accuracy FLOAT,
    dataset_name TEXT,
    dataset_hash TEXT,
    git_sha TEXT,
    params_json JSONB,
    metrics_json JSONB,
    stage TEXT NOT NULL DEFAULT 'production',
    created_by TEXT,
    activated_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    model_version_id INT NOT NULL REFERENCES model_versions(id),
    input_json JSONB NOT NULL,
    output_json JSONB NOT NULL,
    latency_ms FLOAT NOT NULL,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    actual_label TEXT,
    feedback_at TIMESTAMPTZ,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_predictions_version_time
    ON predictions (model_version_id, created_at);
-- Exactly one active version at a time (constant-expression partial unique index).
CREATE UNIQUE INDEX IF NOT EXISTS idx_model_versions_single_active
    ON model_versions ((1)) WHERE is_active;

CREATE TABLE IF NOT EXISTS deployments (
    id SERIAL PRIMARY KEY,
    image_tag TEXT NOT NULL,
    git_sha CHAR(40) NOT NULL,
    status TEXT NOT NULL,
    model_version_id INT REFERENCES model_versions(id),
    deployed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Multi-tenant access: only the sha256 of a key is stored.
CREATE TABLE IF NOT EXISTS api_keys (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    key_hash CHAR(64) UNIQUE NOT NULL,
    quota_per_minute INT NOT NULL DEFAULT 60,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ
);
