"""PostgreSQL-backed state for the platform.

Stores, in one place:
  * model versions with lineage (dataset hash, params, metrics, stage)
  * the authoritative active-version pointer (shared across replicas)
  * prediction audit log + ground-truth feedback
  * API keys for multi-tenant access

When PostgreSQL is unconfigured/unreachable an in-memory implementation keeps
serving and tests hermetic, mirroring the same contract.
"""

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

logger = logging.getLogger(__name__)

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS model_versions (
    id SERIAL PRIMARY KEY,
    version TEXT UNIQUE NOT NULL,
    artifact_path TEXT NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT FALSE,
    accuracy FLOAT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    model_version_id INT NOT NULL REFERENCES model_versions(id),
    input_json JSONB NOT NULL,
    output_json JSONB NOT NULL,
    latency_ms FLOAT NOT NULL,
    cache_hit BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_predictions_version_time
    ON predictions (model_version_id, created_at);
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
CREATE TABLE IF NOT EXISTS api_keys (
    id SERIAL PRIMARY KEY,
    name TEXT NOT NULL,
    key_hash CHAR(64) UNIQUE NOT NULL,
    quota_per_minute INT NOT NULL DEFAULT 60,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ
);
-- Lineage + lifecycle columns (idempotent for existing databases).
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS dataset_name TEXT;
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS dataset_hash TEXT;
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS git_sha TEXT;
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS params_json JSONB;
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS metrics_json JSONB;
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS stage TEXT NOT NULL DEFAULT 'production';
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS created_by TEXT;
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS activated_at TIMESTAMPTZ;
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS actual_label TEXT;
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS feedback_at TIMESTAMPTZ;
"""


@dataclass
class PredictionLogRow:
    model_version: str
    input_features: list[float]
    output_label: str
    confidence: float
    latency_ms: float
    cache_hit: bool


class PredictionLogger(Protocol):
    backend: str

    async def log(self, row: PredictionLogRow) -> int | None: ...
    async def feedback(self, prediction_id: int, actual_label: str) -> dict | None: ...
    async def quality(self) -> dict: ...
    async def recent_inputs(
        self, limit: int = 200, version: str | None = None
    ) -> list[list[float]]: ...
    async def active_version(self) -> str | None: ...
    async def set_active_version(self, version: str) -> str | None: ...
    async def sync_versions(self, versions) -> None: ...
    async def create_api_key(self, name: str, key_hash: str, quota: int) -> dict: ...
    async def list_api_keys(self) -> list[dict]: ...
    async def revoke_api_key(self, key_id: int) -> bool: ...
    async def validate_api_key(self, key_hash: str) -> dict | None: ...
    async def any_api_keys(self) -> bool: ...
    async def ping(self) -> bool: ...
    async def close(self) -> None: ...


def _json_value(value):
    """asyncpg returns json/jsonb as text unless a codec is registered."""
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return None
    return value


def _as_float_list(value) -> list[float]:
    value = _json_value(value)
    if isinstance(value, dict):
        value = value.get("features", [])
    return [float(v) for v in (value or [])]


class NoopLogger:
    """In-memory implementation used in dev/tests and when PostgreSQL is down."""

    backend = "noop"

    def __init__(self):
        self.rows: list[PredictionLogRow] = []
        self._ids: list[int] = []
        self._actual: dict[int, str] = {}
        self._next_id = 1
        self._active: str | None = None
        self._keys: dict[int, dict] = {}
        self._next_key_id = 1

    async def log(self, row: PredictionLogRow) -> int:
        prediction_id = self._next_id
        self._next_id += 1
        self.rows.append(row)
        self._ids.append(prediction_id)
        return prediction_id

    async def feedback(self, prediction_id: int, actual_label: str) -> dict | None:
        if prediction_id not in self._ids:
            return None
        self._actual[prediction_id] = actual_label
        row = self.rows[self._ids.index(prediction_id)]
        return {
            "id": prediction_id,
            "model_version": row.model_version,
            "predicted_label": row.output_label,
            "actual_label": actual_label,
            "correct": row.output_label == actual_label,
        }

    async def quality(self) -> dict:
        total = len(self.rows)
        labeled = len(self._actual)
        correct = sum(
            1
            for pid, actual in self._actual.items()
            if self.rows[self._ids.index(pid)].output_label == actual
        )
        by_version: dict[str, dict] = {}
        if total:
            confidences = [r.confidence for r in self.rows]
            avg_conf = sum(confidences) / len(confidences)
        else:
            avg_conf = 0.0
        for pid, actual in self._actual.items():
            row = self.rows[self._ids.index(pid)]
            bucket = by_version.setdefault(row.model_version, {"labeled": 0, "correct": 0})
            bucket["labeled"] += 1
            bucket["correct"] += int(row.output_label == actual)
        for bucket in by_version.values():
            bucket["accuracy"] = (
                round(bucket["correct"] / bucket["labeled"], 4) if bucket["labeled"] else 0.0
            )
        return {
            "total_predictions": total,
            "labeled": labeled,
            "correct": correct,
            "accuracy": round(correct / labeled, 4) if labeled else None,
            "avg_confidence": round(avg_conf, 4),
            "by_version": by_version,
        }

    async def recent_inputs(
        self, limit: int = 200, version: str | None = None
    ) -> list[list[float]]:
        rows = [r for r in self.rows if version is None or r.model_version == version]
        return [r.input_features for r in rows[-limit:]]

    async def active_version(self) -> str | None:
        return self._active

    async def set_active_version(self, version: str) -> str | None:
        previous = self._active
        self._active = version
        return previous

    async def sync_versions(self, versions) -> None:
        for v in versions:
            if v.is_active and self._active is None:
                self._active = v.version

    async def recent(self, limit: int = 20) -> list[dict]:
        out = []
        for pid, r in list(zip(self._ids, self.rows, strict=True))[-limit:][::-1]:
            out.append(
                {
                    "id": pid,
                    "model_version": r.model_version,
                    "input": {"features": r.input_features},
                    "output": {"label": r.output_label, "confidence": r.confidence},
                    "actual_label": self._actual.get(pid),
                    "latency_ms": r.latency_ms,
                    "cache_hit": r.cache_hit,
                    "created_at": datetime.now(UTC).isoformat(),
                }
            )
        return out

    async def stats(self) -> dict:
        if not self.rows:
            return {"total": 0, "cache_hits": 0, "avg_latency_ms": 0.0, "labeled": 0}
        return {
            "total": len(self.rows),
            "cache_hits": sum(1 for r in self.rows if r.cache_hit),
            "labeled": len(self._actual),
            "avg_latency_ms": round(sum(r.latency_ms for r in self.rows) / len(self.rows), 3),
        }

    # -- api keys -------------------------------------------------------
    async def create_api_key(self, name: str, key_hash: str, quota: int) -> dict:
        key_id = self._next_key_id
        self._next_key_id += 1
        self._keys[key_id] = {
            "id": key_id,
            "name": name,
            "key_hash": key_hash,
            "quota_per_minute": quota,
            "is_active": True,
            "created_at": datetime.now(UTC).isoformat(),
            "last_used_at": None,
        }
        return {k: v for k, v in self._keys[key_id].items() if k != "key_hash"}

    async def list_api_keys(self) -> list[dict]:
        return [{k: v for k, v in row.items() if k != "key_hash"} for row in self._keys.values()]

    async def revoke_api_key(self, key_id: int) -> bool:
        row = self._keys.get(key_id)
        if row is None:
            return False
        row["is_active"] = False
        return True

    async def validate_api_key(self, key_hash: str) -> dict | None:
        for row in self._keys.values():
            if row["key_hash"] == key_hash and row["is_active"]:
                row["last_used_at"] = datetime.now(UTC).isoformat()
                return {k: v for k, v in row.items() if k != "key_hash"}
        return None

    async def any_api_keys(self) -> bool:
        return any(row["is_active"] for row in self._keys.values())

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        pass


class PostgresLogger:
    backend = "postgres"

    def __init__(self, pool):
        self._pool = pool

    async def _version_id(self, conn, v) -> int:
        params = getattr(v, "params", None)
        metrics = {"accuracy": getattr(v, "accuracy", None)}
        return await conn.fetchval(
            """
            INSERT INTO model_versions
                (version, artifact_path, accuracy, dataset_name, dataset_hash,
                 git_sha, params_json, metrics_json)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb)
            ON CONFLICT (version) DO UPDATE SET
                artifact_path = EXCLUDED.artifact_path,
                accuracy = COALESCE(EXCLUDED.accuracy, model_versions.accuracy),
                dataset_name = COALESCE(EXCLUDED.dataset_name, model_versions.dataset_name),
                dataset_hash = COALESCE(EXCLUDED.dataset_hash, model_versions.dataset_hash),
                git_sha = COALESCE(EXCLUDED.git_sha, model_versions.git_sha),
                params_json = COALESCE(EXCLUDED.params_json, model_versions.params_json),
                metrics_json = COALESCE(EXCLUDED.metrics_json, model_versions.metrics_json)
            RETURNING id
            """,
            v.version,
            getattr(v, "artifact_path", ""),
            getattr(v, "accuracy", None),
            getattr(v, "dataset_name", None),
            getattr(v, "dataset_hash", None),
            getattr(v, "git_sha", None),
            json.dumps(params) if params is not None else None,
            json.dumps(metrics),
        )

    async def sync_versions(self, versions) -> None:
        async with self._pool.acquire() as conn:
            ids: dict[str, int] = {}
            for v in versions:
                ids[v.version] = await self._version_id(conn, v)
            current = await conn.fetchval(
                "SELECT version FROM model_versions WHERE is_active LIMIT 1"
            )
            if current in ids:
                return
            desired = next((v.version for v in versions if v.is_active), None)
            if desired is None and ids:
                desired = sorted(ids)[-1]
            if desired is not None:
                await conn.execute("UPDATE model_versions SET is_active = FALSE WHERE is_active")
                await conn.execute(
                    "UPDATE model_versions SET is_active = TRUE, activated_at = now() "
                    "WHERE version = $1",
                    desired,
                )

    async def active_version(self) -> str | None:
        async with self._pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT version FROM model_versions WHERE is_active LIMIT 1"
            )

    async def set_active_version(self, version: str) -> str | None:
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                previous = await conn.fetchval(
                    "SELECT version FROM model_versions WHERE is_active LIMIT 1"
                )
                await conn.execute(
                    "UPDATE model_versions SET is_active = FALSE WHERE is_active AND version <> $1",
                    version,
                )
                updated = await conn.execute(
                    "UPDATE model_versions SET is_active = TRUE, activated_at = now() "
                    "WHERE version = $1",
                    version,
                )
                if updated.endswith("0"):
                    raise ValueError(f"Unknown model version: {version!r}")
                return previous

    async def log(self, row: PredictionLogRow) -> int | None:
        try:
            async with self._pool.acquire() as conn:
                vid = await conn.fetchval(
                    "SELECT id FROM model_versions WHERE version = $1", row.model_version
                )
                if vid is None:
                    placeholder = type(
                        "V", (), {"version": row.model_version, "artifact_path": "",
                                  "accuracy": None, "params": None,
                                  "dataset_name": None, "dataset_hash": None, "git_sha": None}
                    )()
                    vid = await self._version_id(conn, placeholder)
                return await conn.fetchval(
                    """
                    INSERT INTO predictions
                        (model_version_id, input_json, output_json, latency_ms, cache_hit)
                    VALUES ($1, $2::jsonb, $3::jsonb, $4, $5)
                    RETURNING id
                    """,
                    vid,
                    json.dumps({"features": row.input_features}),
                    json.dumps({"label": row.output_label, "confidence": row.confidence}),
                    row.latency_ms,
                    row.cache_hit,
                )
        except Exception:
            logger.warning("PostgreSQL prediction log failed", exc_info=True)
            return None

    async def feedback(self, prediction_id: int, actual_label: str) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE predictions SET actual_label = $2, feedback_at = now()
                WHERE id = $1
                RETURNING id, output_json, actual_label, model_version_id
                """,
                prediction_id,
                actual_label,
            )
            if row is None:
                return None
            version = await conn.fetchval(
                "SELECT version FROM model_versions WHERE id = $1", row["model_version_id"]
            )
        predicted = (_json_value(row["output_json"]) or {}).get("label")
        return {
            "id": row["id"],
            "model_version": version,
            "predicted_label": predicted,
            "actual_label": row["actual_label"],
            "correct": predicted == row["actual_label"],
        }

    async def quality(self) -> dict:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT count(*) AS total,
                       count(actual_label) AS labeled,
                       count(*) FILTER (
                           WHERE actual_label IS NOT NULL
                             AND actual_label = output_json->>'label'
                       ) AS correct,
                       COALESCE(avg((output_json->>'confidence')::float), 0) AS avg_confidence
                FROM predictions
                """
            )
            by_version = await conn.fetch(
                """
                SELECT mv.version,
                       count(*) FILTER (WHERE p.actual_label IS NOT NULL) AS labeled,
                       count(*) FILTER (
                           WHERE p.actual_label IS NOT NULL
                             AND p.actual_label = p.output_json->>'label'
                       ) AS correct
                FROM predictions p JOIN model_versions mv ON mv.id = p.model_version_id
                GROUP BY mv.version ORDER BY mv.version
                """
            )
        labeled = int(row["labeled"])
        return {
            "total_predictions": int(row["total"]),
            "labeled": labeled,
            "correct": int(row["correct"]),
            "accuracy": round(int(row["correct"]) / labeled, 4) if labeled else None,
            "avg_confidence": round(float(row["avg_confidence"]), 4),
            "by_version": {
                r["version"]: {
                    "labeled": int(r["labeled"]),
                    "correct": int(r["correct"]),
                    "accuracy": round(int(r["correct"]) / int(r["labeled"]), 4)
                    if r["labeled"]
                    else 0.0,
                }
                for r in by_version
            },
        }

    async def recent_inputs(
        self, limit: int = 200, version: str | None = None
    ) -> list[list[float]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT p.input_json FROM predictions p
                JOIN model_versions mv ON mv.id = p.model_version_id
                WHERE $2::text IS NULL OR mv.version = $2
                ORDER BY p.id DESC LIMIT $1
                """,
                limit,
                version,
            )
        return [_as_float_list(r["input_json"]) for r in rows]

    async def recent(self, limit: int = 20) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT p.id, mv.version AS model_version, p.input_json, p.output_json,
                       p.actual_label, p.latency_ms, p.cache_hit, p.created_at
                FROM predictions p JOIN model_versions mv ON mv.id = p.model_version_id
                ORDER BY p.created_at DESC, p.id DESC LIMIT $1
                """,
                limit,
            )
        return [
            {
                "id": r["id"],
                "model_version": r["model_version"],
                "input": _json_value(r["input_json"]),
                "output": _json_value(r["output_json"]),
                "actual_label": r["actual_label"],
                "latency_ms": r["latency_ms"],
                "cache_hit": r["cache_hit"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]

    async def stats(self) -> dict:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT count(*) AS total,
                       count(*) FILTER (WHERE cache_hit) AS cache_hits,
                       count(actual_label) AS labeled,
                       COALESCE(avg(latency_ms), 0) AS avg_latency_ms
                FROM predictions
                """
            )
        return {
            "total": int(row["total"]),
            "cache_hits": int(row["cache_hits"]),
            "labeled": int(row["labeled"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 3),
        }

    async def create_api_key(self, name: str, key_hash: str, quota: int) -> dict:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO api_keys (name, key_hash, quota_per_minute)
                VALUES ($1, $2, $3)
                RETURNING id, name, quota_per_minute, is_active, created_at
                """,
                name,
                key_hash,
                quota,
            )
        return dict(row)

    async def list_api_keys(self) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, name, quota_per_minute, is_active, created_at, last_used_at
                FROM api_keys ORDER BY id
                """
            )
        return [dict(r) for r in rows]

    async def revoke_api_key(self, key_id: int) -> bool:
        async with self._pool.acquire() as conn:
            result = await conn.execute(
                "UPDATE api_keys SET is_active = FALSE WHERE id = $1", key_id
            )
        return not result.endswith("0")

    async def validate_api_key(self, key_hash: str) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE api_keys SET last_used_at = now()
                WHERE key_hash = $1 AND is_active
                RETURNING id, name, quota_per_minute, is_active
                """,
                key_hash,
            )
        return dict(row) if row else None

    async def any_api_keys(self) -> bool:
        async with self._pool.acquire() as conn:
            return bool(
                await conn.fetchval("SELECT EXISTS (SELECT 1 FROM api_keys WHERE is_active)")
            )

    async def ping(self) -> bool:
        try:
            async with self._pool.acquire() as conn:
                return bool(await conn.fetchval("SELECT 1"))
        except Exception:
            return False

    async def close(self) -> None:
        await self._pool.close()


async def create_logger(settings) -> PredictionLogger:
    if settings.postgres_dsn:
        try:
            import asyncpg

            pool = await asyncpg.create_pool(settings.postgres_dsn, min_size=1, max_size=5)
            async with pool.acquire() as conn:
                await conn.execute(SCHEMA_DDL)
            logger.info("Prediction logger backend: PostgreSQL")
            return PostgresLogger(pool)
        except Exception:
            logger.warning(
                "PostgreSQL unreachable; prediction logging disabled (no-op)",
                exc_info=True,
            )
    logger.info("Prediction logger backend: no-op")
    return NoopLogger()
