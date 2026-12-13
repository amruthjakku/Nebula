"""PostgreSQL prediction logger (asyncpg).

Schema mirrors ``docs/er/schema.sql``. Tables are created idempotently on
startup and model versions are upserted so raw SQL stays the contract. When
PostgreSQL is unconfigured/unreachable a no-op logger keeps serving intact
locally — every prediction is still returned to the caller.
"""

import logging
from dataclasses import dataclass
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
-- Exactly one active version at a time.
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

    async def log(self, row: PredictionLogRow) -> None: ...
    async def ping(self) -> bool: ...
    async def close(self) -> None: ...


class NoopLogger:
    backend = "noop"

    def __init__(self):
        self.rows: list[PredictionLogRow] = []  # kept for tests/debugging

    async def log(self, row: PredictionLogRow) -> None:
        self.rows.append(row)

    async def recent(self, limit: int = 20) -> list[dict]:
        return [
            {
                "model_version": r.model_version,
                "input_features": r.input_features,
                "output_label": r.output_label,
                "confidence": r.confidence,
                "latency_ms": r.latency_ms,
                "cache_hit": r.cache_hit,
            }
            for r in reversed(self.rows[-limit:])
        ]

    async def stats(self) -> dict:
        if not self.rows:
            return {"total": 0, "cache_hits": 0, "avg_latency_ms": 0.0}
        return {
            "total": len(self.rows),
            "cache_hits": sum(1 for r in self.rows if r.cache_hit),
            "avg_latency_ms": round(sum(r.latency_ms for r in self.rows) / len(self.rows), 3),
        }

    async def ping(self) -> bool:
        return True

    async def close(self) -> None:
        pass


class PostgresLogger:
    backend = "postgres"

    def __init__(self, pool):
        self._pool = pool

    async def _version_id(
        self, conn, version: str, artifact_path: str = "", accuracy: float | None = None
    ) -> int:
        return await conn.fetchval(
            """
            INSERT INTO model_versions (version, artifact_path, accuracy)
            VALUES ($1, $2, $3)
            ON CONFLICT (version) DO UPDATE
                SET artifact_path = EXCLUDED.artifact_path,
                    accuracy = COALESCE(EXCLUDED.accuracy, model_versions.accuracy)
            RETURNING id
            """,
            version,
            artifact_path,
            accuracy,
        )

    async def sync_versions(self, versions) -> None:
        """Upsert registry versions and enforce the single active flag."""
        async with self._pool.acquire() as conn:
            for v in versions:
                vid = await self._version_id(conn, v.version, v.artifact_path, v.accuracy)
                if v.is_active:
                    # Deactivate others first so the single-active unique
                    # index never sees two active rows mid-update.
                    await conn.execute(
                        "UPDATE model_versions SET is_active = FALSE "
                        "WHERE is_active AND id <> $1",
                        vid,
                    )
                    await conn.execute(
                        "UPDATE model_versions SET is_active = TRUE WHERE id = $1", vid
                    )

    async def log(self, row: PredictionLogRow) -> None:
        try:
            async with self._pool.acquire() as conn:
                vid = await self._version_id(conn, row.model_version)
                await conn.execute(
                    """
                    INSERT INTO predictions
                        (model_version_id, input_json, output_json, latency_ms, cache_hit)
                    VALUES ($1, $2::jsonb, $3::jsonb, $4, $5)
                    """,
                    vid,
                    '{"features": [' + ", ".join(repr(f) for f in row.input_features) + "]}",
                    '{"label": "' + row.output_label.replace('"', "'") + '", "confidence": '
                    + repr(row.confidence) + "}",
                    row.latency_ms,
                    row.cache_hit,
                )
        except Exception:
            logger.warning("PostgreSQL prediction log failed", exc_info=True)

    async def recent(self, limit: int = 20) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT mv.version AS model_version, p.input_json, p.output_json,
                       p.latency_ms, p.cache_hit, p.created_at
                FROM predictions p JOIN model_versions mv ON mv.id = p.model_version_id
                ORDER BY p.created_at DESC, p.id DESC LIMIT $1
                """,
                limit,
            )
        return [
            {
                "model_version": r["model_version"],
                "input": r["input_json"],
                "output": r["output_json"],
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
                       COALESCE(avg(latency_ms), 0) AS avg_latency_ms
                FROM predictions
                """
            )
        return {
            "total": int(row["total"]),
            "cache_hits": int(row["cache_hits"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 3),
        }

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
