"""PostgreSQL-backed state for the platform.

Stores, in one place:
  * model versions with lineage (dataset hash, params, metrics, stage)
  * the authoritative active-version pointer (shared across replicas)
  * prediction audit log + ground-truth feedback
  * API keys for multi-tenant access

When PostgreSQL is unconfigured/unreachable an in-memory implementation keeps
serving and tests hermetic, mirroring the same contract.
"""

import asyncio
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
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
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS api_key_id INT REFERENCES api_keys(id);
ALTER TABLE predictions ADD COLUMN IF NOT EXISTS uploaded_model_id INT;
-- Traffic routing for canary releases: weight 0 means not receiving traffic.
ALTER TABLE model_versions ADD COLUMN IF NOT EXISTS traffic_weight INT NOT NULL DEFAULT 0;
-- Artifact backup: the container filesystem is ephemeral, PostgreSQL is not.
CREATE TABLE IF NOT EXISTS model_artifacts (
    version TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    sha256 CHAR(64) NOT NULL,
    content BYTEA NOT NULL,
    meta_json JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS users (
    id SERIAL PRIMARY KEY,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'developer',
    api_key_id INT REFERENCES api_keys(id),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS uploaded_models (
    id SERIAL PRIMARY KEY,
    owner_user_id INT REFERENCES users(id),
    owner_key_id INT REFERENCES api_keys(id),
    name TEXT NOT NULL,
    version TEXT NOT NULL,
    storage_key TEXT UNIQUE NOT NULL,
    artifact_path TEXT NOT NULL,
    feature_count INT NOT NULL,
    classes_json JSONB,
    accuracy FLOAT,
    status TEXT NOT NULL DEFAULT 'ready',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_used_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS retrain_runs (
    id SERIAL PRIMARY KEY,
    candidate_version TEXT NOT NULL,
    base_version TEXT,
    dataset_hash TEXT,
    rows INT NOT NULL,
    accuracy FLOAT,
    active_accuracy FLOAT,
    promoted BOOLEAN NOT NULL DEFAULT FALSE,
    reason TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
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
    api_key_id: int | None = None
    uploaded_model_id: int | None = None


class PredictionLogger(Protocol):
    backend: str

    async def log(self, row: PredictionLogRow) -> int | None: ...
    async def feedback(self, prediction_id: int, actual_label: str) -> dict | None: ...
    async def quality(self) -> dict: ...
    async def recent_inputs(
        self, limit: int = 200, version: str | None = None
    ) -> list[list[float]]: ...
    async def labeled_rows(
        self, limit: int = 5000, version: str | None = None
    ) -> list[tuple[list[float], str]]: ...
    async def clear_predictions(self) -> int: ...
    async def routing(self) -> dict: ...
    async def set_canary(self, version: str, weight: int) -> dict: ...
    async def stop_canary(self) -> dict: ...
    async def save_artifact(self, version: str, filename: str, content: bytes, meta: dict,
                            sha256: str) -> None: ...
    async def load_artifact(self, version: str) -> tuple[str, bytes, dict] | None: ...
    async def artifact_versions(self) -> list[str]: ...
    async def record_retrain(self, run: dict) -> None: ...
    async def retrain_history(self, limit: int = 20) -> list[dict]: ...
    async def active_version(self) -> str | None: ...
    async def set_active_version(self, version: str) -> str | None: ...
    async def sync_versions(self, versions) -> None: ...
    async def create_api_key(self, name: str, key_hash: str, quota: int) -> dict: ...
    async def list_api_keys(self) -> list[dict]: ...
    async def revoke_api_key(self, key_id: int) -> bool: ...
    async def validate_api_key(self, key_hash: str) -> dict | None: ...
    async def lookup_api_key(self, key_hash: str) -> dict | None: ...
    async def any_api_keys(self) -> bool: ...
    async def usage_by_key(self, key_id: int) -> dict: ...
    async def recent_by_key(self, key_id: int, limit: int = 20) -> list[dict]: ...
    async def hourly_by_key(self, key_id: int, hours: int = 24) -> list[dict]: ...
    async def create_user(
        self, username: str, password_hash: str, role: str = "developer"
    ) -> dict | None: ...
    async def get_user(self, username: str) -> dict | None: ...
    async def get_api_key(self, key_id: int) -> dict | None: ...
    async def set_user_api_key(self, user_id: int, api_key_id: int) -> None: ...
    async def create_uploaded_model(self, record: dict) -> dict: ...
    async def list_uploaded_models(
        self, owner_user_id: int | None = None, owner_key_id: int | None = None
    ) -> list[dict]: ...
    async def get_uploaded_model(self, model_id: int) -> dict | None: ...
    async def touch_uploaded_model(self, model_id: int) -> None: ...
    async def user_by_api_key_id(self, key_id: int) -> dict | None: ...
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


def _uploaded_dict(row) -> dict:
    """Convert an uploaded_models row (asyncpg Record or plain dict) to JSON-safe dict."""
    out = dict(row)
    if "classes_json" in out:
        out["classes_json"] = _json_value(out["classes_json"])
    if "classes" in out and out["classes"] is None:
        out["classes"] = out.get("classes_json")
    for field in ("created_at", "last_used_at"):
        value = out.get(field)
        if value is not None and hasattr(value, "isoformat"):
            out[field] = value.isoformat()
    return out


def _as_float_list(value) -> list[float]:
    value = _json_value(value)
    if isinstance(value, dict):
        value = value.get("features", [])
    return [float(v) for v in (value or [])]


def _hour_buckets(pairs: list[tuple[datetime, int]], hours: int) -> list[dict]:
    """Zero-fill hourly totals so charts have a fixed-width series."""
    current = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    start = current - timedelta(hours=hours - 1)
    counts: dict[datetime, int] = {}
    for ts, count in pairs:
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=UTC)
        counts[ts.astimezone(UTC).replace(minute=0, second=0, microsecond=0)] = int(count)
    return [
        {
            "hour": (start + timedelta(hours=index)).isoformat(),
            "count": counts.get(start + timedelta(hours=index), 0),
        }
        for index in range(hours)
    ]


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
        self._users: dict[str, dict] = {}
        self._next_user_id = 1
        self._canary: str | None = None
        self._canary_weight = 0
        self._artifacts: dict[str, tuple[str, bytes, dict]] = {}
        self._retrains: list[dict] = []
        self._key_ids: list[int | None] = []
        self._uploaded: dict[int, dict] = {}
        self._next_uploaded_id = 1

    async def log(self, row: PredictionLogRow) -> int:
        prediction_id = self._next_id
        self._next_id += 1
        self.rows.append(row)
        self._ids.append(prediction_id)
        self._key_ids.append(row.api_key_id)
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

    async def labeled_rows(
        self, limit: int = 5000, version: str | None = None
    ) -> list[tuple[list[float], str]]:
        out: list[tuple[list[float], str]] = []
        for pid, row in zip(self._ids, self.rows, strict=True):
            actual = self._actual.get(pid)
            if actual is None or (version is not None and row.model_version != version):
                continue
            out.append((row.input_features, actual))
        return out[-limit:]

    async def clear_predictions(self) -> int:
        count = len(self.rows)
        self.rows.clear()
        self._ids.clear()
        self._actual.clear()
        self._key_ids.clear()
        return count

    async def routing(self) -> dict:
        canary = self._canary if self._canary != self._active else None
        return {
            "active": self._active,
            "canary": canary,
            "canary_weight": self._canary_weight if canary else 0,
        }

    async def set_canary(self, version: str, weight: int) -> dict:
        self._canary = version or None
        self._canary_weight = max(0, min(int(weight), 100))
        if self._canary_weight == 0:
            self._canary = None
        return await self.routing()

    async def stop_canary(self) -> dict:
        self._canary = None
        self._canary_weight = 0
        return await self.routing()

    async def save_artifact(
        self, version: str, filename: str, content: bytes, meta: dict, sha256: str
    ) -> None:
        self._artifacts[version] = (filename, content, meta)

    async def load_artifact(self, version: str) -> tuple[str, bytes, dict] | None:
        return self._artifacts.get(version)

    async def artifact_versions(self) -> list[str]:
        return list(self._artifacts)

    async def record_retrain(self, run: dict) -> None:
        self._retrains.append(dict(run))

    async def retrain_history(self, limit: int = 20) -> list[dict]:
        return self._retrains[-limit:][::-1]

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
                    "uploaded_model_id": getattr(r, "uploaded_model_id", None),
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
        out = []
        for row in self._keys.values():
            counts = [
                kid
                for kid in self._key_ids
                if kid == row["id"]
            ]
            out.append(
                {
                    **{k: v for k, v in row.items() if k != "key_hash"},
                    "predictions": len(counts),
                    "predictions_24h": len(counts),
                }
            )
        return out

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

    async def lookup_api_key(self, key_hash: str) -> dict | None:
        for row in self._keys.values():
            if row["key_hash"] == key_hash and row["is_active"]:
                return {k: v for k, v in row.items() if k != "key_hash"}
        return None

    async def any_api_keys(self) -> bool:
        return any(row["is_active"] for row in self._keys.values())

    # -- users ----------------------------------------------------------
    async def create_user(
        self, username: str, password_hash: str, role: str = "developer"
    ) -> dict | None:
        if username in self._users:
            return None
        user_id = self._next_user_id
        self._next_user_id += 1
        self._users[username] = {
            "id": user_id,
            "username": username,
            "password_hash": password_hash,
            "role": role,
            "api_key_id": None,
            "is_active": True,
            "created_at": datetime.now(UTC).isoformat(),
        }
        return dict(self._users[username])

    async def get_user(self, username: str) -> dict | None:
        row = self._users.get(username)
        return dict(row) if row and row["is_active"] else None

    async def get_api_key(self, key_id: int) -> dict | None:
        row = self._keys.get(key_id)
        if row is None or not row["is_active"]:
            return None
        return {k: v for k, v in row.items() if k != "key_hash"}

    async def set_user_api_key(self, user_id: int, api_key_id: int) -> None:
        for row in self._users.values():
            if row["id"] == user_id:
                row["api_key_id"] = api_key_id

    # -- uploaded models ----------------------------------------------------
    async def create_uploaded_model(self, record: dict) -> dict:
        model_id = self._next_uploaded_id
        self._next_uploaded_id += 1
        classes = record.get("classes_json", record.get("classes"))
        row = {
            "id": model_id,
            "owner_user_id": record.get("owner_user_id"),
            "owner_key_id": record.get("owner_key_id"),
            "name": record.get("name"),
            "version": record.get("version"),
            "storage_key": record.get("storage_key"),
            "artifact_path": str(record.get("artifact_path", "")),
            "feature_count": record.get("feature_count"),
            "classes_json": list(classes) if classes is not None else None,
            "classes": list(classes) if classes is not None else None,
            "accuracy": record.get("accuracy"),
            "status": record.get("status") or "ready",
            "created_at": datetime.now(UTC).isoformat(),
            "last_used_at": None,
        }
        self._uploaded[model_id] = row
        return dict(row)

    async def list_uploaded_models(
        self, owner_user_id: int | None = None, owner_key_id: int | None = None
    ) -> list[dict]:
        out = []
        for row in self._uploaded.values():
            if owner_user_id is None and owner_key_id is None:
                out.append(dict(row))
            elif (
                owner_user_id is not None and row.get("owner_user_id") == owner_user_id
            ) or (
                owner_key_id is not None and row.get("owner_key_id") == owner_key_id
            ):
                out.append(dict(row))
        return out

    async def get_uploaded_model(self, model_id: int) -> dict | None:
        row = self._uploaded.get(model_id)
        return dict(row) if row else None

    async def touch_uploaded_model(self, model_id: int) -> None:
        row = self._uploaded.get(model_id)
        if row is not None:
            row["last_used_at"] = datetime.now(UTC).isoformat()

    async def user_by_api_key_id(self, key_id: int) -> dict | None:
        for row in self._users.values():
            if row.get("api_key_id") == key_id and row.get("is_active", True):
                return dict(row)
        return None

    def _key_rows(self, key_id: int) -> list[tuple[int, PredictionLogRow]]:
        return [
            (pid, row)
            for pid, kid, row in zip(self._ids, self._key_ids, self.rows, strict=True)
            if kid == key_id
        ]

    async def usage_by_key(self, key_id: int) -> dict:
        pairs = self._key_rows(key_id)
        labeled = [pid for pid, _ in pairs if pid in self._actual]
        correct = sum(
            1 for pid, row in pairs if self._actual.get(pid) == row.output_label
        )
        latency = sum(row.latency_ms for _, row in pairs)
        return {
            "total_predictions": len(pairs),
            "predictions_24h": len(pairs),
            "labeled": len(labeled),
            "correct": correct,
            "accuracy": round(correct / len(labeled), 4) if labeled else None,
            "cache_hits": sum(1 for _, row in pairs if row.cache_hit),
            "avg_latency_ms": round(latency / len(pairs), 3) if pairs else 0.0,
        }

    async def recent_by_key(self, key_id: int, limit: int = 20) -> list[dict]:
        now = datetime.now(UTC).isoformat()
        return [
            {
                "id": pid,
                "model_version": row.model_version,
                "input": {"features": row.input_features},
                "output": {"label": row.output_label, "confidence": row.confidence},
                "actual_label": self._actual.get(pid),
                "latency_ms": row.latency_ms,
                "cache_hit": row.cache_hit,
                "uploaded_model_id": getattr(row, "uploaded_model_id", None),
                "created_at": now,
            }
            for pid, row in list(reversed(self._key_rows(key_id)))[:limit]
        ]

    async def hourly_by_key(self, key_id: int, hours: int = 24) -> list[dict]:
        count = len(self._key_rows(key_id))
        pairs = [(datetime.now(UTC), count)] if count else []
        return _hour_buckets(pairs, hours)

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
                 git_sha, params_json, metrics_json, created_by)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::jsonb, $9)
            ON CONFLICT (version) DO UPDATE SET
                artifact_path = EXCLUDED.artifact_path,
                accuracy = COALESCE(EXCLUDED.accuracy, model_versions.accuracy),
                dataset_name = COALESCE(EXCLUDED.dataset_name, model_versions.dataset_name),
                dataset_hash = COALESCE(EXCLUDED.dataset_hash, model_versions.dataset_hash),
                git_sha = COALESCE(EXCLUDED.git_sha, model_versions.git_sha),
                params_json = COALESCE(EXCLUDED.params_json, model_versions.params_json),
                metrics_json = COALESCE(EXCLUDED.metrics_json, model_versions.metrics_json),
                created_by = COALESCE(EXCLUDED.created_by, model_versions.created_by)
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
            getattr(v, "created_by", None),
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

    async def labeled_rows(
        self, limit: int = 5000, version: str | None = None
    ) -> list[tuple[list[float], str]]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT p.input_json, p.actual_label
                FROM predictions p JOIN model_versions mv ON mv.id = p.model_version_id
                WHERE p.actual_label IS NOT NULL
                  AND ($2::text IS NULL OR mv.version = $2)
                ORDER BY p.id DESC LIMIT $1
                """,
                limit,
                version,
            )
        return [(_as_float_list(r["input_json"]), r["actual_label"]) for r in rows]

    async def clear_predictions(self) -> int:
        async with self._pool.acquire() as conn:
            result = await conn.execute("DELETE FROM predictions")
        return int(result.split()[-1])

    async def routing(self) -> dict:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT version, is_active, traffic_weight FROM model_versions
                WHERE is_active OR traffic_weight > 0
                """
            )
        active = next((r["version"] for r in rows if r["is_active"]), None)
        canary = next(
            (
                r
                for r in rows
                if not r["is_active"] and r["traffic_weight"] > 0 and r["version"] != active
            ),
            None,
        )
        return {
            "active": active,
            "canary": canary["version"] if canary else None,
            "canary_weight": int(canary["traffic_weight"]) if canary else 0,
        }

    async def set_canary(self, version: str, weight: int) -> dict:
        weight = max(0, min(int(weight), 100))
        async with self._pool.acquire() as conn:
            async with conn.transaction():
                exists = await conn.fetchval(
                    "SELECT 1 FROM model_versions WHERE version = $1", version
                )
                if not exists:
                    raise ValueError(f"Unknown model version: {version!r}")
                current = await conn.fetchval(
                    "SELECT version FROM model_versions WHERE is_active LIMIT 1"
                )
                if version == current:
                    raise ValueError("Cannot canary the active version")
                await conn.execute(
                    "UPDATE model_versions SET traffic_weight = 0 WHERE traffic_weight > 0"
                )
                if weight > 0:
                    await conn.execute(
                        "UPDATE model_versions SET traffic_weight = $2 WHERE version = $1",
                        version,
                        weight,
                    )
        return await self.routing()

    async def stop_canary(self) -> dict:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE model_versions SET traffic_weight = 0 WHERE traffic_weight > 0"
            )
        return await self.routing()

    async def save_artifact(
        self, version: str, filename: str, content: bytes, meta: dict, sha256: str
    ) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO model_artifacts (version, filename, sha256, content, meta_json)
                VALUES ($1, $2, $3, $4, $5::jsonb)
                ON CONFLICT (version) DO UPDATE SET
                    filename = EXCLUDED.filename,
                    sha256 = EXCLUDED.sha256,
                    content = EXCLUDED.content,
                    meta_json = EXCLUDED.meta_json,
                    created_at = now()
                """,
                version,
                filename,
                sha256,
                content,
                json.dumps(meta),
            )

    async def load_artifact(self, version: str) -> tuple[str, bytes, dict] | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT filename, content, meta_json FROM model_artifacts WHERE version = $1",
                version,
            )
        if row is None:
            return None
        return row["filename"], bytes(row["content"]), _json_value(row["meta_json"]) or {}

    async def artifact_versions(self) -> list[str]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch("SELECT version FROM model_artifacts ORDER BY version")
        return [r["version"] for r in rows]

    async def record_retrain(self, run: dict) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO retrain_runs
                    (candidate_version, base_version, dataset_hash, rows, accuracy,
                     active_accuracy, promoted, reason)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                """,
                run["candidate_version"],
                run.get("base_version"),
                run.get("dataset_hash"),
                run["rows"],
                run.get("accuracy"),
                run.get("active_accuracy"),
                bool(run.get("promoted")),
                run.get("reason"),
            )

    async def retrain_history(self, limit: int = 20) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT * FROM retrain_runs ORDER BY id DESC LIMIT $1", limit
            )
        return [
            {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in r.items()}
            for r in rows
        ]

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
                        (model_version_id, input_json, output_json, latency_ms, cache_hit,
                         api_key_id, uploaded_model_id)
                    VALUES ($1, $2::jsonb, $3::jsonb, $4, $5, $6, $7)
                    RETURNING id
                    """,
                    vid,
                    json.dumps({"features": row.input_features}),
                    json.dumps({"label": row.output_label, "confidence": row.confidence}),
                    row.latency_ms,
                    row.cache_hit,
                    row.api_key_id,
                    getattr(row, "uploaded_model_id", None),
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
                       p.actual_label, p.latency_ms, p.cache_hit, p.uploaded_model_id,
                       p.created_at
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
                "uploaded_model_id": r["uploaded_model_id"],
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
                SELECT k.id, k.name, k.quota_per_minute, k.is_active, k.created_at,
                       k.last_used_at, count(p.id) AS predictions,
                       count(p.id) FILTER (
                           WHERE p.created_at > now() - interval '24 hours'
                       ) AS predictions_24h
                FROM api_keys k LEFT JOIN predictions p ON p.api_key_id = k.id
                GROUP BY k.id ORDER BY k.id
                """
            )
        out = []
        for r in rows:
            row = dict(r)
            row["predictions"] = int(row.get("predictions") or 0)
            row["predictions_24h"] = int(row.get("predictions_24h") or 0)
            out.append(row)
        return out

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

    async def lookup_api_key(self, key_hash: str) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, name, quota_per_minute, is_active, created_at, last_used_at
                FROM api_keys WHERE key_hash = $1 AND is_active
                """,
                key_hash,
            )
        return dict(row) if row else None

    async def any_api_keys(self) -> bool:
        async with self._pool.acquire() as conn:
            return bool(
                await conn.fetchval("SELECT EXISTS (SELECT 1 FROM api_keys WHERE is_active)")
            )

    # -- users ----------------------------------------------------------
    async def create_user(
        self, username: str, password_hash: str, role: str = "developer"
    ) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO users (username, password_hash, role)
                VALUES ($1, $2, $3)
                ON CONFLICT (username) DO NOTHING
                RETURNING id, username, role, api_key_id, is_active, created_at
                """,
                username,
                password_hash,
                role,
            )
        return dict(row) if row else None

    async def get_user(self, username: str) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, username, password_hash, role, api_key_id, is_active, created_at
                FROM users WHERE username = $1 AND is_active
                """,
                username,
            )
        return dict(row) if row else None

    async def get_api_key(self, key_id: int) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, name, quota_per_minute, is_active, created_at, last_used_at
                FROM api_keys WHERE id = $1 AND is_active
                """,
                key_id,
            )
        return dict(row) if row else None

    async def set_user_api_key(self, user_id: int, api_key_id: int) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE users SET api_key_id = $1 WHERE id = $2", api_key_id, user_id
            )

    # -- uploaded models ----------------------------------------------------
    async def create_uploaded_model(self, record: dict) -> dict:
        classes = record.get("classes_json", record.get("classes"))
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO uploaded_models
                    (owner_user_id, owner_key_id, name, version, storage_key,
                     artifact_path, feature_count, classes_json, accuracy, status)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9, $10)
                RETURNING id, owner_user_id, owner_key_id, name, version, storage_key,
                          artifact_path, feature_count, classes_json, accuracy, status,
                          created_at, last_used_at
                """,
                record.get("owner_user_id"),
                record.get("owner_key_id"),
                record.get("name"),
                record.get("version"),
                record.get("storage_key"),
                str(record.get("artifact_path", "")),
                record.get("feature_count"),
                json.dumps(classes) if classes is not None else None,
                record.get("accuracy"),
                record.get("status") or "ready",
            )
        out = _uploaded_dict(row)
        out["classes"] = out.get("classes_json")
        return out

    async def list_uploaded_models(
        self, owner_user_id: int | None = None, owner_key_id: int | None = None
    ) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, owner_user_id, owner_key_id, name, version, storage_key,
                       artifact_path, feature_count, classes_json, accuracy, status,
                       created_at, last_used_at
                FROM uploaded_models
                WHERE ($1::int IS NULL AND $2::int IS NULL)
                   OR ($1::int IS NOT NULL AND owner_user_id = $1)
                   OR ($2::int IS NOT NULL AND owner_key_id = $2)
                ORDER BY id DESC
                """,
                owner_user_id,
                owner_key_id,
            )
        out = []
        for r in rows:
            converted = _uploaded_dict(r)
            converted["classes"] = converted.get("classes_json")
            out.append(converted)
        return out

    async def get_uploaded_model(self, model_id: int) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, owner_user_id, owner_key_id, name, version, storage_key,
                       artifact_path, feature_count, classes_json, accuracy, status,
                       created_at, last_used_at
                FROM uploaded_models WHERE id = $1
                """,
                model_id,
            )
        if row is None:
            return None
        out = _uploaded_dict(row)
        out["classes"] = out.get("classes_json")
        return out

    async def touch_uploaded_model(self, model_id: int) -> None:
        async with self._pool.acquire() as conn:
            await conn.execute(
                "UPDATE uploaded_models SET last_used_at = now() WHERE id = $1", model_id
            )

    async def user_by_api_key_id(self, key_id: int) -> dict | None:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, username, password_hash, role, api_key_id, is_active, created_at
                FROM users WHERE api_key_id = $1 AND is_active
                """,
                key_id,
            )
        if row is None:
            return None
        out = dict(row)
        if hasattr(out.get("created_at"), "isoformat"):
            out["created_at"] = out["created_at"].isoformat()
        return out

    async def usage_by_key(self, key_id: int) -> dict:
        async with self._pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT count(*) AS total,
                       count(*) FILTER (
                           WHERE created_at > now() - interval '24 hours'
                       ) AS last_24h,
                       count(actual_label) AS labeled,
                       count(*) FILTER (
                           WHERE actual_label IS NOT NULL
                             AND actual_label = output_json->>'label'
                       ) AS correct,
                       count(*) FILTER (WHERE cache_hit) AS cache_hits,
                       COALESCE(avg(latency_ms), 0) AS avg_latency_ms
                FROM predictions WHERE api_key_id = $1
                """,
                key_id,
            )
        labeled = int(row["labeled"])
        return {
            "total_predictions": int(row["total"]),
            "predictions_24h": int(row["last_24h"]),
            "labeled": labeled,
            "correct": int(row["correct"]),
            "accuracy": round(int(row["correct"]) / labeled, 4) if labeled else None,
            "cache_hits": int(row["cache_hits"]),
            "avg_latency_ms": round(float(row["avg_latency_ms"]), 3),
        }

    async def recent_by_key(self, key_id: int, limit: int = 20) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT p.id, mv.version AS model_version, p.input_json, p.output_json,
                       p.actual_label, p.latency_ms, p.cache_hit, p.uploaded_model_id,
                       p.created_at
                FROM predictions p JOIN model_versions mv ON mv.id = p.model_version_id
                WHERE p.api_key_id = $1
                ORDER BY p.created_at DESC, p.id DESC LIMIT $2
                """,
                key_id,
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
                "uploaded_model_id": r["uploaded_model_id"],
                "created_at": r["created_at"].isoformat(),
            }
            for r in rows
        ]

    async def hourly_by_key(self, key_id: int, hours: int = 24) -> list[dict]:
        async with self._pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT date_trunc('hour', created_at) AS hour, count(*) AS count
                FROM predictions
                WHERE api_key_id = $1
                  AND created_at >= date_trunc('hour', now())
                      - ($2::int - 1) * interval '1 hour'
                GROUP BY 1 ORDER BY 1
                """,
                key_id,
                hours,
            )
        return _hour_buckets(
            [(r["hour"], int(r["count"])) for r in rows], hours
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
        import asyncpg

        # Free instances restart; a briefly unavailable database must not make
        # the whole process fall back to the in-memory logger (which silently
        # loses API keys, routing, and history until the next deploy).
        attempts = 6
        for attempt in range(1, attempts + 1):
            pool = None
            try:
                pool = await asyncpg.create_pool(
                    settings.postgres_dsn, min_size=1, max_size=5, timeout=10
                )
                async with pool.acquire() as conn:
                    await conn.execute(SCHEMA_DDL)
                logger.info("Prediction logger backend: PostgreSQL")
                return PostgresLogger(pool)
            except Exception as exc:
                if pool is not None:
                    await pool.close()
                logger.warning(
                    "PostgreSQL connect attempt %s/%s failed: %s",
                    attempt,
                    attempts,
                    exc,
                )
                if attempt < attempts:
                    await asyncio.sleep(min(2**attempt, 10))
        logger.warning(
            "PostgreSQL unreachable after %s attempts; prediction logging disabled (no-op)",
            attempts,
        )
    logger.info("Prediction logger backend: no-op")
    return NoopLogger()
