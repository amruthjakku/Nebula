"""Admin API backing the /admin dashboard.

Exposes operational state (versions + lineage, backends, metrics, predictions),
model quality/drift, and API-key lifecycle. Mutating endpoints and admin data
are protected by ``ACTIVATE_API_KEY`` when configured.
"""

import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app import __version__
from app.core.config import Settings
from app.monitoring.metrics import snapshot_metrics
from app.monitoring.quality import compute_quality
from app.schemas.prediction import ApiKeyCreate
from app.services.security import generate_key, hash_key


def app_settings(request: Request) -> Settings:
    """Settings bound to this app instance (create_app override wins over env)."""
    return request.app.state.settings


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin/api", tags=["admin"])


def _require_key(x_api_key: str | None, settings: Settings) -> None:
    if settings.activate_api_key and x_api_key != settings.activate_api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@router.get("/overview")
async def overview(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    registry = request.app.state.registry
    try:
        versions = [
            {
                "version": v.version,
                "is_active": v.is_active,
                "accuracy": v.accuracy,
                "artifact_path": v.artifact_path,
                "dataset_name": v.dataset_name,
                "dataset_hash": (v.dataset_hash or "")[:12] or None,
                "git_sha": (v.git_sha or "")[:12] or None,
                "params": v.params,
            }
            for v in registry.list_versions()
        ]
        active = registry.get_active_version()
    except Exception as exc:  # artifacts missing etc. — dashboard must still render
        versions, active = [], None
        logger.warning("Admin overview: registry unavailable: %s", exc)

    db_logger = request.app.state.prediction_logger
    stats = {}
    stats_fn = getattr(db_logger, "stats", None)
    if stats_fn is not None:
        try:
            stats = await stats_fn()
        except Exception:
            logger.warning("Admin overview: logger stats failed", exc_info=True)

    try:
        quality = await compute_quality(request.app)
    except Exception:
        logger.warning("Admin overview: quality failed", exc_info=True)
        quality = None

    return {
        "app": {"name": "nebula", "version": __version__, "environment": settings.environment},
        "active_version": active,
        "versions": versions,
        "cache_backend": request.app.state.cache.backend,
        "predictions_log_backend": db_logger.backend,
        "cache_ttl_seconds": settings.cache_ttl_seconds,
        "metrics": snapshot_metrics(),
        "prediction_stats": stats,
        "quality": quality,
    }


@router.get("/quality")
async def quality(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    return await compute_quality(request.app)


@router.get("/predictions")
async def recent_predictions(
    request: Request,
    limit: int = 20,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    db_logger = request.app.state.prediction_logger
    recent_fn = getattr(db_logger, "recent", None)
    rows = []
    if recent_fn is not None:
        rows = await recent_fn(limit)
    return {"count": len(rows), "predictions": rows}


@router.post("/cache/flush")
async def flush_cache(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    cleared = await request.app.state.cache.clear()
    logger.info("Admin flushed prediction cache (%s keys)", cleared)
    return {"flushed_keys": cleared, "backend": request.app.state.cache.backend}


# -- API keys ---------------------------------------------------------------


@router.get("/keys")
async def list_keys(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    rows = await request.app.state.prediction_logger.list_api_keys()
    return {"count": len(rows), "keys": rows}


@router.post("/keys")
async def create_key(
    payload: ApiKeyCreate,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    raw = generate_key()
    info = await request.app.state.prediction_logger.create_api_key(
        payload.name, hash_key(raw), payload.quota_per_minute
    )
    logger.info("Created API key %s (%s)", info.get("id"), payload.name)
    return {**info, "key": raw}


@router.delete("/keys/{key_id}")
async def revoke_key(
    key_id: int,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_key(x_api_key, settings)
    revoked = await request.app.state.prediction_logger.revoke_api_key(key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail=f"Unknown API key: {key_id}")
    return {"revoked": True, "id": key_id}
