"""Admin API backing the /admin dashboard.

Read endpoints expose operational state (versions, backends, metrics
snapshot, recent predictions). Mutating endpoints (cache flush) and model
activation are protected by ``ACTIVATE_API_KEY`` when configured — the same
key guards this router's data when set, since prediction logs contain inputs.
"""

import logging

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app import __version__
from app.core.config import Settings
from app.monitoring.metrics import snapshot_metrics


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

    return {
        "app": {"name": "nebula", "version": __version__, "environment": settings.environment},
        "active_version": active,
        "versions": versions,
        "cache_backend": request.app.state.cache.backend,
        "predictions_log_backend": db_logger.backend,
        "cache_ttl_seconds": settings.cache_ttl_seconds,
        "metrics": snapshot_metrics(),
        "prediction_stats": stats,
    }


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
