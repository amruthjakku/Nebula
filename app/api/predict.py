"""Prediction and model-management endpoints.

Flow for POST /predict:
  resolve version -> cache key sha256(version+input) -> Redis lookup ->
  hit: return cached | miss: registry.get_loader().predict -> cache SETEX ->
  log to PostgreSQL -> emit Prometheus metrics.
Every request (hit or miss) is logged with its ``cache_hit`` flag.
"""

import logging
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.core.config import Settings
from app.monitoring.metrics import observe_prediction
from app.schemas.prediction import (
    ActivateRequest,
    ActivateResponse,
    ModelVersionInfo,
    PredictionRequest,
    PredictionResponse,
)
from app.services.cache import make_cache_key
from app.services.logger import PredictionLogRow

logger = logging.getLogger(__name__)
router = APIRouter(tags=["prediction"])


def app_settings(request: Request) -> Settings:
    """Settings bound to this app instance (create_app override wins over env)."""
    return request.app.state.settings


def _require_api_key(x_api_key: str | None, settings: Settings) -> None:
    if settings.activate_api_key and x_api_key != settings.activate_api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    payload: PredictionRequest,
    request: Request,
    settings: Settings = Depends(app_settings),
) -> PredictionResponse:
    registry = request.app.state.registry
    cache = request.app.state.cache
    db_logger = request.app.state.prediction_logger
    started = time.perf_counter()

    try:
        version = payload.model_version or registry.get_active_version()
        loader = registry.get_loader(version)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    key = make_cache_key(version, payload.features)
    cached = await cache.get(key)
    if cached is not None:
        cache_hit = True
        result = cached
    else:
        cache_hit = False
        prediction = loader.predict(payload.features)
        result = {"label": prediction.label, "confidence": prediction.confidence}
        await cache.set(key, result, settings.cache_ttl_seconds)

    latency_ms = (time.perf_counter() - started) * 1000
    observe_prediction("/predict", latency_ms / 1000, version, cache_hit)
    await db_logger.log(
        PredictionLogRow(
            model_version=version,
            input_features=payload.features,
            output_label=result["label"],
            confidence=result["confidence"],
            latency_ms=latency_ms,
            cache_hit=cache_hit,
        )
    )
    return PredictionResponse(
        label=result["label"],
        confidence=result["confidence"],
        model_version=version,
        cache_hit=cache_hit,
        latency_ms=round(latency_ms, 3),
    )


@router.get("/models", response_model=list[ModelVersionInfo])
async def list_models(request: Request) -> list[ModelVersionInfo]:
    versions = request.app.state.registry.list_versions()
    return [
        ModelVersionInfo(
            version=v.version,
            is_active=v.is_active,
            accuracy=v.accuracy,
            artifact_path=v.artifact_path,
        )
        for v in versions
    ]


@router.post("/models/activate", response_model=ActivateResponse)
async def activate_model(
    payload: ActivateRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> ActivateResponse:
    _require_api_key(x_api_key, settings)
    registry = request.app.state.registry
    try:
        new_version, previous = registry.activate(payload.version)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Keep PostgreSQL's active flag in sync when it's the real backend.
    db_logger = request.app.state.prediction_logger
    sync = getattr(db_logger, "sync_versions", None)
    if sync is not None:
        try:
            await sync(registry.list_versions())
        except Exception:
            # Filesystem pointer is the source of truth; DB sync is best-effort.
            logger.warning("PostgreSQL version sync after activation failed", exc_info=True)

    logger.info("Activated model version %s (previous: %s)", new_version, previous)
    return ActivateResponse(active_version=new_version, previous_version=previous)
