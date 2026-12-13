"""Prediction, feedback, and model-management endpoints.

Flow for POST /predict:
  authorize key + quota -> resolve active version (database-authoritative)
  -> cache key sha256(version+input) -> Redis lookup
  -> hit: return cached | miss: predict, cache SETEX
  -> log to PostgreSQL (returns id for feedback) -> emit metrics.

POST /feedback attaches the true label to a logged prediction, which powers
live accuracy and drift monitoring in the admin API / Grafana.
"""

import logging
import time

from fastapi import APIRouter, Depends, Header, HTTPException, Request

from app.core.config import Settings
from app.monitoring.metrics import observe_confidence, observe_feedback, observe_prediction
from app.monitoring.quality import compute_quality
from app.schemas.prediction import (
    ActivateRequest,
    ActivateResponse,
    FeedbackRequest,
    FeedbackResponse,
    ModelVersionInfo,
    PredictionRequest,
    PredictionResponse,
)
from app.services.cache import make_cache_key
from app.services.logger import PredictionLogRow
from app.services.security import authorize_prediction

logger = logging.getLogger(__name__)
router = APIRouter(tags=["prediction"])


def app_settings(request: Request) -> Settings:
    """Settings bound to this app instance (create_app override wins over env)."""
    return request.app.state.settings


def _require_api_key(x_api_key: str | None, settings: Settings) -> None:
    if settings.activate_api_key and x_api_key != settings.activate_api_key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")


async def resolve_active_version(request: Request) -> str:
    """Database is authoritative; fall back to the local pointer."""
    registry = request.app.state.registry
    try:
        db_version = await request.app.state.prediction_logger.active_version()
    except Exception:
        db_version = None
    if db_version:
        try:
            registry.get_loader(db_version)
            return db_version
        except Exception:
            logger.warning("DB active version %s has no artifact; using local", db_version)
    return registry.get_active_version()


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    payload: PredictionRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> PredictionResponse:
    await authorize_prediction(request, x_api_key)

    registry = request.app.state.registry
    cache = request.app.state.cache
    db_logger = request.app.state.prediction_logger
    started = time.perf_counter()

    try:
        version = payload.model_version or await resolve_active_version(request)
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
    observe_confidence(float(result["confidence"]))
    prediction_id = await db_logger.log(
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
        prediction_id=prediction_id,
    )


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    payload: FeedbackRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> FeedbackResponse:
    """Attach the true label to a prediction and refresh quality gauges."""
    # Ops tools may use the admin key; end users use their prediction key.
    if not (settings.activate_api_key and x_api_key == settings.activate_api_key):
        await authorize_prediction(request, x_api_key)
    row = await request.app.state.prediction_logger.feedback(
        payload.prediction_id, payload.actual_label
    )
    if row is None:
        raise HTTPException(
            status_code=404, detail=f"Unknown prediction_id: {payload.prediction_id}"
        )
    observe_feedback()
    quality = await compute_quality(request.app)
    return FeedbackResponse(**row, accuracy=quality.get("accuracy"))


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
    db_logger = request.app.state.prediction_logger
    try:
        new_version, previous = registry.activate(payload.version)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    # Database is the shared source of truth across replicas.
    try:
        await db_logger.set_active_version(new_version)
    except Exception:
        logger.warning("DB active-version update failed; local pointer remains", exc_info=True)

    sync = getattr(db_logger, "sync_versions", None)
    if sync is not None:
        try:
            await sync(registry.list_versions())
        except Exception:
            logger.warning("PostgreSQL version sync after activation failed", exc_info=True)

    logger.info("Activated model version %s (previous: %s)", new_version, previous)
    return ActivateResponse(active_version=new_version, previous_version=previous)
