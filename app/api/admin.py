"""Admin API backing the /admin dashboard.

Exposes operational state (versions + lineage, routing, backends, metrics,
predictions), model quality/drift, retraining, canary releases, artifact
backups, and API-key lifecycle. Mutating endpoints and admin data are protected
by ``ACTIVATE_API_KEY`` — either as an ``X-API-Key`` header or an HMAC-signed
session cookie issued by ``POST /admin/api/login``.
"""

import hmac
import logging
import secrets

from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response

from app import __version__
from app.core.config import Settings
from app.monitoring.metrics import snapshot_metrics
from app.monitoring.quality import compute_quality
from app.schemas.prediction import AdminLogin, ApiKeyCreate, CanaryRequest
from app.services.artifacts import backup_artifacts
from app.services.retrain import retrain
from app.services.security import generate_key, hash_key
from app.services.session import COOKIE_NAME, issue_token, verify_token


def app_settings(request: Request) -> Settings:
    """Settings bound to this app instance (create_app override wins over env)."""
    return request.app.state.settings


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/admin/api", tags=["admin"])


def _admin_authenticated(
    request: Request, x_api_key: str | None, settings: Settings
) -> bool:
    if not settings.activate_api_key:
        return True  # open install (local/CI) keeps the dashboard usable
    if x_api_key and hmac.compare_digest(x_api_key, settings.activate_api_key):
        return True
    token = request.cookies.get(COOKIE_NAME)
    return verify_token(settings.activate_api_key, token)


def _require_admin(request: Request, x_api_key: str | None, settings: Settings) -> None:
    if not _admin_authenticated(request, x_api_key, settings):
        raise HTTPException(status_code=401, detail="Admin sign-in required")


# -- session ----------------------------------------------------------------


@router.post("/login")
async def login(
    payload: AdminLogin,
    request: Request,
    response: Response,
    settings: Settings = Depends(app_settings),
) -> dict:
    if not settings.activate_api_key and not settings.admin_password:
        return {"authenticated": True, "detail": "no admin key configured"}
    # Username/password: ADMIN_USERNAME + ADMIN_PASSWORD env vars. When
    # ADMIN_PASSWORD is unset, the activate key itself is the password
    # (username defaults to settings.admin_username).
    accepted = False
    if payload.username:
        expected = settings.admin_password or settings.activate_api_key
        accepted = payload.username == settings.admin_username and bool(expected) and (
            secrets.compare_digest(payload.password, expected)
        )
    else:
        accepted = bool(settings.activate_api_key) and secrets.compare_digest(
            payload.password, settings.activate_api_key
        )
    if not accepted:
        raise HTTPException(status_code=401, detail="Invalid admin credentials")
    ttl = settings.admin_session_ttl_seconds
    response.set_cookie(
        COOKIE_NAME,
        issue_token(settings.activate_api_key, ttl),
        max_age=ttl,
        httponly=True,
        samesite="lax",
        secure=request.url.scheme == "https",
        path="/",
    )
    return {"authenticated": True, "expires_in": ttl}


@router.post("/logout")
async def logout(response: Response) -> dict:
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"authenticated": False}


@router.get("/session")
async def session(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    return {"authenticated": _admin_authenticated(request, x_api_key, settings)}


# -- overview ---------------------------------------------------------------


@router.get("/overview")
async def overview(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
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
                "created_by": v.created_by,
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
        routing = await db_logger.routing()
    except Exception:
        routing = {"active": active, "canary": None, "canary_weight": 0}

    try:
        retrains = await db_logger.retrain_history(5)
    except Exception:
        retrains = []

    try:
        quality = await compute_quality(request.app)
    except Exception:
        logger.warning("Admin overview: quality failed", exc_info=True)
        quality = None

    try:
        database_ok = await db_logger.ping()
    except Exception:
        database_ok = False

    return {
        "app": {"name": "nebula", "version": __version__, "environment": settings.environment},
        "active_version": active,
        "routing": routing,
        "versions": versions,
        "cache_backend": request.app.state.cache.backend,
        "predictions_log_backend": db_logger.backend,
        "database_ok": database_ok,
        "cache_ttl_seconds": settings.cache_ttl_seconds,
        "metrics": snapshot_metrics(),
        "prediction_stats": stats,
        "quality": quality,
        "retrain_history": retrains,
        "alerting": {
            "webhook_configured": bool(settings.alert_webhook_url),
            "cooldown_seconds": settings.alert_cooldown_seconds,
            "delivered": getattr(app_notifier(request), "sent", 0),
            "last_error": getattr(app_notifier(request), "last_error", None),
        },
        "retrain_config": {
            "interval_seconds": settings.retrain_interval_seconds,
            "min_labels": settings.retrain_min_labels,
            "dataset": settings.retrain_dataset_path,
        },
    }


def app_notifier(request: Request):
    return getattr(request.app.state, "alert_notifier", None)


# -- quality ----------------------------------------------------------------


@router.get("/quality")
async def quality(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    return await compute_quality(request.app)


@router.get("/predictions")
async def recent_predictions(
    request: Request,
    limit: int = 20,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    db_logger = request.app.state.prediction_logger
    recent_fn = getattr(db_logger, "recent", None)
    rows = []
    if recent_fn is not None:
        rows = await recent_fn(limit)
    return {"count": len(rows), "predictions": rows}


@router.delete("/predictions")
async def clear_predictions(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    """Remove the prediction audit log (demo/verification data cleanup)."""
    _require_admin(request, x_api_key, settings)
    deleted = await request.app.state.prediction_logger.clear_predictions()
    logger.info("Admin cleared prediction log (%s rows)", deleted)
    return {"deleted": deleted}


# -- retraining -------------------------------------------------------------


@router.post("/retrain")
async def retrain_now(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    """Retrain from labelled feedback; promote only if accuracy improves."""
    _require_admin(request, x_api_key, settings)
    return await retrain(request.app, reason="admin", force=True)


@router.get("/retrain/history")
async def retrain_history(
    request: Request,
    limit: int = 20,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    rows = await request.app.state.prediction_logger.retrain_history(limit)
    return {"count": len(rows), "runs": rows}


# -- canary -----------------------------------------------------------------


@router.post("/canary")
async def start_canary(
    payload: CanaryRequest,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    known = {v.version for v in request.app.state.registry.list_versions()}
    if payload.version not in known:
        raise HTTPException(status_code=404, detail=f"Unknown model version: {payload.version}")
    try:
        routing = await request.app.state.prediction_logger.set_canary(
            payload.version, payload.weight
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    logger.info("Canary %s at %s%% traffic", payload.version, payload.weight)
    return routing


@router.delete("/canary")
async def stop_canary(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    return await request.app.state.prediction_logger.stop_canary()


# -- artifacts --------------------------------------------------------------


@router.post("/artifacts/backup")
async def artifacts_backup(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    try:
        return await backup_artifacts(
            request.app.state.registry,
            request.app.state.prediction_logger,
            enabled=settings.artifact_backup_enabled,
        )
    except Exception as exc:
        logger.warning("Artifact backup failed", exc_info=True)
        raise HTTPException(status_code=503, detail=f"Artifact store unavailable: {exc}") from exc


@router.get("/artifacts")
async def artifacts_index(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
    try:
        versions = await request.app.state.prediction_logger.artifact_versions()
    except Exception as exc:
        logger.warning("Artifact index failed", exc_info=True)
        raise HTTPException(status_code=503, detail=f"Artifact store unavailable: {exc}") from exc
    return {"count": len(versions), "versions": versions}


# -- cache ------------------------------------------------------------------


@router.post("/cache/flush")
async def flush_cache(
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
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
    _require_admin(request, x_api_key, settings)
    rows = await request.app.state.prediction_logger.list_api_keys()
    return {"count": len(rows), "keys": rows}


@router.post("/keys")
async def create_key(
    payload: ApiKeyCreate,
    request: Request,
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(app_settings),
) -> dict:
    _require_admin(request, x_api_key, settings)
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
    _require_admin(request, x_api_key, settings)
    revoked = await request.app.state.prediction_logger.revoke_api_key(key_id)
    if not revoked:
        raise HTTPException(status_code=404, detail=f"Unknown API key: {key_id}")
    return {"revoked": True, "id": key_id}
