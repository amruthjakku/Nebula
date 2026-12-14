"""Developer API backing the /dev dashboard.

Everything here is scoped to the caller — either a tenant ``nbl_…`` API key
(``X-API-Key``) or a username/password session token (``Authorization:
Bearer …``) issued by ``/dev/api/login`` / ``/dev/api/register``. Dashboard
reads never consume the inference quota.

Self-service: a signed-in developer can mint a low-quota API key from
``/dev`` (capped per IP/day and per account/day) instead of asking an admin.
An admin identity is explicitly rejected here so operators use /admin.
"""

import asyncio
import hmac
import random
import secrets
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, Body, File, Form, Header, HTTPException, Query, Request, UploadFile

from app.core.auth import hash_password, issue_token, verify_password, verify_token
from app.monitoring.metrics import observe_model_prediction, observe_prediction
from app.monitoring.quality import compute_quality
from app.schemas.prediction import MintKeyRequest, UserLogin, UserRegister
from app.services.cache import make_cache_key
from app.services.logger import PredictionLogRow
from app.services.security import generate_key, hash_key
from app.services.uploaded import UploadedModelStore

router = APIRouter(prefix="/dev/api", tags=["developer"])

_DAY_TTL = 90_000  # counters roll daily; TTL slightly over 24h


def _secret(request: Request) -> str:
    settings = request.app.state.settings
    return settings.signing_secret or "nebula-local-dev-secret"


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _day() -> str:
    return datetime.now(UTC).date().isoformat()


async def _daily_cap(request: Request, counter_key: str, cap: int) -> None:
    used = await request.app.state.cache.incr(counter_key, _DAY_TTL)
    if used > cap:
        raise HTTPException(status_code=429, detail="Daily cap exceeded; try again tomorrow")


async def current_key(request: Request, x_api_key: str | None) -> dict:
    """Validate a tenant key without applying the per-minute inference quota."""
    if not x_api_key:
        raise HTTPException(
            status_code=401,
            detail="Provide your Nebula API key in the X-API-Key header",
        )
    settings = request.app.state.settings
    if settings.activate_api_key and hmac.compare_digest(
        x_api_key, settings.activate_api_key
    ):
        raise HTTPException(
            status_code=403,
            detail="This dashboard is for tenant keys; use /admin for admin data",
        )
    info = await request.app.state.prediction_logger.lookup_api_key(hash_key(x_api_key))
    if info is None:
        raise HTTPException(status_code=401, detail="Invalid or revoked API key")
    return info


async def _identity(
    request: Request, x_api_key: str | None, authorization: str | None
) -> dict:
    """Resolve caller identity from a bearer session token or a tenant key."""
    logger = request.app.state.prediction_logger
    if authorization and authorization.lower().startswith("bearer "):
        payload = verify_token(authorization.split(" ", 1)[1], _secret(request))
        if payload is None:
            raise HTTPException(status_code=401, detail="Invalid or expired session token")
        if payload["role"] == "admin":
            raise HTTPException(
                status_code=403,
                detail="This dashboard is for developer accounts; use /admin for admin data",
            )
        user = await logger.get_user(payload["sub"])
        if user is None:
            raise HTTPException(status_code=401, detail="Account not found or disabled")
        key_info = None
        if user.get("api_key_id"):
            key_info = await logger.get_api_key(user["api_key_id"])
        return {
            "key": key_info,
            "username": user["username"],
            "role": user["role"],
            "user_id": user["id"],
            "user_created_at": user.get("created_at"),
        }
    info = await current_key(request, x_api_key)
    return {"key": info, "username": None, "role": "developer", "user_id": None,
            "user_created_at": None}


def _zero_usage() -> dict:
    return {
        "total_predictions": 0,
        "predictions_24h": 0,
        "labeled": 0,
        "correct": 0,
        "accuracy": None,
        "cache_hits": 0,
        "avg_latency_ms": 0.0,
    }


def _zero_buckets(hours: int) -> list[dict]:
    current = datetime.now(UTC).replace(minute=0, second=0, microsecond=0)
    start = current - timedelta(hours=hours - 1)
    return [
        {"hour": (start + timedelta(hours=i)).isoformat(), "count": 0} for i in range(hours)
    ]


# -- accounts: register / login / mint ---------------------------------------


@router.post("/register", status_code=201)
async def register(payload: UserRegister, request: Request) -> dict:
    settings = request.app.state.settings
    if not settings.selfserve_enabled:
        raise HTTPException(status_code=403, detail="Self-registration is disabled")
    await _daily_cap(
        request, f"reg:{_client_ip(request)}:{_day()}", settings.register_daily_cap_per_ip
    )
    user = await request.app.state.prediction_logger.create_user(
        payload.username, hash_password(payload.password)
    )
    if user is None:
        raise HTTPException(status_code=409, detail="Username already taken")
    token = issue_token(
        user["username"], "developer", _secret(request), settings.auth_token_ttl_seconds
    )
    return {"token": token, "username": user["username"], "role": "developer"}


@router.post("/login")
async def login(payload: UserLogin, request: Request) -> dict:
    settings = request.app.state.settings
    # Env-configured admin account (password falls back to the activate key).
    admin_password = settings.admin_password or settings.activate_api_key
    if (
        payload.username == settings.admin_username
        and admin_password
        and hmac.compare_digest(payload.password, admin_password)
    ):
        return {
            "token": issue_token(
                settings.admin_username, "admin", _secret(request),
                settings.auth_token_ttl_seconds,
            ),
            "username": settings.admin_username,
            "role": "admin",
        }
    user = await request.app.state.prediction_logger.get_user(payload.username)
    if user is None or not verify_password(payload.password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Invalid username or password")
    return {
        "token": issue_token(
            user["username"], user["role"], _secret(request),
            settings.auth_token_ttl_seconds,
        ),
        "username": user["username"],
        "role": user["role"],
    }


@router.post("/mint-key")
async def mint_key(
    request: Request,
    payload: MintKeyRequest | None = Body(default=None),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    settings = request.app.state.settings
    if not settings.selfserve_enabled:
        raise HTTPException(status_code=403, detail="Self-service keys are disabled")
    identity = await _identity(request, x_api_key, authorization)
    await _daily_cap(
        request, f"mintip:{_client_ip(request)}:{_day()}",
        settings.selfserve_daily_cap_per_ip,
    )
    if identity["username"]:
        await _daily_cap(
            request, f"mintuser:{identity['username']}:{_day()}",
            settings.selfserve_daily_cap_per_user,
        )
    elif identity["key"]:
        await _daily_cap(
            request, f"mintkey:{identity['key']['id']}:{_day()}",
            settings.selfserve_daily_cap_per_user,
        )

    requested = payload.quota_per_minute if payload else None
    quota = requested or settings.selfserve_quota_per_minute
    parent = identity["key"]
    if parent and int(parent.get("quota_per_minute") or 0) > 0:
        quota = min(quota, int(parent["quota_per_minute"]))
    name = (payload.name if payload else None) or (
        f"user:{identity['username']}" if identity["username"]
        else f"{parent['name']}-minted"
    )
    raw = generate_key()
    info = await request.app.state.prediction_logger.create_api_key(
        name, hash_key(raw), quota
    )
    if identity["user_id"]:
        await request.app.state.prediction_logger.set_user_api_key(
            identity["user_id"], info["id"]
        )
    return {
        "key_id": info["id"],
        "id": info["id"],
        "api_key": raw,
        "key": raw,
        "name": name,
        "quota_per_minute": quota,
        "daily_cap": settings.selfserve_daily_cap_per_user,
    }


# -- dashboard reads ----------------------------------------------------------


@router.get("/me")
async def me(
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    key = identity["key"]
    logger = request.app.state.prediction_logger
    try:
        active_version = request.app.state.registry.get_active_version()
    except Exception:
        active_version = None
    if key is None:  # signed-in developer who has not minted a key yet
        return {
            "key": {
                "id": None,
                "name": identity["username"],
                "quota_per_minute": 0,
                "created_at": identity.get("user_created_at"),
                "last_used_at": None,
            },
            "user": {"username": identity["username"], "role": identity["role"]},
            "usage": {**_zero_usage(), "used_this_minute": 0, "remaining_this_minute": None},
            "active_version": active_version,
            "grafana_url_base": getattr(
                request.app.state.settings, "grafana_public_url", None
            ),
            "server_time": datetime.now(UTC).isoformat(),
        }
    usage = await logger.usage_by_key(key["id"])
    quota = int(key.get("quota_per_minute") or 0)
    window = int(time.time() // 60)
    try:
        used = await request.app.state.cache.get_counter(f"rl:{key['id']}:{window}")
    except Exception:
        used = 0
    return {
        "key": {
            "id": key["id"],
            "name": key.get("name"),
            "quota_per_minute": quota,
            "created_at": key.get("created_at"),
            "last_used_at": key.get("last_used_at"),
        },
        "user": (
            {"username": identity["username"], "role": identity["role"]}
            if identity["username"] else None
        ),
        "usage": {
            **usage,
            "used_this_minute": used,
            "remaining_this_minute": max(quota - used, 0) if quota else None,
        },
        "active_version": active_version,
        "grafana_url_base": getattr(
            request.app.state.settings, "grafana_public_url", None
        ),
        "server_time": datetime.now(UTC).isoformat(),
    }


@router.get("/predictions")
async def predictions(
    request: Request,
    limit: int = Query(default=20, ge=1, le=100),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    if identity["key"] is None:
        return {"count": 0, "predictions": []}
    rows = await request.app.state.prediction_logger.recent_by_key(
        identity["key"]["id"], limit
    )
    return {"count": len(rows), "predictions": rows}


@router.get("/usage")
async def usage(
    request: Request,
    hours: int = Query(default=24, ge=1, le=168),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    if identity["key"] is None:
        return {"hours": hours, "buckets": _zero_buckets(hours), "total": 0}
    buckets = await request.app.state.prediction_logger.hourly_by_key(
        identity["key"]["id"], hours
    )
    return {
        "hours": hours,
        "buckets": buckets,
        "total": sum(bucket["count"] for bucket in buckets),
    }


@router.get("/quality")
async def quality(
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    live = await compute_quality(request.app)
    if identity["key"] is None:
        mine = {"labeled": 0, "correct": 0, "accuracy": None}
    else:
        mine_full = await request.app.state.prediction_logger.usage_by_key(
            identity["key"]["id"]
        )
        mine = {
            "labeled": mine_full["labeled"],
            "correct": mine_full["correct"],
            "accuracy": mine_full["accuracy"],
        }
    return {
        "active_version": live.get("active_version"),
        "scope": live.get("scope"),
        "accuracy": live.get("accuracy"),
        "labeled": live.get("labeled"),
        "avg_confidence": live.get("avg_confidence"),
        "drift_score": live.get("drift_score"),
        "thresholds": live.get("thresholds"),
        "alerts": live.get("alerts"),
        "yours": mine,
    }


# -- uploaded models ----------------------------------------------------------


def _store(request: Request) -> UploadedModelStore:
    store = getattr(request.app.state, "uploaded_store", None)
    if store is None:
        settings = request.app.state.settings
        root = Path(getattr(settings, "model_artifacts_dir", "model/artifacts")) / "uploads"
        store = UploadedModelStore(root)
        request.app.state.uploaded_store = store
    return store


async def _owners(request: Request, identity: dict) -> tuple[int | None, int | None]:
    """Resolve (owner_user_id, owner_key_id) for creation/scoping."""
    logger = request.app.state.prediction_logger
    key = identity.get("key")
    owner_user_id = identity.get("user_id")
    owner_key_id = key["id"] if key else None
    if owner_user_id is None and key:
        user = None
        user_fn = getattr(logger, "user_by_api_key_id", None)
        if user_fn:
            user = await user_fn(key["id"])
        if user:
            owner_user_id = user.get("id")
    if owner_user_id is not None and owner_key_id is None and identity.get("username"):
        # Bearer user whose linked key was inactive/missing in _identity.
        user = await logger.get_user(identity["username"])
        if user and user.get("api_key_id"):
            owner_key_id = user["api_key_id"]
    return owner_user_id, owner_key_id


def _owns(
    record: dict, owner_user_id: int | None, owner_key_id: int | None, identity: dict
) -> bool:
    if owner_user_id is not None and record.get("owner_user_id") == owner_user_id:
        return True
    key_ids = {owner_key_id}
    if identity.get("key"):
        key_ids.add(identity["key"].get("id"))
    key_ids.discard(None)
    return record.get("owner_key_id") in key_ids


async def _scoped_models(
    request: Request, identity: dict
) -> tuple[list[dict], int | None, int | None]:
    owner_user_id, owner_key_id = await _owners(request, identity)
    logger = request.app.state.prediction_logger
    models = await logger.list_uploaded_models(
        owner_user_id=owner_user_id, owner_key_id=owner_key_id
    )
    return models, owner_user_id, owner_key_id


async def _default_version(
    request: Request, identity: dict, name: str, provided: str | None
) -> str:
    if provided:
        return provided
    existing, _, _ = await _scoped_models(request, identity)
    same_name = [m for m in existing if m.get("name") == name]
    return "v1" if not same_name else f"v{len(same_name) + 1}"


async def _create_record(
    request: Request,
    identity: dict,
    *,
    name: str,
    version: str | None,
    accuracy: float | None,
    storage_key: str,
    path: Path,
    meta: dict,
) -> dict:
    owner_user_id, owner_key_id = await _owners(request, identity)
    resolved_version = await _default_version(request, identity, name, version)
    record = {
        "owner_user_id": owner_user_id,
        "owner_key_id": owner_key_id,
        "name": name,
        "version": resolved_version,
        "storage_key": storage_key,
        "artifact_path": str(path),
        "feature_count": meta.get("feature_count"),
        "classes_json": meta.get("classes"),
        "classes": meta.get("classes"),
        "accuracy": accuracy,
        "status": "ready",
    }
    return await request.app.state.prediction_logger.create_uploaded_model(record)


@router.post("/models", status_code=201)
async def upload_model(
    request: Request,
    name: str = Form(...),
    file: UploadFile = File(...),
    version: str | None = Form(default=None),
    accuracy: float | None = Form(default=None),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    settings = request.app.state.settings
    max_bytes = int(getattr(settings, "upload_max_bytes", 5_000_000) or 5_000_000)
    data = await file.read()
    if len(data) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"Model file is too large (max {max_bytes} bytes)",
        )
    storage_key = secrets.token_hex(8)
    try:
        path, meta = _store(request).save_upload(storage_key, data)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await _create_record(
        request, identity, name=name, version=version, accuracy=accuracy,
        storage_key=storage_key, path=path, meta=meta,
    )


@router.get("/models")
async def list_models(
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    models, _, _ = await _scoped_models(request, identity)
    tenant = identity.get("username") or (
        identity["key"].get("name") if identity.get("key") else "unknown"
    )
    out = []
    for model in models:
        entry = dict(model)
        entry["grafana"] = {"tenant": tenant, "model": model.get("name")}
        out.append(entry)
    return {"models": out}


@router.post("/models/demo", status_code=201)
async def clone_demo_model(
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    settings = request.app.state.settings
    demo_path = Path(getattr(settings, "demo_model_path", "model/samples/tiny_cpu_model.joblib"))
    if not demo_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Bundled demo model is not available on this server",
        )
    storage_key = secrets.token_hex(8)
    try:
        path, meta = _store(request).clone_demo(
            storage_key,
            demo_path,
            csv_path=getattr(settings, "retrain_dataset_path", None),
        )
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail="Bundled demo model is not available on this server",
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await _create_record(
        request, identity, name="tiny-cpu-demo", version=None, accuracy=None,
        storage_key=storage_key, path=path, meta=meta,
    )


@router.post("/models/{model_id}/predict")
async def predict_uploaded_model(
    model_id: int,
    request: Request,
    payload: dict = Body(...),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    logger = request.app.state.prediction_logger
    record = await logger.get_uploaded_model(model_id)
    owner_user_id, owner_key_id = await _owners(request, identity)
    if record is None or not _owns(record, owner_user_id, owner_key_id, identity):
        raise HTTPException(status_code=404, detail="Model not found")
    features_raw = payload.get("features") if isinstance(payload, dict) else None
    if not isinstance(features_raw, list):
        raise HTTPException(status_code=422, detail="Provide features as a list of numbers")
    try:
        features = [float(v) for v in features_raw]
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Features must be numbers") from exc
    expected = record.get("feature_count")
    if expected is not None and len(features) != int(expected):
        raise HTTPException(
            status_code=422,
            detail=f"Model expects {expected} features, got {len(features)}",
        )
    try:
        loader = _store(request).get_loader(record)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Could not load model: {exc}") from exc
    started = time.perf_counter()
    try:
        prediction = loader.predict(features)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Model prediction failed: {exc}") from exc
    latency_ms = (time.perf_counter() - started) * 1000
    label = str(prediction.label)
    confidence = float(prediction.confidence)
    name = record.get("name")
    version = str(record.get("version"))
    await logger.log(
        PredictionLogRow(
            model_version=f"{name}@{version}",
            input_features=features,
            output_label=label,
            confidence=confidence,
            latency_ms=latency_ms,
            cache_hit=False,
            api_key_id=identity["key"]["id"] if identity.get("key") else None,
            uploaded_model_id=model_id,
        )
    )
    touch_fn = getattr(logger, "touch_uploaded_model", None)
    if touch_fn:
        await touch_fn(model_id)
    return {
        "label": label,
        "confidence": confidence,
        "model_id": model_id,
        "model_version": version,
        "latency_ms": round(latency_ms, 3),
    }


# -- simulated traffic ----------------------------------------------------------
# Server-side generator: fires real predictions through the same cache/log/
# metrics path as /predict so dashboards move. Bounded on every axis.


def _traffic_jobs(request: Request) -> dict:
    jobs = getattr(request.app.state, "traffic_jobs", None)
    if jobs is None:
        jobs = {}
        request.app.state.traffic_jobs = jobs
    return jobs


def _tenant_label(identity: dict, record: dict) -> str:
    if identity.get("username"):
        return identity["username"]
    key = identity.get("key") or {}
    name = key.get("name") or ""
    if name:
        return name.removeprefix("user:")
    if record.get("owner_user_id"):
        return f"user:{record['owner_user_id']}"
    return "open"


async def _traffic_worker(
    request: Request, record: dict, tenant: str, api_key_id: int | None,
    total: int, duration: int,
) -> None:
    job = _traffic_jobs(request)[record["id"]]
    settings = request.app.state.settings
    store = _store(request)
    db_logger = request.app.state.prediction_logger
    cache = request.app.state.cache
    feature_count = int(record.get("feature_count") or 4)
    version_label = f"{record.get('name')}@{record.get('version')}"
    interval = duration / total if total else 0
    try:
        loader = store.get_loader(record)
    except Exception:
        job["errors"] += total
        job["running"] = False
        return
    for _ in range(total):
        started = time.perf_counter()
        features = [round(random.uniform(0.05, 0.95), 4) for _ in range(feature_count)]
        cache_key = make_cache_key(
            f"uploaded:{record['id']}:{version_label}", features
        )
        try:
            cached = await cache.get(cache_key)
            if cached is not None:
                result, cache_hit = cached, True
            else:
                prediction = loader.predict(features)
                result = {
                    "label": prediction.label,
                    "confidence": prediction.confidence,
                }
                await cache.set(cache_key, result, settings.cache_ttl_seconds)
                cache_hit = False
        except Exception:
            job["errors"] += 1
            job["sent"] += 1
            await asyncio.sleep(interval)
            continue
        latency_ms = (time.perf_counter() - started) * 1000
        observe_prediction("/predict", latency_ms / 1000, version_label, cache_hit)
        observe_model_prediction(
            tenant, str(record.get("name")), str(record.get("version")),
            latency_ms / 1000, cache_hit,
        )
        await db_logger.log(
            PredictionLogRow(
                model_version=version_label,
                input_features=features,
                output_label=str(result["label"]),
                confidence=float(result["confidence"]),
                latency_ms=latency_ms,
                cache_hit=cache_hit,
                api_key_id=api_key_id,
                uploaded_model_id=record["id"],
            )
        )
        job["sent"] += 1
        await asyncio.sleep(interval)
    touch_fn = getattr(db_logger, "touch_uploaded_model", None)
    if touch_fn:
        await touch_fn(record["id"])
    job["running"] = False


@router.post("/models/{model_id}/traffic")
async def start_traffic(
    model_id: int,
    request: Request,
    payload: dict = Body(default={}),
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    logger = request.app.state.prediction_logger
    record = await logger.get_uploaded_model(model_id)
    owner_user_id, owner_key_id = await _owners(request, identity)
    if record is None or not _owns(record, owner_user_id, owner_key_id, identity):
        raise HTTPException(status_code=404, detail="Model not found")
    settings = request.app.state.settings
    total = int(payload.get("total_requests") or 120)
    duration = int(payload.get("duration_seconds") or 30)
    total = max(1, min(total, int(getattr(settings, "traffic_max_requests", 600))))
    duration = max(1, min(duration, int(getattr(settings, "traffic_max_duration_seconds", 120))))
    jobs = _traffic_jobs(request)
    existing = jobs.get(model_id)
    if existing and existing.get("running"):
        raise HTTPException(status_code=409, detail="Traffic simulation already running")
    jobs[model_id] = {
        "running": True, "sent": 0, "errors": 0,
        "total_requests": total, "duration_seconds": duration,
    }
    tenant = _tenant_label(identity, record)
    api_key_id = identity["key"]["id"] if identity.get("key") else record.get("owner_key_id")
    task = asyncio.create_task(
        _traffic_worker(request, record, tenant, api_key_id, total, duration)
    )
    jobs[model_id]["task"] = task
    return {
        "started": True, "running": True, "sent": 0, "errors": 0,
        "total_requests": total, "duration_seconds": duration,
    }


@router.get("/models/{model_id}/traffic")
async def traffic_status(
    model_id: int,
    request: Request,
    x_api_key: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
) -> dict:
    identity = await _identity(request, x_api_key, authorization)
    logger = request.app.state.prediction_logger
    record = await logger.get_uploaded_model(model_id)
    owner_user_id, owner_key_id = await _owners(request, identity)
    if record is None or not _owns(record, owner_user_id, owner_key_id, identity):
        raise HTTPException(status_code=404, detail="Model not found")
    job = _traffic_jobs(request).get(model_id)
    if not job:
        return {"running": False, "sent": 0, "errors": 0, "total_requests": 0}
    return {
        "running": bool(job.get("running")),
        "sent": job.get("sent", 0),
        "errors": job.get("errors", 0),
        "total_requests": job.get("total_requests", 0),
        "duration_seconds": job.get("duration_seconds", 0),
    }
