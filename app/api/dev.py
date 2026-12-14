"""Developer API backing the /dev dashboard.

Everything here is scoped to the caller — either a tenant ``nbl_…`` API key
(``X-API-Key``) or a username/password session token (``Authorization:
Bearer …``) issued by ``/dev/api/login`` / ``/dev/api/register``. Dashboard
reads never consume the inference quota.

Self-service: a signed-in developer can mint a low-quota API key from
``/dev`` (capped per IP/day and per account/day) instead of asking an admin.
An admin identity is explicitly rejected here so operators use /admin.
"""

import hmac
import time
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, Body, Header, HTTPException, Query, Request

from app.core.auth import hash_password, issue_token, verify_password, verify_token
from app.monitoring.quality import compute_quality
from app.schemas.prediction import MintKeyRequest, UserLogin, UserRegister
from app.services.security import generate_key, hash_key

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
