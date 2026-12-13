"""API-key authentication, per-key quotas, and rate limiting.

Behaviour:
  * If no active keys exist (fresh install/tests), prediction endpoints stay
    open unless ``REQUIRE_API_KEY=true``.
  * Once a key exists, ``X-API-Key`` is required and validated (sha256 stored,
    never the raw key).
  * Each key has a per-minute quota enforced through the shared cache, so the
    limit applies across replicas.
"""

import hashlib
import secrets
import time

from fastapi import HTTPException, Request

KEY_PREFIX = "nbl_"


def hash_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


def generate_key() -> str:
    return KEY_PREFIX + secrets.token_urlsafe(24)


async def authorize_prediction(request: Request, x_api_key: str | None) -> dict | None:
    """Validate the key and enforce its quota. Returns key metadata (or None)."""
    logger = request.app.state.prediction_logger
    settings = request.app.state.settings

    has_keys = await logger.any_api_keys() if hasattr(logger, "any_api_keys") else False
    if not has_keys and not settings.require_api_key:
        return None

    if not x_api_key:
        raise HTTPException(status_code=401, detail="Missing X-API-Key")

    info = await logger.validate_api_key(hash_key(x_api_key))
    if info is None:
        raise HTTPException(status_code=401, detail="Invalid or revoked API key")

    limit = int(info.get("quota_per_minute") or 0)
    if limit > 0:
        window = int(time.time() // 60)
        used = await request.app.state.cache.incr(f"rl:{info['id']}:{window}", 70)
        if used > limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit}/min)",
                headers={"Retry-After": "60"},
            )

    request.state.api_key = info
    return info
