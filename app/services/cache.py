"""Prediction cache.

Primary backend is Redis; if Redis is unconfigured/unreachable an in-memory
LRU-style dict is used so the service still runs (local dev, tests, outages).

Cache keys are ``sha256("<model_version>:<canonical-json-input>")`` — the
version is part of the key so activating a new model version never serves
stale predictions produced by the previous version.
"""

import hashlib
import json
import logging
import time
from typing import Protocol

logger = logging.getLogger(__name__)


class CacheClient(Protocol):
    backend: str

    async def get(self, key: str) -> dict | None: ...
    async def set(self, key: str, value: dict, ttl_seconds: int) -> None: ...
    async def incr(self, key: str, ttl_seconds: int) -> int: ...
    async def get_counter(self, key: str) -> int: ...
    async def clear(self) -> int: ...
    async def ping(self) -> bool: ...


def make_cache_key(model_version: str, features: list[float]) -> str:
    canonical = json.dumps(
        {"version": model_version, "features": features},
        sort_keys=True,
        separators=(",", ":"),
    )
    return "pred:" + hashlib.sha256(canonical.encode()).hexdigest()


class InMemoryCache:
    backend = "memory"

    def __init__(self):
        self._store: dict[str, tuple[dict, float]] = {}
        self._counters: dict[str, tuple[int, float]] = {}

    async def incr(self, key: str, ttl_seconds: int) -> int:
        count, expires_at = self._counters.get(key, (0, 0.0))
        if time.monotonic() >= expires_at:
            count, expires_at = 0, time.monotonic() + ttl_seconds
        count += 1
        self._counters[key] = (count, expires_at)
        return count

    async def get_counter(self, key: str) -> int:
        count, expires_at = self._counters.get(key, (0, 0.0))
        if time.monotonic() >= expires_at:
            return 0
        return int(count)

    async def get(self, key: str) -> dict | None:
        item = self._store.get(key)
        if item is None:
            return None
        value, expires_at = item
        if time.monotonic() >= expires_at:
            del self._store[key]
            return None
        return value

    async def set(self, key: str, value: dict, ttl_seconds: int) -> None:
        self._store[key] = (value, time.monotonic() + ttl_seconds)

    async def clear(self) -> int:
        count = len(self._store)
        self._store.clear()
        return count

    async def ping(self) -> bool:
        return True


class RedisCache:
    backend = "redis"

    def __init__(self, client):
        self._client = client

    async def get(self, key: str) -> dict | None:
        try:
            raw = await self._client.get(key)
        except Exception:  # Redis outage must never break serving
            logger.warning("Redis GET failed; treating as cache miss", exc_info=True)
            return None
        return json.loads(raw) if raw else None

    async def set(self, key: str, value: dict, ttl_seconds: int) -> None:
        try:
            await self._client.setex(key, ttl_seconds, json.dumps(value))
        except Exception:
            logger.warning("Redis SET failed; continuing without caching", exc_info=True)

    async def incr(self, key: str, ttl_seconds: int) -> int:
        try:
            async with self._client.pipeline(transaction=True) as pipe:
                pipe.incr(key)
                pipe.expire(key, ttl_seconds)
                count, _ = await pipe.execute()
            return int(count)
        except Exception:
            logger.warning("Redis INCR failed; rate limiting degraded", exc_info=True)
            return 0

    async def get_counter(self, key: str) -> int:
        try:
            raw = await self._client.get(key)
            return int(raw or 0)
        except Exception:
            logger.warning("Redis counter GET failed; reporting 0", exc_info=True)
            return 0

    async def clear(self) -> int:
        try:
            keys = [k async for k in self._client.scan_iter(match="pred:*")]
            if keys:
                await self._client.delete(*keys)
            return len(keys)
        except Exception:
            logger.warning("Redis cache flush failed", exc_info=True)
            return 0

    async def ping(self) -> bool:
        try:
            return bool(await self._client.ping())
        except Exception:
            return False


async def create_cache(settings) -> CacheClient:
    """Build the best available cache: Redis if reachable, else in-memory."""
    if settings.redis_url:
        try:
            import redis.asyncio as aioredis

            client = aioredis.from_url(
                settings.redis_url,
                socket_connect_timeout=settings.cache_connect_timeout_seconds,
                decode_responses=True,
            )
            await client.ping()
            logger.info("Cache backend: Redis (%s)", settings.redis_url)
            return RedisCache(client)
        except Exception:
            logger.warning(
                "Redis at %s unreachable; falling back to in-memory cache",
                settings.redis_url,
                exc_info=True,
            )
    logger.info("Cache backend: in-memory")
    return InMemoryCache()
