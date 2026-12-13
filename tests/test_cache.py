"""Cache unit tests: key shape, version-namespacing, TTL expiry."""

import pytest

from app.services.cache import InMemoryCache, make_cache_key


def test_cache_key_includes_version():
    features = [5.1, 3.5, 1.4, 0.2]
    assert make_cache_key("v1", features) != make_cache_key("v2", features)
    assert make_cache_key("v1", features) == make_cache_key("v1", list(features))
    assert make_cache_key("v1", features).startswith("pred:")


@pytest.mark.asyncio
async def test_in_memory_cache_roundtrip_and_expiry():
    cache = InMemoryCache()
    await cache.set("k", {"label": "setosa"}, ttl_seconds=60)
    assert await cache.get("k") == {"label": "setosa"}
    assert await cache.get("missing") is None

    await cache.set("short", {"x": 1}, ttl_seconds=0)
    assert await cache.get("short") is None
    assert await cache.ping() is True
