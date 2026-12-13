# Role: Data & Services Engineer

## Owned files
- `app/services/cache.py` — Redis + in-memory cache, version-aware sha256 keys, TTL, flush
- `app/services/logger.py` — PostgreSQL async logger + no-op fallback, schema DDL, recent/stats queries, version sync
- `app/services/__init__.py`
- `docs/er/schema.sql` — `model_versions`, `predictions`, `deployments`; single-active-version unique index
- `tests/test_cache.py` — key namespacing per version, TTL expiry

## Responsibility
Caching and the prediction audit trail, including graceful degradation: if Redis/PostgreSQL are unreachable, serving continues (in-memory cache / no-op logger).

## Verify
```bash
pytest tests/test_cache.py -q
docker compose up -d redis postgres
```

## Handoffs
- Provides `CacheClient`/`PredictionLogger` interfaces consumed by Core Backend (`/predict`) and Admin (`recent()`, `stats()`, flush).
- `docs/er/schema.sql` is generated from a string in `docs/generate_diagrams.py` (Admin/QA role) — keep the single-active unique index in sync when diagrams are regenerated.
