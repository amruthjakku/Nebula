"""FastAPI entry point: lifespan wiring, CORS, health/readiness, metrics."""

import asyncio
import logging
import signal
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response

from app import __version__
from app.api.admin import router as admin_router
from app.api.predict import router as predict_router
from app.core.config import Settings, get_settings
from app.core.model_registry import ModelRegistry
from app.monitoring.metrics import render_metrics
from app.monitoring.quality import compute_quality
from app.services.cache import create_cache
from app.services.logger import create_logger


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=settings.log_level)
        app.state.settings = settings
        app.state.registry = ModelRegistry(settings.model_artifacts_dir)
        app.state.cache = await create_cache(settings)
        app.state.prediction_logger = await create_logger(settings)
        # Warm the active model so first-request latency is not a cold load.
        try:
            app.state.registry.get_loader()
        except Exception:
            logging.getLogger(__name__).warning(
                "Active model not loaded at startup (run: python model/train.py)",
                exc_info=True,
            )
        # Keep PostgreSQL model_versions in sync at boot when available.
        sync = getattr(app.state.prediction_logger, "sync_versions", None)
        if sync is not None:
            try:
                await sync(app.state.registry.list_versions())
            except Exception:
                logging.getLogger(__name__).warning("Version sync failed", exc_info=True)
        # The database is authoritative for the active version, so a rollback
        # survives restarts and applies across replicas.
        active_fn = getattr(app.state.prediction_logger, "active_version", None)
        if active_fn is not None:
            try:
                db_active = await active_fn()
                if db_active:
                    app.state.registry.force_active_local(db_active)
            except Exception:
                logging.getLogger(__name__).warning("Active-version sync failed", exc_info=True)

        # Keep quality/drift gauges current for Prometheus even without UI traffic.
        async def _quality_loop() -> None:
            while True:
                try:
                    await compute_quality(app)
                except Exception:
                    logging.getLogger(__name__).debug("Quality loop failed", exc_info=True)
                await asyncio.sleep(30)

        quality_task = asyncio.create_task(_quality_loop())
        yield
        quality_task.cancel()
        close = getattr(app.state.prediction_logger, "close", None)
        if close is not None:
            await close()

    app = FastAPI(title="Project Nebula", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(predict_router)
    app.include_router(admin_router)

    @app.get("/admin", include_in_schema=False)
    async def admin_ui() -> FileResponse:
        """Static admin dashboard (manage/monitor everything, no build step)."""
        return FileResponse(Path(__file__).parent / "admin" / "index.html")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        """Serve the admin dashboard at the root URL."""
        return FileResponse(Path(__file__).parent / "admin" / "index.html")

    @app.get("/health")
    async def health() -> dict:
        """Liveness probe — process is up."""
        return {"status": "ok", "version": __version__}

    @app.get("/ready")
    async def ready() -> dict:
        """Readiness probe — active model loadable; cache/DB report their backend."""
        checks = {
            "cache": app.state.cache.backend,
            "predictions_log": app.state.prediction_logger.backend,
        }
        try:
            active = app.state.registry.get_active_version()
            app.state.registry.get_loader(active)
            checks["model"] = active
            return {"status": "ready", **checks}
        except Exception as exc:
            return {"status": "not_ready", "error": str(exc), **checks}

    @app.get("/metrics")
    async def metrics() -> Response:
        body, content_type = render_metrics()
        return Response(content=body, media_type=content_type)

    return app


app = create_app()


def _graceful_shutdown(signum, frame):  # pragma: no cover - signal plumbing
    logging.getLogger(__name__).info("Received signal %s; shutting down", signum)
    sys.exit(0)


if __name__ == "__main__":  # pragma: no cover
    signal.signal(signal.SIGTERM, _graceful_shutdown)
    signal.signal(signal.SIGINT, _graceful_shutdown)
    import uvicorn

    settings = get_settings()
    uvicorn.run(app, host="0.0.0.0", port=8000)
