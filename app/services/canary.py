"""Canary release guard.

A canary receives a configurable share of prediction traffic. Once enough
ground-truth feedback has accumulated for it, this guard compares its accuracy
with the configured threshold and pulls it from the routing table when it
underperforms — the active version keeps serving.
"""

import logging

logger = logging.getLogger(__name__)


async def auto_rollback(app, quality: dict | None) -> dict | None:
    """Stop routing traffic to a canary whose accuracy has collapsed."""
    store = app.state.prediction_logger
    settings = app.state.settings
    try:
        routing = await store.routing()
    except Exception:
        return None

    canary = routing.get("canary")
    if not canary or not quality:
        return None

    stats = (quality.get("by_version") or {}).get(canary) or {}
    labeled = int(stats.get("labeled") or 0)
    accuracy = stats.get("accuracy")
    if labeled < settings.canary_min_feedback or accuracy is None:
        return None
    if accuracy >= settings.quality_accuracy_threshold:
        return None

    await store.stop_canary()
    logger.warning(
        "Auto-rollback: canary %s accuracy %.3f < %.3f over %s labelled predictions",
        canary,
        accuracy,
        settings.quality_accuracy_threshold,
        labeled,
    )
    return {
        "type": "canary_rolled_back",
        "severity": "critical",
        "model_version": canary,
        "accuracy": accuracy,
        "threshold": settings.quality_accuracy_threshold,
        "labeled": labeled,
        "message": (
            f"Nebula canary {canary} rolled back: accuracy {accuracy} is below "
            f"{settings.quality_accuracy_threshold} over {labeled} labelled predictions"
        ),
    }
