"""Automated retraining gated on a real accuracy improvement.

The retrainer merges the base training dataset with every labeled prediction
served by the *active* version, trains a candidate, and promotes it only when
its held-out accuracy beats the active model. Every attempt is recorded in
``retrain_runs`` with the dataset hash so the admin dashboard can explain what
happened and a scheduled loop can skip datasets it has already seen.
"""

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from app.services.artifacts import backup_artifacts
from model.train import FEATURE_NAMES, VERSIONS, load_csv, train_candidate

logger = logging.getLogger(__name__)


def _next_version(version_names: list[str]) -> str:
    numbers = [int(name[1:]) for name in version_names if name[1:].isdigit()]
    return f"v{max(numbers, default=2) + 1}"


def _signature(rows: list[tuple[list[float], str]]) -> str:
    canonical = sorted(
        (tuple(round(float(v), 9) for v in feats), str(label)) for feats, label in rows
    )
    payload = json.dumps(canonical, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _merge_rows(
    base: tuple[np.ndarray, np.ndarray, list[str]] | None,
    feedback: list[tuple[list[float], str]],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Feedback overrides a matching feature row from the base dataset."""
    names = base[2] if base else list(FEATURE_NAMES)
    merged: dict[tuple[float, ...], str] = {}
    if base is not None:
        X_base, y_base, names = base
        for feats, label in zip(X_base.tolist(), y_base.tolist(), strict=True):
            merged[tuple(round(float(v), 9) for v in feats)] = str(label)
    for feats, label in feedback:
        if len(feats) != len(names):
            continue
        merged[tuple(round(float(v), 9) for v in feats)] = str(label)
    keys = list(merged)
    X = np.asarray([list(k) for k in keys], dtype=float)
    y = np.asarray([merged[k] for k in keys])
    return X, y, names


def _read_state(artifacts_dir: str) -> dict:
    path = Path(artifacts_dir) / "retrain_state.json"
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except ValueError:
        return {}


def _write_state(artifacts_dir: str, state: dict) -> None:
    path = Path(artifacts_dir) / "retrain_state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _active_accuracy(registry, active: str | None) -> float | None:
    if not active:
        return None
    for version in registry.list_versions():
        if version.version == active:
            return version.accuracy
    return None


async def retrain(app, *, reason: str = "admin", force: bool = False) -> dict:
    """Train a candidate from feedback + base data; promote only on improvement."""
    settings = app.state.settings
    registry = app.state.registry
    store = app.state.prediction_logger

    try:
        active = registry.get_active_version()
    except Exception:
        active = None

    rows = await store.labeled_rows(limit=5000, version=active)
    if len(rows) < settings.retrain_min_labels:
        report = {
            "trained": False,
            "promoted": False,
            "reason": (
                f"only {len(rows)} labeled predictions for {active}; "
                f"need {settings.retrain_min_labels}"
            ),
            "labeled_rows": len(rows),
            "active_version": active,
        }
        return report

    signature = _signature(rows)
    state = _read_state(registry.artifacts_dir)
    if not force and state.get("dataset_signature") == signature:
        return {
            "trained": False,
            "promoted": False,
            "reason": "no new feedback since the last retrain",
            "labeled_rows": len(rows),
            "active_version": active,
        }

    base = None
    base_name = "none"
    base_rows = 0
    dataset_path = settings.retrain_dataset_path
    if dataset_path:
        path = Path(dataset_path)
        if path.exists():
            X_base, y_base, names, base_name, _ = load_csv(path)
            base = (X_base, y_base, names)
            base_rows = int(X_base.shape[0])
        else:
            logger.info("Retrain base dataset not found at %s; using feedback only", path)

    X, y, names = _merge_rows(base, rows)
    dataset_hash = hashlib.sha256(X.tobytes() + "\n".join(map(str, y)).encode()).hexdigest()
    candidate = _next_version([v.version for v in registry.list_versions()])
    active_accuracy = _active_accuracy(registry, active)

    extra_meta = {
        "feedback_rows": len(rows),
        "base_rows": base_rows,
        "reason": reason,
        "base_version": active,
        "promoted": False,
    }
    trained = train_candidate(
        registry.artifacts_dir,
        X,
        y,
        version=candidate,
        feature_names=names,
        dataset_name=f"{base_name}+feedback({len(rows)})",
        dataset_hash=dataset_hash,
        params=VERSIONS["v2"],
        created_by=f"auto-retrain:{reason}",
        extra_meta=extra_meta,
    )

    promoted = active_accuracy is None or trained["accuracy"] > active_accuracy
    if promoted:
        _, previous = registry.activate(candidate)
        # Register the candidate before activating it: PostgreSQL rejects an
        # activation for a version it has never seen.
        sync = getattr(store, "sync_versions", None)
        if sync is not None:
            try:
                await sync(registry.list_versions())
            except Exception:
                logger.warning("Version sync failed after retrain", exc_info=True)
        try:
            await store.set_active_version(candidate)
        except Exception:
            logger.warning("DB activation failed after retrain", exc_info=True)
        logger.info(
            "Retrain promoted %s (%.3f) over %s (%.3f)",
            candidate,
            trained["accuracy"],
            active,
            active_accuracy or 0.0,
        )
    else:
        previous = active
        logger.info(
            "Retrain candidate %s not promoted: %.3f <= %.3f",
            candidate,
            trained["accuracy"],
            active_accuracy or 0.0,
        )

    # Persist the candidate's bundle so it survives a redeploy even when it is
    # not promoted (it can be activated later).
    try:
        await backup_artifacts(registry, store, enabled=settings.artifact_backup_enabled)
    except Exception:
        logger.warning("Artifact backup after retrain failed", exc_info=True)

    report = {
        "trained": True,
        "promoted": promoted,
        "candidate_version": candidate,
        "candidate_accuracy": trained["accuracy"],
        "active_version": candidate if promoted else previous,
        "previous_version": previous,
        "active_accuracy": active_accuracy,
        "rows": trained["rows"],
        "labeled_rows": len(rows),
        "base_rows": base_rows,
        "dataset_hash": dataset_hash[:12],
        "reason": "accuracy improvement" if promoted else "candidate did not beat the active model",
        "finished_at": datetime.now(UTC).isoformat(),
    }
    try:
        await store.record_retrain(
            {
                "candidate_version": candidate,
                "base_version": previous,
                "dataset_hash": dataset_hash,
                "rows": trained["rows"],
                "accuracy": trained["accuracy"],
                "active_accuracy": active_accuracy,
                "promoted": promoted,
                "reason": report["reason"],
            }
        )
    except Exception:
        logger.warning("Recording retrain run failed", exc_info=True)

    _write_state(
        registry.artifacts_dir,
        {
            "dataset_signature": signature,
            "last_run": report["finished_at"],
            "candidate_version": candidate,
            "promoted": promoted,
        },
    )
    return report
