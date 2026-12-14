"""Model-artifact durability through PostgreSQL.

The container filesystem is ephemeral on free hosting: a redeploy rebuilds the
bundled models from the training CSV, and auto-retrained versions would be
lost. PostgreSQL is the durable store, so every version's joblib bundle and
meta.json are mirrored into ``model_artifacts`` and restored at boot when the
local file is missing.
"""

import hashlib
import json
import logging
from pathlib import Path

from app.core.model_registry import ModelRegistry

logger = logging.getLogger(__name__)


def _local_versions(registry: ModelRegistry) -> dict[str, tuple[Path, dict]]:
    out: dict[str, tuple[Path, dict]] = {}
    for version in registry.list_versions():
        artifact = Path(version.artifact_path)
        if not artifact.exists():
            continue
        meta_path = artifact.parent / "meta.json"
        meta: dict = {}
        if meta_path.exists():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except ValueError:
                meta = {}
        out[version.version] = (artifact, meta)
    return out


async def backup_artifacts(registry: ModelRegistry, store, enabled: bool = True) -> dict:
    """Upload every locally present artifact into the database store."""
    if not enabled:
        logger.info("Artifact backup disabled by ARTIFACT_BACKUP_ENABLED")
        return {"backed_up": [], "skipped": "artifact backup disabled"}
    saved: list[str] = []
    for version, (artifact, meta) in _local_versions(registry).items():
        content = artifact.read_bytes()
        sha = hashlib.sha256(content).hexdigest()
        await store.save_artifact(version, artifact.name, content, meta, sha)
        saved.append(version)
    if saved:
        logger.info("Backed up %s model artifact(s) to PostgreSQL", len(saved))
    return {"backed_up": sorted(saved)}


async def restore_artifacts(registry: ModelRegistry, store) -> dict:
    """Recreate local artifact files that exist only in the database."""
    try:
        local = {version.version for version in registry.list_versions()}
    except FileNotFoundError:
        local = set()  # empty artifacts dir: everything is a restore
    restored: list[str] = []
    try:
        stored = await store.artifact_versions()
    except Exception:
        logger.warning("Artifact index unavailable; skipping restore", exc_info=True)
        return {"restored": []}

    for version in stored:
        if version in local:
            continue
        loaded = await store.load_artifact(version)
        if loaded is None:
            continue
        filename, content, meta = loaded
        target = Path(registry.artifacts_dir) / version / (filename or "model.joblib")
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(content)
        if meta:
            (target.parent / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        restored.append(version)
    if restored:
        logger.info("Restored %s model artifact(s) from PostgreSQL", len(restored))
    return {"restored": sorted(restored)}
