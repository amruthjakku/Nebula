"""Artifact backup/restore round-trip through the store."""

from app.core.model_registry import ModelRegistry
from app.services.artifacts import backup_artifacts, restore_artifacts
from app.services.logger import NoopLogger


async def test_backup_then_restore_into_empty_dir(artifacts_dir, tmp_path):
    store = NoopLogger()
    source = ModelRegistry(artifacts_dir)
    backed = await backup_artifacts(source, store)
    assert {"v1", "v2"} <= set(backed["backed_up"])

    destination = ModelRegistry(tmp_path / "restored")
    restored = await restore_artifacts(destination, store)
    assert {"v1", "v2"} <= set(restored["restored"])
    assert destination.get_loader("v2").is_loaded


async def test_backup_disabled_is_a_noop(artifacts_dir):
    store = NoopLogger()
    source = ModelRegistry(artifacts_dir)
    result = await backup_artifacts(source, store, enabled=False)
    assert result["backed_up"] == []
    assert result["skipped"] == "artifact backup disabled"
