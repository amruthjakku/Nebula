"""Registry tests: discovery, activation pointer, loader loading."""

import pytest

from app.core.model_registry import ModelRegistry


@pytest.fixture
def registry(artifacts_dir):
    return ModelRegistry(artifacts_dir)


def test_list_versions(registry):
    versions = {v.version: v for v in registry.list_versions()}
    assert set(versions) == {"v1", "v2"}
    assert versions["v2"].is_active is True
    assert versions["v2"].accuracy is not None


def test_activate_and_loader(registry):
    new, previous = registry.activate("v1")
    assert (new, previous) == ("v1", "v2")
    loader = registry.get_loader()
    prediction = loader.predict([5.1, 3.5, 1.4, 0.2])
    assert prediction.label == "setosa"
    registry.activate("v2")  # restore


def test_lineage_and_baseline(registry):
    version = {v.version: v for v in registry.list_versions()}["v2"]
    assert version.dataset_name == "iris"
    assert version.dataset_hash
    assert version.baseline["mean"] and len(version.baseline["mean"]) == 4
    assert registry.get_baseline("v2")["rows"] > 0


def test_unknown_version_raises(registry):
    with pytest.raises(ValueError):
        registry.activate("ghost")
    with pytest.raises(ValueError):
        registry.get_loader("ghost")
