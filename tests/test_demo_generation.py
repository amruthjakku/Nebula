"""Demo bundle generation: native training and clone fallback."""

import joblib

from app.core.model_loader import SklearnLoader
from app.services.uploaded import UploadedModelStore, train_demo_bundle


def test_train_demo_bundle(tmp_path):
    dest = tmp_path / "demo.joblib"
    meta = train_demo_bundle(dest)

    assert dest.is_file()
    bundle = joblib.load(dest)
    assert bundle["version"] == "demo"
    assert bundle["classes"] == meta["classes"]
    assert meta["feature_count"] == 4
    assert sorted(bundle["classes"]) == bundle["classes"]

    store = UploadedModelStore(tmp_path / "store")
    validated = store.validate_file(dest)
    assert validated["feature_count"] == 4
    assert validated["classes"] == bundle["classes"]

    loader = SklearnLoader(dest)
    loader.load()
    prediction = loader.predict([0.1, 0.2, 0.3, 0.4])
    assert prediction.label in bundle["classes"]


def test_clone_demo_fallback(tmp_path):
    fake_demo = tmp_path / "fake-demo.joblib"
    fake_demo.write_bytes(b"not a loadable model")

    store = UploadedModelStore(tmp_path / "store")
    path, meta = store.clone_demo("demo-key", fake_demo, csv_path=None)

    assert path.is_file()
    assert meta["feature_count"] == 4
    assert meta["classes"] == sorted(meta["classes"])

    loader = SklearnLoader(path)
    loader.load()
    prediction = loader.predict([0.1, 0.2, 0.3, 0.4])
    assert prediction.label in meta["classes"]
