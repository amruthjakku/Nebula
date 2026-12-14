"""Storage and validation for developer-uploaded model artifacts."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import joblib

from app.core.model_loader import SklearnLoader

_VALIDATE_SCRIPT = """
import json
import sys

import joblib

path = sys.argv[1]
try:
    bundle = joblib.load(path)
except Exception as exc:
    raise ValueError(f"could not load file ({type(exc).__name__})") from exc
model = bundle.get("model", bundle) if isinstance(bundle, dict) else bundle
if model is None or not hasattr(model, "predict"):
    raise ValueError("no predictive model found in file")
classes = []
if isinstance(bundle, dict) and bundle.get("classes"):
    classes = [str(c) for c in bundle["classes"]]
elif hasattr(model, "classes_"):
    classes = [str(c) for c in model.classes_]
feature_count = getattr(model, "n_features_in_", None)
if feature_count is None:
    found = None
    for n in range(1, 129):
        try:
            model.predict([[0.0] * n])
            found = n
            break
        except Exception:
            continue
    if found is None:
        raise ValueError("could not determine feature count")
    feature_count = found
print(json.dumps({"classes": classes, "feature_count": int(feature_count)}))
"""


class UploadedModelStore:
    """Filesystem store for uploaded bundles, with a loader cache."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._loaders: dict[str, SklearnLoader] = {}

    def _resolve(self, artifact_path: str | Path) -> Path:
        path = Path(artifact_path)
        if path.is_absolute() or path.exists():
            return path
        rooted = self.root / path
        if rooted.exists():
            return rooted
        # Stored paths may already include the (relative) root prefix, e.g.
        # "model/artifacts/uploads/<key>/model.joblib" with root
        # "model/artifacts/uploads" — joining again would double-prefix.
        return path

    def get_loader(self, record: dict) -> SklearnLoader:
        key = f"{record.get('id')}:{record.get('version')}"
        cached = self._loaders.get(key)
        if cached is not None:
            return cached
        path = self._resolve(record["artifact_path"])
        # Normalize a bare model into the {"model": ...} bundle shape that
        # SklearnLoader expects, so both upload styles serve identically.
        try:
            bundle = joblib.load(path)
        except Exception:
            bundle = None
        if bundle is not None and not (isinstance(bundle, dict) and "model" in bundle):
            classes = []
            if isinstance(bundle, dict) and bundle.get("classes"):
                classes = list(bundle["classes"])
            elif hasattr(bundle, "classes_"):
                classes = [str(c) for c in bundle.classes_]
            joblib.dump({"model": bundle, "classes": classes}, path)
        loader = SklearnLoader(path)
        loader.load()
        self._loaders[key] = loader
        return loader

    def validate_file(self, path: Path) -> dict:
        path = Path(path)
        try:
            result = subprocess.run(
                [sys.executable, "-c", _VALIDATE_SCRIPT, str(path)],
                capture_output=True,
                text=True,
                timeout=20,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Invalid model file: validation timed out") from exc
        except Exception as exc:
            raise ValueError(f"Invalid model file: {exc}") from exc
        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            reason = stderr.splitlines()[-1] if stderr else "unknown error"
            # Strip a leading "ValueError: " prefix from the script traceback.
            if ": " in reason:
                reason = reason.split(": ", 1)[-1]
            raise ValueError(f"Invalid model file: {reason[:200]}")
        try:
            meta = json.loads(result.stdout.strip().splitlines()[-1])
            return {
                "classes": [str(c) for c in meta["classes"]],
                "feature_count": int(meta["feature_count"]),
            }
        except Exception as exc:
            raise ValueError(f"Invalid model file: could not read model metadata ({exc})") from exc

    def save_upload(self, storage_key: str, data: bytes) -> tuple[Path, dict]:
        self.root.mkdir(parents=True, exist_ok=True)
        temp_path = self.root / f".tmp-{storage_key}.joblib"
        try:
            temp_path.write_bytes(data)
            meta = self.validate_file(temp_path)
            final_path = self.root / storage_key / "model.joblib"
            final_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(temp_path), str(final_path))
            return final_path, meta
        finally:
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass

    def clone_demo(self, storage_key: str, demo_path: str | Path) -> tuple[Path, dict]:
        data = Path(demo_path).read_bytes()
        return self.save_upload(storage_key, data)
