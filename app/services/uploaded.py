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
    raise ValueError(f"could not load file ({type(exc).__name__}: {exc})") from exc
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

_TRAIN_SCRIPT = """
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.tree import DecisionTreeClassifier

dest = sys.argv[1]
csv_path = sys.argv[2] if len(sys.argv) > 2 else ""
preferred = ["cpu_lag3", "cpu_lag2", "cpu_lag1", "mem_lag1"]
cpu_lags = ("cpu_lag3", "cpu_lag2", "cpu_lag1")


def band(value):
    value = float(value)
    if value > 1.5:
        value = value / 100.0
    if value < 0.33:
        return "low"
    if value < 0.66:
        return "medium"
    return "high"


def _finite(value):
    return value == value and value not in (float("inf"), float("-inf"))


def load_csv_data(path):
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = [c.strip() for c in (reader.fieldnames or []) if c and c.strip()]
        raw_rows = list(reader)
    if not columns or not raw_rows:
        raise ValueError("CSV is empty")
    rows = []
    for raw in raw_rows:
        rows.append({k.strip(): v for k, v in raw.items() if k is not None})
    by_lower = {c.lower(): c for c in columns}
    label_column = by_lower.get("load_class")
    if all(name in by_lower for name in preferred):
        feature_names = [by_lower[name] for name in preferred]
    else:
        feature_names = []
        for column in columns:
            if column == label_column:
                continue
            try:
                values = [float(row.get(column, "")) for row in rows]
            except (TypeError, ValueError):
                continue
            if all(_finite(v) for v in values):
                feature_names.append(column)
            if len(feature_names) == 4:
                break
    if len(feature_names) != 4:
        raise ValueError("CSV needs four numeric feature columns")
    X = []
    y = []
    for row in rows:
        try:
            features = [float(row[c]) for c in feature_names]
        except (TypeError, ValueError):
            continue
        if not all(_finite(v) for v in features):
            continue
        if label_column is not None:
            label = str(row.get(label_column) or "").strip()
            if not label:
                continue
        else:
            try:
                if all(name in by_lower for name in cpu_lags):
                    band_value = sum(float(row[by_lower[n]]) for n in cpu_lags) / 3.0
                elif "cpu_lag1" in by_lower:
                    band_value = float(row[by_lower["cpu_lag1"]])
                else:
                    band_value = sum(features[:3]) / 3.0
            except (TypeError, ValueError):
                continue
            label = band(band_value)
        X.append(features)
        y.append(str(label))
    if not X:
        raise ValueError("CSV has no usable rows")
    return X, y


def load_synthetic_data():
    rng = np.random.RandomState(42)
    X = rng.uniform(0.0, 1.0, size=(300, 4))
    y = []
    for row in X:
        mean = float(np.mean(row[:3]))
        if mean < 0.33:
            y.append("low")
        elif mean < 0.66:
            y.append("medium")
        else:
            y.append("high")
    return X, y


if csv_path and Path(csv_path).is_file():
    try:
        X_list, y_list = load_csv_data(csv_path)
    except Exception:
        X_list, y_list = load_synthetic_data()
else:
    X_list, y_list = load_synthetic_data()

X = np.asarray(X_list, dtype=float)
y = np.asarray([str(v) for v in y_list])
if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] != 4:
    raise ValueError("training data must have four features")
train_idx = [i for i in range(len(y)) if i % 5 != 4]
test_idx = [i for i in range(len(y)) if i % 5 == 4]
if not train_idx:
    train_idx = list(range(len(y)))
if not test_idx:
    test_idx = list(train_idx)
model = DecisionTreeClassifier(max_depth=3, random_state=42)
model.fit(X[train_idx], y[train_idx])
pred = model.predict(X[test_idx])
accuracy = float(np.mean([p == t for p, t in zip(pred, y[test_idx], strict=True)]))
classes = [str(c) for c in model.classes_]
dest_path = Path(dest)
dest_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(
    {"model": model, "classes": classes, "version": "demo", "accuracy": float(accuracy)},
    dest_path,
)
print(json.dumps({"accuracy": float(accuracy), "feature_count": 4, "classes": classes}))
"""


def train_demo_bundle(dest: str | Path, csv_path: str | Path | None = None) -> dict:
    """Train a demo bundle natively on this server and return its metadata."""
    dest_path = Path(dest)
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ValueError(f"could not train demo model: {exc}") from exc
    csv_arg = str(csv_path) if csv_path else ""
    try:
        result = subprocess.run(
            [sys.executable, "-c", _TRAIN_SCRIPT, str(dest_path), csv_arg],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("could not train demo model: training timed out") from exc
    except Exception as exc:
        raise ValueError(f"could not train demo model: {exc}") from exc
    if result.returncode != 0:
        stderr = (result.stderr or "").strip()
        reason = stderr.splitlines()[-1] if stderr else "unknown error"
        if ": " in reason:
            reason = reason.split(": ", 1)[-1]
        raise ValueError(f"could not train demo model: {reason[:200]}")
    try:
        meta = json.loads(result.stdout.strip().splitlines()[-1])
        result_meta = {
            "accuracy": float(meta["accuracy"]),
            "feature_count": int(meta["feature_count"]),
            "classes": [str(c) for c in meta["classes"]],
        }
    except Exception as exc:
        raise ValueError(
            f"could not train demo model: could not read training metadata ({exc})"
        ) from exc
    if not dest_path.is_file():
        raise ValueError("could not train demo model: training produced no file")
    return result_meta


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

    def clone_demo(
        self,
        storage_key: str,
        demo_path: str | Path,
        csv_path: str | Path | None = None,
    ) -> tuple[Path, dict]:
        data = Path(demo_path).read_bytes()
        try:
            return self.save_upload(storage_key, data)
        except ValueError as original_exc:
            temp_path = self.root / f".demo-{storage_key}.joblib"
            try:
                train_demo_bundle(temp_path, csv_path=csv_path)
                return self.save_upload(storage_key, temp_path.read_bytes())
            except Exception:
                raise original_exc from None
            finally:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass
