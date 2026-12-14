"""Train versioned models with lineage, validation, and a drift baseline.

By default trains on the bundled iris dataset (kept as a smoke-test model).
Pass ``--dataset path/to/data.csv`` to train on real data: the CSV must have a
header row, numeric feature columns, and the label in the last column.

Produces two versions so activation/rollback can be exercised:
  v1 — RandomForest(100 trees, seed 42, max_depth 4)
  v2 — RandomForest(200 trees, seed 42)   <- activated by default

Artifact layout (consumed by app.core.model_registry):
  <output>/<version>/model.joblib   bundle {model, classes, version, accuracy}
  <output>/<version>/meta.json      lineage: dataset hash, params, metrics,
                                    feature names, and mean/std baseline
  <output>/active.txt               pointer to the active version

Dataset validation runs before fitting: non-finite values, a single class, an
empty label, or too few rows all raise ``ValueError`` instead of silently
producing a broken artifact.

Run:  python model/train.py [--output model/artifacts] [--dataset data.csv]
"""

import argparse
import csv
import hashlib
import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

FEATURE_NAMES = ["cpu_lag3", "cpu_lag2", "cpu_lag1", "mem_lag1"]
MIN_ROWS = 20
VERSIONS: dict[str, dict] = {
    "v1": {"n_estimators": 100, "random_state": 42, "max_depth": 4},
    "v2": {"n_estimators": 200, "random_state": 42, "max_depth": None},
}


def _git_sha() -> str | None:
    sha = os.getenv("GIT_SHA")
    if sha:
        return sha.strip()
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return None


def validate_dataset(X: np.ndarray, y: np.ndarray) -> None:
    """Reject datasets that would train a model nobody can trust."""
    if X.ndim != 2 or X.shape[0] == 0:
        raise ValueError("Dataset has no rows")
    if X.shape[0] < MIN_ROWS:
        raise ValueError(f"Dataset needs at least {MIN_ROWS} rows, got {X.shape[0]}")
    if X.shape[1] == 0:
        raise ValueError("Dataset has no feature columns")
    if y.shape[0] != X.shape[0]:
        raise ValueError("Feature and label rows do not line up")
    if not np.isfinite(X).all():
        raise ValueError("Dataset contains NaN or infinite feature values")
    if any(not str(label).strip() for label in y):
        raise ValueError("Dataset contains empty labels")
    classes = {str(label) for label in y}
    if len(classes) < 2:
        raise ValueError(f"Dataset needs at least two label classes, got {classes}")


def load_csv(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str], str, str]:
    """Read a header CSV: features first, label in the last column."""
    raw = Path(path).read_bytes()
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = list(reader.fieldnames or [])
        if len(columns) < 2:
            raise ValueError("Dataset must have a header, feature columns, and a label column")
        feature_columns, label_column = columns[:-1], columns[-1]
        rows = list(reader)
    if not rows:
        raise ValueError("Dataset is empty")

    try:
        X = np.asarray([[float(row[c]) for c in feature_columns] for row in rows])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Dataset has non-numeric feature values: {exc}") from exc
    y = np.asarray([(row[label_column] or "").strip() for row in rows])
    validate_dataset(X, y)
    return (
        X,
        y,
        feature_columns,
        Path(path).name,
        hashlib.sha256(raw).hexdigest(),
    )


def _load_dataset(path: str | None):
    """Return (X, y, feature_names, dataset_name, dataset_hash)."""
    if not path:
        iris = load_iris()
        X = np.asarray(iris.data)
        y = iris.target_names[iris.target]
        validate_dataset(X, y)
        return (
            X,
            y,
            list(iris.feature_names),
            "iris",
            hashlib.sha256(X.tobytes()).hexdigest(),
        )
    return load_csv(path)


def _baseline(X: np.ndarray, feature_names: list[str]) -> dict:
    return {
        "mean": [round(float(v), 6) for v in X.mean(axis=0)],
        "std": [round(float(v), 6) for v in X.std(axis=0)],
        "feature_names": feature_names,
        "rows": int(X.shape[0]),
    }


def _fit(X: np.ndarray, y: np.ndarray, params: dict) -> tuple[RandomForestClassifier, float]:
    """Fit on a deterministic split and score on the held-out rows."""
    from sklearn.model_selection import train_test_split

    if X.shape[0] >= 10:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y if _min_class(y) >= 2 else None,
        )
    else:  # pragma: no cover - validate_dataset rejects fewer rows anyway
        X_train, X_test, y_train, y_test = X, X, y, y
    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(X_test)))
    return model, accuracy


def _min_class(y: np.ndarray) -> int:
    _, counts = np.unique(y, return_counts=True)
    return int(np.min(counts)) if len(counts) else 0


def save_version(
    output_dir: str | Path,
    version: str,
    model,
    accuracy: float,
    feature_names: list[str],
    dataset_name: str,
    dataset_hash: str,
    params: dict,
    baseline: dict,
    created_by: str = "train.py",
    extra_meta: dict | None = None,
) -> Path:
    """Write <output>/<version>/{model.joblib,meta.json} and return the dir."""
    version_dir = Path(output_dir) / version
    version_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = version_dir / "model.joblib"
    trained_at = datetime.now(UTC).isoformat()
    joblib.dump(
        {
            "model": model,
            "classes": [str(c) for c in getattr(model, "classes_", [])],
            "version": version,
            "accuracy": accuracy,
            "trained_at": trained_at,
        },
        artifact_path,
    )
    meta = {
        "version": version,
        "accuracy": accuracy,
        "artifact_path": f"{version}/model.joblib",
        "params": {k: str(v) for k, v in params.items()},
        "feature_names": feature_names,
        "dataset_name": dataset_name,
        "dataset_hash": dataset_hash,
        "git_sha": _git_sha(),
        "baseline": baseline,
        "trained_at": trained_at,
        "created_by": created_by,
    }
    if extra_meta:
        meta.update(extra_meta)
    (version_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return version_dir


def train_candidate(
    output_dir: str | Path,
    X: np.ndarray,
    y: np.ndarray,
    *,
    version: str,
    feature_names: list[str] | None = None,
    dataset_name: str,
    dataset_hash: str,
    params: dict | None = None,
    created_by: str = "auto-retrain",
    extra_meta: dict | None = None,
) -> dict:
    """Train one candidate version from in-memory rows (used by auto-retrain)."""
    validate_dataset(X, y)
    names = feature_names or FEATURE_NAMES
    if len(names) != X.shape[1]:
        raise ValueError("feature_names must match the number of feature columns")
    candidate_params = params or VERSIONS["v2"]
    model, accuracy = _fit(X, y, candidate_params)
    save_version(
        output_dir,
        version,
        model,
        accuracy,
        names,
        dataset_name,
        dataset_hash,
        candidate_params,
        _baseline(X, names),
        created_by=created_by,
        extra_meta=extra_meta,
    )
    return {
        "version": version,
        "accuracy": round(accuracy, 4),
        "rows": int(X.shape[0]),
        "artifact_path": f"{version}/model.joblib",
    }


def train_all(output_dir: str | Path, dataset: str | None = None) -> dict[str, float]:
    """Train every configured version; returns {version: accuracy}."""
    output = Path(output_dir)
    X, y, feature_names, dataset_name, dataset_hash = _load_dataset(dataset)
    baseline = _baseline(np.asarray(X), feature_names)
    accuracies: dict[str, float] = {}

    for version, params in VERSIONS.items():
        model, accuracy = _fit(X, y, params)
        accuracies[version] = accuracy
        version_dir = save_version(
            output,
            version,
            model,
            accuracy,
            feature_names,
            dataset_name,
            dataset_hash,
            params,
            baseline,
            created_by="train.py",
        )
        print(
            f"trained {version}: accuracy={accuracy:.3f} dataset={dataset_name} "
            f"-> {version_dir / 'model.joblib'}"
        )

    output.mkdir(parents=True, exist_ok=True)
    # Promotion gate: activate the best version; ties go to the newer version.
    best_version = max(accuracies, key=lambda v: (accuracies[v], v))
    (output / "active.txt").write_text(best_version, encoding="utf-8")
    print(f"active version: {best_version} (accuracy={accuracies[best_version]:.3f})")
    return accuracies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train versioned Nebula models")
    parser.add_argument("--output", default="model/artifacts", help="Artifact root directory")
    parser.add_argument(
        "--dataset",
        default=None,
        help="Optional CSV (header, numeric features, label in the last column).",
    )
    args = parser.parse_args()
    train_all(args.output, args.dataset)
