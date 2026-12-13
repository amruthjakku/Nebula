"""Train versioned models with lineage and a drift baseline.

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
from sklearn.model_selection import train_test_split

VERSIONS = {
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


def _load_dataset(path: str | None):
    """Return (X, y, feature_names, dataset_name, dataset_hash)."""
    if not path:
        iris = load_iris()
        return (
            np.asarray(iris.data),
            iris.target_names[iris.target],
            list(iris.feature_names),
            "iris",
            hashlib.sha256(iris.data.tobytes()).hexdigest(),
        )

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

    X = np.asarray([[float(row[c]) for c in feature_columns] for row in rows])
    y = np.asarray([row[label_column] for row in rows])
    return (
        X,
        y,
        feature_columns,
        Path(path).name,
        hashlib.sha256(raw).hexdigest(),
    )


def _baseline(X: np.ndarray, feature_names: list[str]) -> dict:
    return {
        "mean": [round(float(v), 6) for v in X.mean(axis=0)],
        "std": [round(float(v), 6) for v in X.std(axis=0)],
        "feature_names": feature_names,
        "rows": int(X.shape[0]),
    }


def train_all(output_dir: str | Path, dataset: str | None = None) -> dict[str, float]:
    """Train every configured version; returns {version: accuracy}."""
    output = Path(output_dir)
    X, y, feature_names, dataset_name, dataset_hash = _load_dataset(dataset)
    baseline = _baseline(np.asarray(X), feature_names)
    git_sha = _git_sha()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    accuracies: dict[str, float] = {}

    for version, params in VERSIONS.items():
        model = RandomForestClassifier(**params)
        model.fit(X_train, y_train)
        accuracy = float(accuracy_score(y_test, model.predict(X_test)))
        accuracies[version] = accuracy

        version_dir = output / version
        version_dir.mkdir(parents=True, exist_ok=True)
        artifact_path = version_dir / "model.joblib"
        trained_at = datetime.now(UTC).isoformat()
        joblib.dump(
            {
                "model": model,
                "classes": [str(c) for c in model.classes_],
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
            "git_sha": git_sha,
            "baseline": baseline,
            "trained_at": trained_at,
        }
        (version_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(
            f"trained {version}: accuracy={accuracy:.3f} dataset={dataset_name} "
            f"-> {artifact_path}"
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
