"""Train demo iris models and write versioned artifacts.

Produces two versions so activation/rollback can be demonstrated:
  v1 — RandomForest(100 trees, seed 42)
  v2 — RandomForest(200 trees, seed 42)   <- activated by default

Artifact layout (consumed by app.core.model_registry):
  <output>/<version>/model.joblib   bundle {model, classes, version, accuracy}
  <output>/<version>/meta.json      {version, accuracy, artifact_path, ...}
  <output>/active.txt               pointer to the active version

Run:  python model/train.py [--output model/artifacts]
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

VERSIONS = {
    "v1": {"n_estimators": 100, "random_state": 42, "max_depth": 4},
    "v2": {"n_estimators": 200, "random_state": 42, "max_depth": None},
}
ACTIVE_VERSION = "v2"


def train_all(output_dir: str | Path) -> dict[str, float]:
    """Train every configured version; returns {version: accuracy}."""
    output = Path(output_dir)
    iris = load_iris()
    # Train on string class names so predictions return labels, not ints.
    y_names = iris.target_names[iris.target]
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, y_names, test_size=0.2, random_state=42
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
        joblib.dump(
            {
                "model": model,
                "classes": [str(c) for c in model.classes_],
                "version": version,
                "accuracy": accuracy,
                "trained_at": datetime.now(UTC).isoformat(),
            },
            artifact_path,
        )
        meta = {
            "version": version,
            "accuracy": accuracy,
            # Relative to the artifacts root so images/volumes are relocatable.
            "artifact_path": f"{version}/model.joblib",
            "params": {k: str(v) for k, v in params.items()},
            "feature_names": list(iris.feature_names),
            "trained_at": datetime.now(UTC).isoformat(),
        }
        (version_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"trained {version}: accuracy={accuracy:.3f} -> {artifact_path}")

    output.mkdir(parents=True, exist_ok=True)
    (output / "active.txt").write_text(ACTIVE_VERSION, encoding="utf-8")
    print(f"active version: {ACTIVE_VERSION}")
    return accuracies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Nebula demo iris models")
    parser.add_argument("--output", default="model/artifacts", help="Artifact root directory")
    args = parser.parse_args()
    train_all(args.output)
