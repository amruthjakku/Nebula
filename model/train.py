"""Train demo iris models and write versioned artifacts.

Produces two versions so activation/rollback can be demonstrated:
  v1 — RandomForest(100 trees, seed 42)
  v2 — RandomForest(200 trees, seed 42)   <- activated by default

Artifact layout (consumed by app.core.model_registry):
  <output>/<version>/model.joblib   bundle {model, classes, version, accuracy, ...}
  <output>/<version>/meta.json      {version, accuracy, artifact_path, params, feature_names,
                                     per_class_metrics, cv_accuracy, trained_at}
  <output>/active.txt               pointer to the active version

Run:  python model/train.py [--output model/artifacts] [--version v2] [--activate v2]
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import joblib
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import cross_val_score, train_test_split

VERSIONS = {
    "v1": {"n_estimators": 100, "random_state": 42, "max_depth": 4},
    "v2": {"n_estimators": 200, "random_state": 42, "max_depth": None},
}
ACTIVE_VERSION = "v2"


def _evaluate(model, X_test, y_test):
    """Return accuracy and per-class metrics for a fitted model."""
    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    per_class = {
        label: {
            "precision": float(m["precision"]),
            "recall": float(m["recall"]),
            "f1": float(m["f1-score"]),
            "support": int(m["support"]),
        }
        for label, m in report.items()
        if label not in ("accuracy", "macro avg", "weighted avg")
    }
    return accuracy, per_class


def train_one(version: str, output_dir: str | Path) -> dict:
    """Train a single configured version and write its artifacts.

    Returns the version meta dict (version, accuracy, artifact_path, ...).
    """
    if version not in VERSIONS:
        raise ValueError(f"Unknown model version: {version!r}. Available: {sorted(VERSIONS)}")

    params = VERSIONS[version]
    output = Path(output_dir)
    iris = load_iris()
    # Train on string class names so predictions return labels, not ints.
    y_names = iris.target_names[iris.target]
    X_train, X_test, y_train, y_test = train_test_split(
        iris.data, y_names, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(**params)
    model.fit(X_train, y_train)
    accuracy, per_class = _evaluate(model, X_test, y_test)

    # Cross-validated accuracy for robustness (model quality signal).
    cv_scores = cross_val_score(
        RandomForestClassifier(**params), iris.data, y_names, cv=3
    )
    cv_accuracy = float(cv_scores.mean())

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
        "cv_accuracy": cv_accuracy,
        # Relative to the artifacts root so images/volumes are relocatable.
        "artifact_path": f"{version}/model.joblib",
        "params": {k: str(v) for k, v in params.items()},
        "feature_names": list(iris.feature_names),
        "classes": [str(c) for c in model.classes_],
        "per_class_metrics": per_class,
        "trained_at": datetime.now(UTC).isoformat(),
    }
    (version_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"trained {version}: accuracy={accuracy:.3f} cv={cv_accuracy:.3f} -> {artifact_path}")
    return meta


def train_all(output_dir: str | Path) -> dict[str, float]:
    """Train every configured version; returns {version: accuracy}."""
    output = Path(output_dir)
    accuracies: dict[str, float] = {}
    for version in VERSIONS:
        meta = train_one(version, output)
        accuracies[version] = meta["accuracy"]

    output.mkdir(parents=True, exist_ok=True)
    (output / "active.txt").write_text(ACTIVE_VERSION, encoding="utf-8")
    print(f"active version: {ACTIVE_VERSION}")
    return accuracies


def activate(version: str, output_dir: str | Path) -> str:
    """Point active.txt at ``version``; returns the version activated."""
    if version not in VERSIONS:
        raise ValueError(f"Unknown model version: {version!r}. Available: {sorted(VERSIONS)}")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "active.txt").write_text(version, encoding="utf-8")
    print(f"active version: {version}")
    return version


def get_params(version: str) -> dict:
    """Return the trainer params for ``version`` without training.

    Lets callers (registry / admin UI) inspect version configs directly.
    """
    if version not in VERSIONS:
        raise ValueError(f"Unknown model version: {version!r}. Available: {sorted(VERSIONS)}")
    return dict(VERSIONS[version])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Nebula demo iris models")
    parser.add_argument(
        "--output", default="model/artifacts", help="Artifact root directory"
    )
    parser.add_argument(
        "--version",
        choices=sorted(VERSIONS),
        help="Train only this version (default: train all)",
    )
    parser.add_argument(
        "--activate",
        choices=sorted(VERSIONS),
        help="Set this version as active after training",
    )
    args = parser.parse_args()

    if args.version:
        train_one(args.version, args.output)
    else:
        train_all(args.output)

    if args.activate:
        activate(args.activate, args.output)
