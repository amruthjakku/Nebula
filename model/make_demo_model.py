"""Train a tiny demo CPU-band model and write it to ``model/samples/``.

Usage (from the repo root)::

    .venv\\Scripts\\python.exe model\\make_demo_model.py

Reads ``data/datacenter_workload_300s.csv`` when usable. The current-CPU
label is derived as a low/medium/high band (<0.33 / <0.66 / otherwise) from a
``cpu`` / ``cpu_utilization``-like column when one exists; this dataset
instead ships the precomputed ``load_class`` band, which is used directly.
Features are ``cpu_lag3, cpu_lag2, cpu_lag1, mem_lag1`` when present, else
the first four other numeric columns. If the CSV is missing/unusable, falls
back to synthetic data labelled by a simple rule on the lag features.

Outputs (``model/samples/`` is tracked on purpose, unlike the gitignored
``model/artifacts/``)::

    tiny_cpu_model.joblib  bundle {"model", "classes", "version", "accuracy"}
    meta.json              version / accuracy / feature names / sample input
"""

import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "datacenter_workload_300s.csv"
OUTPUT_DIR = ROOT / "model" / "samples"
BUNDLE_PATH = OUTPUT_DIR / "tiny_cpu_model.joblib"
META_PATH = OUTPUT_DIR / "meta.json"

PREFERRED_FEATURES = ["cpu_lag3", "cpu_lag2", "cpu_lag1", "mem_lag1"]
CURRENT_CPU_COLUMNS = ["cpu_utilization", "current_cpu", "cpu_current", "cpu", "utilization"]
BAND_LABELS = ("low", "medium", "high")


def band(value: float) -> str:
    """Map a CPU utilization value to its low/medium/high band."""
    if value > 1.5:  # percent-scale (0-100) rather than fraction (0-1)
        value = value / 100.0
    if value < 0.33:
        return "low"
    if value < 0.66:
        return "medium"
    return "high"


def _numeric(row: dict, column: str) -> float | None:
    try:
        value = float(row.get(column, ""))
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def load_real() -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Load features/labels from the workload CSV, or None if unusable."""
    if not CSV_PATH.is_file():
        return None
    with open(CSV_PATH, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        columns = [c.strip() for c in (reader.fieldnames or []) if c and c.strip()]
        rows = list(reader)
    if len(columns) < 2 or not rows:
        return None

    by_lower = {c.lower(): c for c in columns}

    label_column: str | None = None
    labels: list[str] = []
    current_cpu = next((by_lower[k] for k in CURRENT_CPU_COLUMNS if k in by_lower), None)
    if current_cpu is not None:
        label_column = current_cpu
        for row in rows:
            value = _numeric(row, current_cpu)
            labels.append(band(value) if value is not None else "")
    elif "load_class" in by_lower:
        # The bundled dataset's precomputed band for the current step.
        label_column = by_lower["load_class"]
        for row in rows:
            value = (row.get(label_column) or "").strip().lower()
            labels.append(value if value in BAND_LABELS else "")
    elif "cpu_lag1" in by_lower:
        label_column = by_lower["cpu_lag1"]
        for row in rows:
            value = _numeric(row, label_column)
            labels.append(band(value) if value is not None else "")
    else:
        return None

    # Preferred lag features first (minus the label column), then any other
    # numeric columns in file order, until we have four features.
    feature_names: list[str] = []
    for candidate in PREFERRED_FEATURES + columns:
        column = by_lower.get(candidate.lower(), candidate)
        if column == label_column or column in feature_names:
            continue
        if all(_numeric(row, column) is not None for row in rows):
            feature_names.append(column)
        if len(feature_names) == 4:
            break
    if len(feature_names) < 4:
        return None

    X_rows: list[list[float]] = []
    y_rows: list[str] = []
    for row, label in zip(rows, labels, strict=True):
        values = [_numeric(row, c) for c in feature_names]
        if label and all(v is not None for v in values):
            X_rows.append([float(v) for v in values if v is not None])
            y_rows.append(label)
    if len(X_rows) < 20 or len(set(y_rows)) < 2:
        return None
    return np.asarray(X_rows, dtype=float), np.asarray(y_rows), feature_names


def load_synthetic() -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fallback: 300 rows, label = band of the mean of the three CPU lags."""
    rng = np.random.default_rng(42)
    X = rng.random((300, 4))
    y = np.asarray([band(float(v)) for v in X[:, :3].mean(axis=1)])
    return X, y, list(PREFERRED_FEATURES)


def main() -> None:
    try:
        loaded = load_real()
    except Exception as exc:  # unreadable/malformed CSV -> synthetic fallback
        print(f"CSV unusable ({exc!r}); using synthetic data")
        loaded = None
    if loaded is None:
        print(f"CSV unusable or missing ({CSV_PATH}); using synthetic data")
        loaded = load_synthetic()
    X, y, feature_names = loaded

    _, counts = np.unique(y, return_counts=True)
    stratify = y if len(counts) > 1 and int(counts.min()) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )
    model = DecisionTreeClassifier(max_depth=3, random_state=42)
    model.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_test, model.predict(X_test)))
    classes = [str(c) for c in model.classes_]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"model": model, "classes": classes, "version": "demo", "accuracy": accuracy},
        BUNDLE_PATH,
        compress=3,
    )
    meta = {
        "version": "demo",
        "accuracy": accuracy,
        "feature_count": 4,
        "feature_names": feature_names,
        "sample_input": [float(v) for v in X[0]],
        "classes": classes,
    }
    META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    size = BUNDLE_PATH.stat().st_size
    print(
        f"wrote {BUNDLE_PATH} size={size} bytes ({size / 1024:.1f} KiB) "
        f"accuracy={accuracy:.4f} features={feature_names} classes={classes}"
    )
    print(f"wrote {META_PATH}")


if __name__ == "__main__":
    main()
