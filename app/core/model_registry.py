"""Filesystem-backed model registry with activation / rollback.

Layout under ``artifacts_dir``::

    <version>/model.joblib     (bundle written by model/train.py)
    <version>/meta.json        {"version", "accuracy", "artifact_path", ...}
    active.txt                 (shared pointer naming the active version)

``active.txt`` is re-read on every lookup so an activation performed on one
replica propagates to all replicas sharing the volume (docker-compose volume
/ Kubernetes PVC) within one request — activation is effectively
zero-downtime. Loaded models are cached per version.
"""

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

from app.core.model_loader import ModelLoader, SklearnLoader


@dataclass
class ModelVersion:
    version: str
    artifact_path: str
    accuracy: float | None = None
    is_active: bool = False
    dataset_name: str | None = None
    dataset_hash: str | None = None
    git_sha: str | None = None
    params: dict | None = None
    baseline: dict | None = None
    created_by: str | None = None


class ModelRegistry:
    def __init__(self, artifacts_dir: str | Path):
        self.artifacts_dir = Path(artifacts_dir)
        self._lock = threading.Lock()
        self._loaders: dict[str, ModelLoader] = {}

    # -- discovery -------------------------------------------------------
    def _discover(self) -> dict[str, ModelVersion]:
        versions: dict[str, ModelVersion] = {}
        if not self.artifacts_dir.exists():
            return versions
        for meta_file in sorted(self.artifacts_dir.glob("*/meta.json")):
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            version = meta.get("version") or meta_file.parent.name
            raw_path = meta.get("artifact_path") or "model.joblib"
            candidate = Path(raw_path)
            if not candidate.is_absolute():
                candidate = self.artifacts_dir / candidate
            if not candidate.exists():
                # Relocated artifacts (e.g. meta written in a build stage with
                # absolute /build/... paths): fall back to <version>/model.joblib.
                candidate = meta_file.parent / "model.joblib"
            versions[version] = ModelVersion(
                version=version,
                artifact_path=str(candidate),
                accuracy=meta.get("accuracy"),
                dataset_name=meta.get("dataset_name"),
                dataset_hash=meta.get("dataset_hash"),
                git_sha=meta.get("git_sha")
                or os.getenv("GIT_SHA")
                or os.getenv("RENDER_GIT_COMMIT"),
                params=meta.get("params"),
                baseline=meta.get("baseline"),
                created_by=meta.get("created_by"),
            )
        # Flat-file fallback: <version>.joblib directly under artifacts_dir.
        for artifact in sorted(self.artifacts_dir.glob("*.joblib")):
            versions.setdefault(
                artifact.stem,
                ModelVersion(version=artifact.stem, artifact_path=str(artifact)),
            )
        return versions

    def list_versions(self) -> list[ModelVersion]:
        active = self.get_active_version()
        versions = list(self._discover().values())
        for v in versions:
            v.is_active = v.version == active
        versions.sort(key=lambda v: v.version)
        return versions

    # -- active pointer --------------------------------------------------
    def get_active_version(self) -> str:
        pointer = self.artifacts_dir / "active.txt"
        if pointer.exists():
            version = pointer.read_text(encoding="utf-8").strip()
            if version:
                return version
        versions = self._discover()
        if not versions:
            raise FileNotFoundError(
                f"No model artifacts found under {self.artifacts_dir}. "
                "Run `python model/train.py` first."
            )
        return sorted(versions)[-1]  # newest version wins when no pointer exists

    def activate(self, version: str) -> tuple[str, str | None]:
        """Switch the active version. Returns (new_active, previous_active)."""
        with self._lock:
            if version not in self._discover():
                raise ValueError(f"Unknown model version: {version!r}")
            try:
                previous = self.get_active_version()
            except FileNotFoundError:
                previous = None
            self.artifacts_dir.mkdir(parents=True, exist_ok=True)
            (self.artifacts_dir / "active.txt").write_text(version, encoding="utf-8")
            return version, previous

    # -- loading ---------------------------------------------------------
    def get_baseline(self, version: str | None = None) -> dict | None:
        resolved = version or self.get_active_version()
        return self._discover().get(resolved, ModelVersion(resolved, "")).baseline

    def force_active_local(self, version: str) -> None:
        """Align the local pointer with the database's authoritative version."""
        if version not in self._discover():
            return
        self.artifacts_dir.mkdir(parents=True, exist_ok=True)
        (self.artifacts_dir / "active.txt").write_text(version, encoding="utf-8")

    def get_loader(self, version: str | None = None) -> ModelLoader:
        resolved = version or self.get_active_version()
        with self._lock:
            loader = self._loaders.get(resolved)
            if loader is None:
                versions = self._discover()
                if resolved not in versions:
                    raise ValueError(f"Unknown model version: {resolved!r}")
                loader = SklearnLoader(versions[resolved].artifact_path)
                loader.load()
                self._loaders[resolved] = loader
            return loader
