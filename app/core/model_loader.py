"""Abstract model loader with a scikit-learn implementation.

Artifacts are joblib bundles: {"model", "classes", "version", "accuracy", ...}.
The ABC keeps serving model-agnostic (ONNX/TF loaders can be added later).
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float] | None = None


class ModelLoader(ABC):
    def __init__(self, artifact_path: str | Path):
        self.artifact_path = Path(artifact_path)

    @abstractmethod
    def load(self) -> None:
        """Load the artifact into memory."""

    @abstractmethod
    def predict(self, features: list[float]) -> Prediction:
        """Run inference on one feature vector."""


class SklearnLoader(ModelLoader):
    def __init__(self, artifact_path: str | Path):
        super().__init__(artifact_path)
        self._model: Any = None
        self._classes: list[str] = []

    def load(self) -> None:
        bundle = joblib.load(self.artifact_path)
        self._model = bundle["model"]
        self._classes = list(bundle.get("classes", getattr(self._model, "classes_", [])))
        if not self._classes and hasattr(self._model, "classes_"):
            self._classes = [str(c) for c in self._model.classes_]
        if self._model is None:
            raise ValueError(f"Artifact {self.artifact_path} contains no model")

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def predict(self, features: list[float]) -> Prediction:
        if self._model is None:
            self.load()
        label = self._model.predict([features])[0]
        confidence = 0.0
        probabilities: dict[str, float] | None = None
        if hasattr(self._model, "predict_proba"):
            proba = self._model.predict_proba([features])[0]
            confidence = float(max(proba))
            classes = self._classes or [str(c) for c in self._model.classes_]
            probabilities = {
                str(cls): float(prob) for cls, prob in zip(classes, proba, strict=False)
            }
        return Prediction(label=str(label), confidence=confidence, probabilities=probabilities)
