"""Request/response schemas for the prediction API."""

from pydantic import BaseModel, Field, field_validator

FEATURE_COUNT = 4  # iris: sepal length/width, petal length/width


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        description="Feature vector (iris: 4 floats).",
        min_length=FEATURE_COUNT,
        max_length=FEATURE_COUNT,
    )
    model_version: str | None = Field(
        default=None,
        description="Optional explicit model version; defaults to the active version.",
    )

    @field_validator("features")
    @classmethod
    def _finite(cls, value: list[float]) -> list[float]:
        for item in value:
            if item != item or item in (float("inf"), float("-inf")):
                raise ValueError("features must be finite numbers")
        return value


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    model_version: str
    cache_hit: bool
    latency_ms: float


class ModelVersionInfo(BaseModel):
    version: str
    is_active: bool
    accuracy: float | None = None
    artifact_path: str


class ActivateRequest(BaseModel):
    version: str


class ActivateResponse(BaseModel):
    active_version: str
    previous_version: str | None = None
