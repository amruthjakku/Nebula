"""Request/response schemas for the prediction API."""

from pydantic import BaseModel, Field, field_validator

FEATURE_COUNT = 4  # [cpu_lag3, cpu_lag2, cpu_lag1, mem_lag1] for the workload model


class PredictionRequest(BaseModel):
    features: list[float] = Field(
        ...,
        description=(
            "Feature vector: [cpu_lag3, cpu_lag2, cpu_lag1, mem_lag1] — recent "
            "CPU utilization (three intervals) plus memory utilization."
        ),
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
    prediction_id: int | None = Field(
        default=None, description="Use with POST /feedback to report the true label."
    )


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


class FeedbackRequest(BaseModel):
    prediction_id: int = Field(..., ge=1)
    actual_label: str = Field(..., min_length=1, max_length=200)


class FeedbackResponse(BaseModel):
    id: int
    model_version: str | None = None
    predicted_label: str | None = None
    actual_label: str
    correct: bool
    accuracy: float | None = None


class ApiKeyCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    quota_per_minute: int = Field(default=60, ge=0, le=100000)


class ApiKeyInfo(BaseModel):
    id: int
    name: str
    quota_per_minute: int
    is_active: bool
    created_at: str | None = None
    last_used_at: str | None = None


class ApiKeyCreated(ApiKeyInfo):
    key: str = Field(..., description="Shown once; store it securely.")
