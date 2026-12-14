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
    current_replicas: int = Field(
        default=1,
        ge=1,
        le=1000,
        description="Replicas currently serving this workload (for the scaling advice).",
    )
    model_id: int | None = Field(
        default=None,
        description="Uploaded-model id (developer portal). Overrides built-in routing.",
    )

    @field_validator("features")
    @classmethod
    def _finite(cls, value: list[float]) -> list[float]:
        for item in value:
            if item != item or item in (float("inf"), float("-inf")):
                raise ValueError("features must be finite numbers")
        return value


class Forecast(BaseModel):
    predicted_cpu: float
    predicted_cpu_pct: float
    trend: float
    action: str
    recommended_replicas: int
    current_replicas: int
    target_utilization: float
    reason: str
    method: str


class PredictionResponse(BaseModel):
    label: str
    confidence: float
    model_version: str
    cache_hit: bool
    latency_ms: float
    prediction_id: int | None = Field(
        default=None, description="Use with POST /feedback to report the true label."
    )
    canary: bool = Field(default=False, description="Served by the canary version.")
    forecast: Forecast | None = Field(
        default=None, description="Numeric CPU forecast + advisory replica count."
    )
    model_id: int | None = Field(
        default=None, description="Uploaded-model id when served by a portal model."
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


class AdminLogin(BaseModel):
    username: str | None = Field(default=None, max_length=64)
    password: str = Field(..., min_length=1)


class UserRegister(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)


class UserLogin(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class MintKeyRequest(BaseModel):
    name: str | None = Field(default=None, max_length=80)
    quota_per_minute: int | None = Field(default=None, ge=1, le=1000)


class CanaryRequest(BaseModel):
    version: str = Field(..., min_length=1)
    weight: int = Field(default=10, ge=1, le=100)
