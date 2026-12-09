"""Pydantic response models."""
from pydantic import BaseModel, Field


class ClassInfo(BaseModel):
    label: str
    display_name: str


class Prediction(ClassInfo):
    confidence: float = Field(ge=0, le=1)


class PredictResponse(Prediction):
    top_k: list[Prediction]
    inference_time_ms: float


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str | None = None
    model_name: str | None = None
    num_classes: int | None = None


class ClassesResponse(BaseModel):
    count: int
    classes: list[ClassInfo]
