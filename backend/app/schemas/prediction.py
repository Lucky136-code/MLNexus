"""Pydantic schemas for model explainability and live prediction API."""

from typing import Any, Optional
from pydantic import BaseModel, Field


class SinglePredictionRequest(BaseModel):
    features: dict[str, Any] = Field(..., description="Raw feature values keyed by column name")
    include_explanation: bool = True


class SinglePredictionResponse(BaseModel):
    run_id: str
    model_name: str
    task_type: str
    prediction: Any
    probabilities: Optional[dict[str, float]] = None
    local_explanation: Optional[list[dict[str, Any]]] = None


class BatchPredictionResponse(BaseModel):
    run_id: str
    model_name: str
    task_type: str
    n_rows: int
    predictions: list[Any]
    probabilities: Optional[list[dict[str, float]]] = None


class ModelExplainResponse(BaseModel):
    run_id: str
    model_name: str
    task_type: str
    explainability: dict[str, Any]
