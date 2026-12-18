"""Pydantic schemas for AutoML experiments, job status, and leaderboards."""

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ExperimentRunRequest(BaseModel):
    dataset_id: str
    use_cleaned: bool = True
    target_col: Optional[str] = None
    task_type: Optional[Literal[
        "auto",
        "binary_classification",
        "multiclass_classification",
        "regression",
        "clustering",
        "anomaly_detection",
    ]] = "auto"
    optimization_metric: Optional[str] = None
    selection_mode: Literal["intelligent", "exhaustive", "hybrid"] = "hybrid"
    test_size: float = Field(default=0.2, ge=0.1, le=0.4)
    cv_folds: int = Field(default=3, ge=2, le=10)
    enable_tuning: bool = True
    tuning_trials: int = Field(default=12, ge=3, le=60)
    top_k_to_tune: int = Field(default=2, ge=1, le=5)
    exclude_columns: list[str] = Field(default_factory=list)
    use_polynomial_features: bool = False
    handle_imbalance: bool = True
    scaler_type: Literal["auto", "standard", "robust", "minmax"] = "auto"
    clip_outliers: Optional[bool] = None


class ExperimentLaunchResponse(BaseModel):
    experiment_id: str
    status: str
    task_type: str
    optimization_metric: str
    message: str


class ExperimentStatusResponse(BaseModel):
    experiment_id: str
    dataset_id: str
    status: str
    progress: int
    current_stage: str
    task_type: str
    optimization_metric: str
    error_message: Optional[str] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class ModelRunSummary(BaseModel):
    id: str
    model_name: str
    family: str
    primary_score: float
    metrics: dict[str, Any]
    cv_scores: Optional[dict[str, Any]] = None
    best_params: Optional[dict[str, Any]] = None
    train_time_sec: float
    is_winner: bool
    tuned: bool


class ExperimentResultsResponse(BaseModel):
    experiment_id: str
    dataset_id: str
    target_col: Optional[str]
    task_type: str
    optimization_metric: str
    status: str
    selection_reasoning: dict[str, Any]
    winner: Optional[ModelRunSummary] = None
    leaderboard: list[ModelRunSummary]
    explainability: Optional[dict[str, Any]] = None
    diagnostics: Optional[dict[str, Any]] = None
    summary: Optional[dict[str, Any]] = None
