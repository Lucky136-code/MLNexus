"""Pydantic schemas for dataset upload, profiling, quality scoring, and cleaning."""

from datetime import datetime
from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


class ColumnProfile(BaseModel):
    name: str
    inferred_type: Literal["numeric", "categorical", "datetime", "text", "id", "constant"]
    pandas_dtype: str
    missing_count: int
    missing_pct: float
    unique_count: int
    cardinality_ratio: float
    outlier_count: int = 0
    outlier_pct: float = 0.0
    skewness: Optional[float] = None
    sample_values: list[Any] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)


class QualityReport(BaseModel):
    score: float
    grade: str
    missing_pct: float
    duplicate_rows: int
    duplicate_pct: float
    outlier_pct: float
    constant_columns: list[str]
    id_columns: list[str]
    datetime_columns: list[str]
    high_cardinality_columns: list[str]
    leakage_warnings: list[str]
    imbalance_warning: Optional[str] = None
    recommended_task: str
    recommended_target: Optional[str] = None


class CleaningPlanRequest(BaseModel):
    drop_duplicates: bool = True
    drop_constant_columns: bool = True
    drop_columns: list[str] = Field(default_factory=list)
    coerce_numeric_strings: bool = True
    outlier_strategy: Literal["none", "clip_iqr", "remove_iqr"] = "clip_iqr"
    impute_strategy: Literal["none", "preview_only"] = "none"


class CleaningActionItem(BaseModel):
    action: str
    target: str
    detail: str


class CleaningResponse(BaseModel):
    cleaning_run_id: str
    dataset_id: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    quality_score_after: float
    actions_applied: list[CleaningActionItem]
    profile: dict[str, Any]


class DatasetUploadResponse(BaseModel):
    id: str
    filename: str
    n_rows: int
    n_cols: int
    quality_score: float
    preview: list[dict[str, Any]]
    profile: dict[str, Any]
    suggested_cleaning: CleaningPlanRequest
    created_at: datetime


class DatasetSummary(BaseModel):
    id: str
    filename: str
    n_rows: int
    n_cols: int
    quality_score: float
    has_cleaned_version: bool
    created_at: datetime
