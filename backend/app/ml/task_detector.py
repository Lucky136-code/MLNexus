"""Module 4: Automatic ML task detection and default metric selection."""

from typing import Optional
import pandas as pd

from app.core.exceptions import DatasetValidationError

DEFAULT_METRICS = {
    "binary_classification": "f1_weighted",
    "multiclass_classification": "f1_weighted",
    "regression": "r2",
    "clustering": "silhouette",
    "anomaly_detection": "silhouette",
}

ALLOWED_METRICS = {
    "binary_classification": {"f1_weighted", "f1_macro", "accuracy", "roc_auc", "precision", "recall"},
    "multiclass_classification": {"f1_weighted", "f1_macro", "accuracy", "precision", "recall"},
    "regression": {"r2", "rmse", "mae", "mape"},
    "clustering": {"silhouette", "calinski_harabasz", "davies_bouldin"},
    "anomaly_detection": {"silhouette"},
}


def detect_task(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    requested_task: Optional[str] = "auto",
) -> tuple[str, str, str]:
    """
    Determine the ML task type, optimization metric, and reasoning string.
    Returns (task_type, optimization_metric, reason).
    """
    if requested_task and requested_task != "auto":
        if requested_task in ("clustering", "anomaly_detection"):
            return requested_task, DEFAULT_METRICS[requested_task], f"User explicitly selected {requested_task}."
        if not target_col or target_col not in df.columns:
            raise DatasetValidationError(f"Supervised task '{requested_task}' requires a valid target column.")
        return requested_task, DEFAULT_METRICS[requested_task], f"User explicitly selected {requested_task} on '{target_col}'."

    if not target_col or target_col not in df.columns:
        return "clustering", DEFAULT_METRICS["clustering"], "No target column selected; defaulting to unsupervised clustering."

    target_series = df[target_col].dropna()
    if target_series.empty:
        raise DatasetValidationError(f"Target column '{target_col}' contains only missing values.")

    n_unique = target_series.nunique()
    if n_unique < 2:
        raise DatasetValidationError(f"Target column '{target_col}' has fewer than 2 unique values.")

    if pd.api.types.is_numeric_dtype(target_series) and not pd.api.types.is_bool_dtype(target_series):
        if n_unique <= 15 and pd.api.types.is_integer_dtype(target_series):
            task = "binary_classification" if n_unique == 2 else "multiclass_classification"
            reason = f"Integer target '{target_col}' has {n_unique} discrete classes."
        else:
            task = "regression"
            reason = f"Numeric continuous target '{target_col}' with {n_unique} unique values."
    else:
        task = "binary_classification" if n_unique == 2 else "multiclass_classification"
        reason = f"Categorical target '{target_col}' with {n_unique} unique classes."

    return task, DEFAULT_METRICS[task], reason


def resolve_metric(task_type: str, requested_metric: Optional[str]) -> str:
    """Validate or fall back to the default metric for the detected task."""
    if requested_metric and requested_metric in ALLOWED_METRICS.get(task_type, set()):
        return requested_metric
    return DEFAULT_METRICS[task_type]
