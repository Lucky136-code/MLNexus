"""Module 6: Leakage-free pipeline training and cross-validation engine."""

import time
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline

from app.core.config import RANDOM_STATE
from app.ml.evaluator import (
    evaluate_classification,
    evaluate_regression,
    evaluate_unsupervised,
    sort_candidates,
)
from app.ml.feature_engineer import build_preprocessor
from app.ml.registry import AlgorithmSpec

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    HAS_IMBLEARN = True
except Exception:
    HAS_IMBLEARN = False


def build_model_pipeline(
    X_train: pd.DataFrame,
    spec: AlgorithmSpec,
    *,
    use_polynomial: bool = False,
    scaler_type: str = "auto",
    clip_outliers: bool = True,
    use_smote: bool = False,
    class_weight: Optional[str] = None,
    estimator_override: Any = None,
) -> Pipeline:
    """Assemble a leakage-safe Pipeline containing preprocessing, optional SMOTE, and estimator."""
    preprocessor, _ = build_preprocessor(
        X_train,
        requires_scaling=spec.requires_scaling,
        use_polynomial=use_polynomial,
        scaler_type=scaler_type,
        clip_outliers=clip_outliers,
    )

    if estimator_override is not None:
        estimator = estimator_override
    elif spec.task_group == "classification":
        estimator = spec.builder(cw=class_weight if spec.supports_class_weight else None)
    else:
        estimator = spec.builder()

    if use_smote and HAS_IMBLEARN and spec.task_group == "classification":
        return ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("model", estimator),
        ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", estimator),
    ])


def _cv_scoring_key(task_type: str, metric: str) -> str:
    mapping = {
        "f1_weighted": "f1_weighted",
        "f1_macro": "f1_macro",
        "accuracy": "accuracy",
        "precision": "precision_weighted",
        "recall": "recall_weighted",
        "roc_auc": "roc_auc_ovr_weighted" if task_type == "multiclass_classification" else "roc_auc",
        "r2": "r2",
        "rmse": "neg_root_mean_squared_error",
        "mae": "neg_mean_absolute_error",
        "mape": "neg_mean_absolute_percentage_error",
    }
    return mapping.get(metric, "f1_weighted" if "classification" in task_type else "r2")


def resolve_imbalance_strategy(
    y_train: np.ndarray,
    task_type: str,
    handle_imbalance: bool = True,
) -> tuple[bool, Optional[str]]:
    """Determine consistent class_weight and in-fold SMOTE settings from training labels."""
    if "classification" not in task_type or not handle_imbalance:
        return False, None
    counts = pd.Series(y_train).value_counts()
    min_count = int(counts.min())
    ratio = float(min_count / max(1, counts.max()))
    if ratio >= 0.35:
        return False, None
    use_smote = bool(HAS_IMBLEARN and ratio < 0.25 and min_count >= 6)
    return use_smote, "balanced"


def build_cv_splitter(
    y_train: np.ndarray,
    task_type: str,
    cv_folds: int,
    n_train: int,
):
    """Build StratifiedKFold for classification or KFold for regression on training rows."""
    if "classification" in task_type:
        min_class_count = int(pd.Series(y_train).value_counts().min())
        if min_class_count < 2:
            return None
        actual_folds = max(2, min(cv_folds, min_class_count))
        return StratifiedKFold(n_splits=actual_folds, shuffle=True, random_state=RANDOM_STATE)
    if n_train < 10:
        return None
    actual_folds = max(2, min(cv_folds, n_train // 3))
    return KFold(n_splits=actual_folds, shuffle=True, random_state=RANDOM_STATE)


def evaluate_cv(pipe, X_train: pd.DataFrame, y_train: np.ndarray, cv_splitter, cv_key: str) -> Optional[dict[str, Any]]:
    """Compute cross-validation mean, std, and fold scores strictly on training data."""
    if cv_splitter is None:
        return None
    try:
        raw_scores = cross_val_score(pipe, X_train, y_train, cv=cv_splitter, scoring=cv_key, n_jobs=1)
        if cv_key.startswith("neg_"):
            raw_scores = -raw_scores
        return {
            "mean": round(float(np.mean(raw_scores)), 4),
            "std": round(float(np.std(raw_scores)), 4),
            "folds": [round(float(s), 4) for s in raw_scores],
        }
    except Exception:
        return None


def train_supervised_candidates(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    specs: list[AlgorithmSpec],
    task_type: str,
    optimization_metric: str,
    cv_folds: int = 3,
    handle_imbalance: bool = True,
    scaler_type: str = "auto",
    use_polynomial: bool = False,
    clip_outliers: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Train and cross-validate supervised candidate pipelines, ranking by CV score."""
    is_clf = "classification" in task_type
    use_smote, class_weight = resolve_imbalance_strategy(y_train, task_type, handle_imbalance)
    cv_splitter = build_cv_splitter(y_train, task_type, cv_folds, len(X_train))

    cv_key = _cv_scoring_key(task_type, optimization_metric)
    results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    total = len(specs)

    for idx, spec in enumerate(specs, start=1):
        if progress_callback:
            progress_callback(idx, total, spec.name)

        t0 = time.perf_counter()
        try:
            pipe = build_model_pipeline(
                X_train,
                spec,
                use_polynomial=use_polynomial,
                scaler_type=scaler_type,
                clip_outliers=clip_outliers,
                use_smote=use_smote,
                class_weight=class_weight,
            )

            cv_summary = evaluate_cv(pipe, X_train, y_train, cv_splitter, cv_key)

            pipe.fit(X_train, y_train)
            elapsed = round(time.perf_counter() - t0, 3)

            if is_clf:
                metrics, primary_val, diagnostics = evaluate_classification(
                    pipe, X_train, y_train, X_test, y_test, optimization_metric
                )
            else:
                metrics, primary_val, diagnostics = evaluate_regression(
                    pipe, X_train, y_train, X_test, y_test, optimization_metric
                )

            results.append({
                "spec": spec,
                "model_name": spec.name,
                "family": spec.family,
                "pipeline": pipe,
                "primary_score": primary_val,
                "metrics": metrics,
                "cv_scores": cv_summary,
                "best_params": None,
                "train_time_sec": elapsed,
                "diagnostics": diagnostics,
                "tuned": False,
            })
        except Exception as exc:
            failed.append({"model_name": spec.name, "error": str(exc)})

    return sort_candidates(results, optimization_metric), failed


def train_unsupervised_candidates(
    X: pd.DataFrame,
    specs: list[AlgorithmSpec],
    optimization_metric: str,
    scaler_type: str = "auto",
    clip_outliers: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Train clustering or anomaly detection candidates on preprocessed features."""
    results: list[dict[str, Any]] = []
    failed: list[dict[str, str]] = []
    total = len(specs)

    for idx, spec in enumerate(specs, start=1):
        if progress_callback:
            progress_callback(idx, total, spec.name)

        t0 = time.perf_counter()
        try:
            preprocessor, _ = build_preprocessor(
                X, requires_scaling=True, scaler_type=scaler_type, clip_outliers=clip_outliers
            )
            X_proc = preprocessor.fit_transform(X)
            estimator = spec.builder()

            if hasattr(estimator, "fit_predict"):
                labels = estimator.fit_predict(X_proc)
            else:
                estimator.fit(X_proc)
                labels = estimator.predict(X_proc)

            elapsed = round(time.perf_counter() - t0, 3)
            metrics, primary_val, diagnostics = evaluate_unsupervised(X_proc, labels, optimization_metric)

            full_pipe = Pipeline([
                ("preprocessor", preprocessor),
                ("model", estimator),
            ])
            results.append({
                "spec": spec,
                "model_name": spec.name,
                "family": spec.family,
                "pipeline": full_pipe,
                "primary_score": primary_val,
                "metrics": metrics,
                "cv_scores": None,
                "best_params": None,
                "train_time_sec": elapsed,
                "diagnostics": diagnostics,
                "tuned": False,
            })
        except Exception as exc:
            failed.append({"model_name": spec.name, "error": str(exc)})

    return sort_candidates(results, optimization_metric), failed
