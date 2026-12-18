"""Module 7: Budget-controlled hyperparameter optimization (Optuna) on training folds."""

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import cross_val_score

from app.core.config import RANDOM_STATE
from app.ml.evaluator import (
    evaluate_classification,
    evaluate_regression,
    is_higher_better,
    selection_score,
    sort_candidates,
)
from app.ml.registry import AlgorithmSpec
from app.ml.trainer import (
    _cv_scoring_key,
    build_cv_splitter,
    build_model_pipeline,
    evaluate_cv,
    resolve_imbalance_strategy,
)

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:
    HAS_OPTUNA = False


def _sample_params(trial, space: dict[str, tuple]) -> dict[str, Any]:
    params: dict[str, Any] = {}
    for name, cfg in space.items():
        kind = cfg[0]
        if kind == "int":
            low, high = int(cfg[1]), int(cfg[2])
            if low <= high:
                params[name] = trial.suggest_int(name, low, high)
        elif kind == "float":
            params[name] = trial.suggest_float(name, float(cfg[1]), float(cfg[2]))
        elif kind == "float_log":
            params[name] = trial.suggest_float(name, float(cfg[1]), float(cfg[2]), log=True)
        elif kind == "categorical":
            params[name] = trial.suggest_categorical(name, list(cfg[1]))
    return params


def optimize_top_candidates(
    candidates: list[dict[str, Any]],
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    task_type: str,
    optimization_metric: str,
    cv_folds: int = 3,
    n_trials: int = 12,
    top_k: int = 2,
    handle_imbalance: bool = True,
    scaler_type: str = "auto",
    use_polynomial: bool = False,
    clip_outliers: bool = True,
) -> list[dict[str, Any]]:
    """
    Tune the top-k preliminary candidates using Optuna strictly on X_train/y_train CV folds.
    Accepts tuned hyperparameters strictly by CV improvement (no X_test selection bias).
    """
    if not HAS_OPTUNA or not candidates or ("classification" not in task_type and task_type != "regression"):
        return candidates

    is_clf = "classification" in task_type
    higher_better = is_higher_better(optimization_metric)
    cv_key = _cv_scoring_key(task_type, optimization_metric)
    cv_splitter = build_cv_splitter(y_train, task_type, cv_folds, len(X_train))
    if cv_splitter is None:
        return candidates

    use_smote, class_weight = resolve_imbalance_strategy(y_train, task_type, handle_imbalance)

    updated = list(candidates)
    for idx in range(min(top_k, len(updated))):
        entry = updated[idx]
        spec: AlgorithmSpec = entry["spec"]
        if not spec.search_space:
            continue

        t0 = time.perf_counter()

        def objective(trial):
            params = _sample_params(trial, spec.search_space)
            est = spec.builder(cw=class_weight if spec.supports_class_weight else None) if is_clf else spec.builder()
            est.set_params(**params)
            pipe = build_model_pipeline(
                X_train,
                spec,
                use_polynomial=use_polynomial,
                scaler_type=scaler_type,
                clip_outliers=clip_outliers,
                use_smote=use_smote,
                class_weight=class_weight,
                estimator_override=est,
            )
            scores = cross_val_score(pipe, X_train, y_train, cv=cv_splitter, scoring=cv_key, n_jobs=1)
            val = float(np.mean(scores))
            return -val if cv_key.startswith("neg_") else val

        try:
            direction = "maximize" if higher_better else "minimize"
            study = optuna.create_study(
                direction=direction,
                sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
            )
            study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

            best_params = study.best_params
            best_est = spec.builder(cw=class_weight if spec.supports_class_weight else None) if is_clf else spec.builder()
            best_est.set_params(**best_params)

            tuned_pipe = build_model_pipeline(
                X_train,
                spec,
                use_polynomial=use_polynomial,
                scaler_type=scaler_type,
                clip_outliers=clip_outliers,
                use_smote=use_smote,
                class_weight=class_weight,
                estimator_override=best_est,
            )

            tuned_cv = evaluate_cv(tuned_pipe, X_train, y_train, cv_splitter, cv_key)
            if tuned_cv is None:
                continue

            baseline_cv_mean = selection_score(entry)
            tuned_cv_mean = float(tuned_cv["mean"])
            improved = (tuned_cv_mean >= baseline_cv_mean) if higher_better else (tuned_cv_mean <= baseline_cv_mean)
            if not improved:
                continue

            tuned_pipe.fit(X_train, y_train)
            elapsed = round(entry["train_time_sec"] + (time.perf_counter() - t0), 3)

            if is_clf:
                metrics, primary_val, diagnostics = evaluate_classification(
                    tuned_pipe, X_train, y_train, X_test, y_test, optimization_metric
                )
            else:
                metrics, primary_val, diagnostics = evaluate_regression(
                    tuned_pipe, X_train, y_train, X_test, y_test, optimization_metric
                )

            updated[idx] = {
                **entry,
                "pipeline": tuned_pipe,
                "primary_score": primary_val,
                "cv_scores": tuned_cv,
                "metrics": metrics,
                "best_params": best_params,
                "train_time_sec": elapsed,
                "diagnostics": diagnostics,
                "tuned": True,
            }
        except Exception:
            continue

    return sort_candidates(updated, optimization_metric)
