"""Module 8: Multi-metric evaluation, overfitting checks, and leaderboard ranking."""

from typing import Any, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    calinski_harabasz_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    silhouette_score,
)

LOWER_IS_BETTER = {"rmse", "mae", "mape", "davies_bouldin"}


def is_higher_better(metric_name: str) -> bool:
    return metric_name not in LOWER_IS_BETTER


def selection_score(entry: dict[str, Any]) -> float:
    """Return CV mean score for unbiased model ranking, falling back to primary_score when CV is absent."""
    cv = entry.get("cv_scores")
    if isinstance(cv, dict) and cv.get("mean") is not None:
        return float(cv["mean"])
    return float(entry["primary_score"])


def sort_candidates(candidates: list[dict[str, Any]], optimization_metric: str) -> list[dict[str, Any]]:
    """Sort candidate results by CV selection score (or primary_score if unsupervised/no CV)."""
    reverse = is_higher_better(optimization_metric)
    return sorted(candidates, key=selection_score, reverse=reverse)


def evaluate_classification(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    primary_metric: str,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Evaluate classification model on train & test splits and return metrics + confusion matrix."""
    y_pred_test = model.predict(X_test)
    y_pred_train = model.predict(X_train)

    acc = float(accuracy_score(y_test, y_pred_test))
    train_acc = float(accuracy_score(y_train, y_pred_train))
    prec = float(precision_score(y_test, y_pred_test, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred_test, average="weighted", zero_division=0))
    f1_w = float(f1_score(y_test, y_pred_test, average="weighted", zero_division=0))
    f1_m = float(f1_score(y_test, y_pred_test, average="macro", zero_division=0))

    roc_auc: Optional[float] = None
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X_test)
            if probs.shape[1] == 2:
                roc_auc = float(roc_auc_score(y_test, probs[:, 1]))
            else:
                roc_auc = float(roc_auc_score(y_test, probs, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc = None

    metrics = {
        "accuracy": round(acc, 4),
        "train_accuracy": round(train_acc, 4),
        "overfit_gap": round(train_acc - acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_weighted": round(f1_w, 4),
        "f1_macro": round(f1_m, 4),
        "roc_auc": round(roc_auc, 4) if roc_auc is not None else None,
    }

    primary_val = metrics.get(primary_metric)
    if primary_val is None:
        primary_val = metrics["f1_weighted"]

    cm = confusion_matrix(y_test, y_pred_test).tolist()
    diagnostics = {
        "confusion_matrix": cm,
        "y_pred": [int(v) for v in np.asarray(y_pred_test).tolist()],
    }
    return metrics, float(primary_val), diagnostics


def evaluate_regression(
    model,
    X_train,
    y_train,
    X_test,
    y_test,
    primary_metric: str,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Evaluate regression model on train & test splits and return metrics + residual arrays."""
    y_pred_test = np.asarray(model.predict(X_test), dtype=float)
    y_pred_train = np.asarray(model.predict(X_train), dtype=float)
    y_true = np.asarray(y_test, dtype=float)

    r2 = float(r2_score(y_true, y_pred_test))
    train_r2 = float(r2_score(y_train, y_pred_train))
    mae = float(mean_absolute_error(y_true, y_pred_test))
    mse = float(mean_squared_error(y_true, y_pred_test))
    rmse = float(np.sqrt(mse))
    try:
        mape = float(mean_absolute_percentage_error(y_true, y_pred_test))
    except Exception:
        mape = 0.0

    metrics = {
        "r2": round(r2, 4),
        "train_r2": round(train_r2, 4),
        "overfit_gap": round(train_r2 - r2, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 4),
    }

    primary_val = metrics.get(primary_metric, metrics["r2"])
    sample_idx = np.linspace(0, len(y_true) - 1, min(250, len(y_true)), dtype=int)
    residuals = (y_true[sample_idx] - y_pred_test[sample_idx]).round(4).tolist()
    diagnostics = {
        "actual_sample": y_true[sample_idx].round(4).tolist(),
        "predicted_sample": y_pred_test[sample_idx].round(4).tolist(),
        "residuals_sample": residuals,
    }
    return metrics, float(primary_val), diagnostics


def evaluate_unsupervised(
    X_transformed: np.ndarray,
    labels: np.ndarray,
    primary_metric: str,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Evaluate clustering or anomaly detection labels and compute 2D PCA coordinates."""
    unique_labels = set(np.asarray(labels).tolist())
    valid_labels = [l for l in unique_labels if l != -1]
    n_clusters = len(valid_labels)

    sil: Optional[float] = None
    ch: Optional[float] = None
    db: Optional[float] = None

    if len(unique_labels) >= 2 and len(unique_labels) < len(X_transformed):
        try:
            sil = round(float(silhouette_score(X_transformed, labels)), 4)
        except Exception:
            sil = None
        try:
            ch = round(float(calinski_harabasz_score(X_transformed, labels)), 2)
        except Exception:
            ch = None
        try:
            db = round(float(davies_bouldin_score(X_transformed, labels)), 4)
        except Exception:
            db = None

    metrics = {
        "silhouette": sil if sil is not None else -1.0,
        "calinski_harabasz": ch,
        "davies_bouldin": db,
        "n_clusters": n_clusters,
        "n_outliers": int(np.sum(np.asarray(labels) == -1)),
    }

    primary_val = metrics.get(primary_metric)
    if primary_val is None:
        primary_val = metrics["silhouette"]

    pca_coords: list[list[float]] = []
    if X_transformed.shape[1] >= 2 and len(X_transformed) >= 3:
        coords = PCA(n_components=2, random_state=42).fit_transform(X_transformed[:500])
        pca_coords = np.round(coords, 4).tolist()

    diagnostics = {
        "pca_2d": pca_coords,
        "labels_sample": [int(v) for v in np.asarray(labels)[:500].tolist()],
    }
    return metrics, float(primary_val), diagnostics
