"""Module 5: Meta-feature extraction and intelligent algorithm selection engine."""

from typing import Any, Optional

import numpy as np
import pandas as pd

from app.ml.feature_engineer import split_feature_types
from app.ml.registry import AlgorithmSpec, get_algorithm_registry


def extract_meta_features(X: pd.DataFrame, y: Optional[pd.Series], task_type: str) -> dict[str, Any]:
    """Compute dataset meta-features used by the algorithm selection engine."""
    n_rows, n_cols = X.shape
    groups = split_feature_types(X)
    n_num = len(groups["numeric"])
    n_cat = len(groups["low_categorical"]) + len(groups["high_categorical"])
    n_dt = len(groups["datetime"])
    missing_ratio = round(float(X.isna().mean().mean()), 4) if n_cols > 0 else 0.0

    imbalance_ratio: Optional[float] = None
    n_classes = 2
    if y is not None and "classification" in task_type:
        counts = pd.Series(y).value_counts()
        n_classes = int(len(counts))
        if len(counts) >= 2 and counts.min() > 0:
            imbalance_ratio = round(float(counts.max() / counts.min()), 2)

    size_tier = "small" if n_rows < 500 else "medium" if n_rows < 5000 else "large"
    return {
        "n_rows": n_rows,
        "n_features": n_cols,
        "n_numeric": n_num,
        "n_categorical": n_cat,
        "n_datetime": n_dt,
        "cat_ratio": round(n_cat / max(1, n_cols), 3),
        "missing_ratio": missing_ratio,
        "imbalance_ratio": imbalance_ratio,
        "n_classes": n_classes,
        "high_dimensional": n_cols > max(30, n_rows * 0.25),
        "size_tier": size_tier,
    }


def _build_selection_reason(spec: AlgorithmSpec, meta: dict[str, Any], task_type: str) -> str:
    """Return a concise, dataset-specific justification grounded in extracted meta-features."""
    n_rows = meta["n_rows"]
    n_feat = meta["n_features"]
    imb = meta.get("imbalance_ratio")
    size = meta.get("size_tier", "medium")
    name = spec.name

    if "Lasso" in name or "Elastic" in name:
        return f"Regularized sparse weights prune collinear features ({n_feat} cols)."
    if "Ridge" in name or "Discriminant" in name:
        return f"L2-stabilized linear boundary guards against collinearity across {n_feat} features."
    if name in ("Logistic Regression", "Linear Regression"):
        return f"Fast interpretable linear baseline ({n_rows} rows, {n_feat} features)."
    if "Linear SVM" in name:
        return f"Max-margin linear hyperplane suited to scaled {n_feat}-feature space."
    if "SVM" in name or "SVR" in name:
        return f"Non-linear RBF kernel captures complex boundaries on {size} data ({n_rows} rows)."
    if "HistGradientBoosting" in name:
        return f"Histogram binning handles {n_rows} rows efficiently with low overhead."
    if spec.family == "Boosting":
        return f"Sequential boosted trees model non-linear interactions across {n_feat} features."
    if spec.family == "Ensemble":
        imb_note = " with balanced weights" if (imb and imb >= 3.0 and spec.supports_class_weight) else ""
        return f"Bagged decision trees reduce variance{imb_note} across {n_feat} features."
    if "Naive Bayes" in name:
        return f"Probabilistic independence baseline for fast {n_feat}-feature scoring."
    if "Nearest Neighbors" in name or "KNN" in name:
        return f"Distance-weighted local neighborhoods across scaled {n_feat}-D space."
    if "Decision Tree" in name:
        return f"Interpretable single-tree threshold splits over {n_feat} features."
    if spec.family == "Neural Network":
        return f"Multi-layer perceptron learns smooth non-linear combinations ({n_rows} rows)."
    if spec.family == "Density-Based":
        return f"Detects arbitrary-shape clusters and noise without preset cluster counts."
    if spec.family == "Centroid-Based":
        return f"Scales cleanly to partition {n_rows} records in scaled feature space."
    return f"Compatible {spec.family.lower()} candidate for {task_type.replace('_', ' ')}."


def select_algorithms(
    meta: dict[str, Any],
    task_type: str,
    selection_mode: str = "hybrid",
) -> tuple[list[AlgorithmSpec], dict[str, Any]]:
    """
    Filter and rank eligible algorithms using dataset meta-features.
    Returns (selected_specs, selection_reasoning).
    """
    n_rows = meta["n_rows"]
    n_classes = meta["n_classes"]
    all_specs = get_algorithm_registry(task_type, n_train=n_rows, n_classes=n_classes)

    selected: list[AlgorithmSpec] = []
    selected_reasons: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []

    for spec in all_specs:
        if spec.max_rows is not None and n_rows > spec.max_rows:
            skipped.append({"name": spec.name, "reason": f"Row count ({n_rows}) exceeds {spec.max_rows}-row limit."})
            continue

        # In intelligent/hybrid mode, prune slow or mismatched families based on meta-features
        if selection_mode in ("intelligent", "hybrid"):
            if meta["size_tier"] == "large" and spec.cost_tier == "heavy" and spec.family != "Boosting":
                skipped.append({"name": spec.name, "reason": "Skipped heavy non-boosting model on large dataset for efficiency."})
                continue

            if meta["high_dimensional"] and spec.name in ("K-Nearest Neighbors", "Gaussian Naive Bayes"):
                skipped.append({"name": spec.name, "reason": "Curse of dimensionality reduces reliability on high-dimensional data."})
                continue

            if meta["imbalance_ratio"] and meta["imbalance_ratio"] >= 5.0 and spec.family == "Instance-Based":
                skipped.append({"name": spec.name, "reason": "Distance-based k-NN degrades under severe class imbalance."})
                continue

            if meta["size_tier"] == "small" and spec.family == "Neural Network" and n_rows < 80:
                skipped.append({"name": spec.name, "reason": "Too few rows (<80) to train a neural network without overfitting."})
                continue

        selected.append(spec)
        selected_reasons.append({
            "name": spec.name,
            "reason": _build_selection_reason(spec, meta, task_type),
        })

    # Safety fallback: guarantee at least 2 algorithms if rules were too strict
    if len(selected) < 2:
        for spec in all_specs:
            if spec not in selected:
                selected.append(spec)
                selected_reasons.append({"name": spec.name, "reason": _build_selection_reason(spec, meta, task_type)})
            if len(selected) >= 3:
                break

    return selected, {
        "mode": selection_mode,
        "meta_features": meta,
        "selected": selected_reasons,
        "skipped": skipped,
    }
