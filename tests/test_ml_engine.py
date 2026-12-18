"""Unit tests for the pure AutoML Core Engine (profiling, cleaning, selection, training, optimization, XAI)."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1] / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.ml.cleaner import apply_cleaning_plan
from app.ml.evaluator import sort_candidates
from app.ml.explainer import compute_global_explainability
from app.ml.feature_engineer import IQROutlierClipper
from app.ml.optimizer import optimize_top_candidates
from app.ml.profiler import load_dataframe, profile_dataset
from app.ml.selector import extract_meta_features, select_algorithms
from app.ml.task_detector import detect_task
from app.ml.trainer import (
    resolve_imbalance_strategy,
    train_supervised_candidates,
    train_unsupervised_candidates,
)
from app.schemas.dataset import CleaningPlanRequest


def _sample_clf_df(n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    age = rng.integers(20, 65, size=n)
    income = rng.normal(55000, 14000, size=n)
    city = rng.choice(["Delhi", "Mumbai", "Pune"], size=n)
    noise = rng.normal(0, 1, size=n)
    purchased = np.where(0.05 * age + 0.00004 * income + noise > 3.5, "yes", "no")
    df = pd.DataFrame({
        "user_id": [f"USR_{i}" for i in range(n)],
        "constant_col": ["same"] * n,
        "age": age,
        "income_str": [f"${v:,.2f}" for v in income],
        "city": city,
        "signup_date": pd.date_range("2024-01-01", periods=n, freq="D").astype(str),
        "purchased": purchased,
    })
    # Add duplicate row & missing values
    df.loc[5, "age"] = np.nan
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    return df


def test_profiler_detects_issues_and_scores():
    df = _sample_clf_df()
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    loaded = load_dataframe(csv_bytes, "sample.csv")
    profile = profile_dataset(loaded, target_col="purchased")

    qr = profile["quality_report"]
    assert 0.0 <= qr["score"] <= 100.0
    assert qr["duplicate_rows"] >= 1
    assert "constant_col" in qr["constant_columns"]
    assert "user_id" in qr["id_columns"]
    assert "signup_date" in qr["datetime_columns"]
    assert qr["recommended_task"] == "binary_classification"


def test_cleaning_plan_is_auditable():
    df = _sample_clf_df()
    profile = profile_dataset(df, target_col="purchased")
    plan = CleaningPlanRequest(
        drop_duplicates=True,
        drop_constant_columns=True,
        drop_columns=["user_id"],
        coerce_numeric_strings=True,
        outlier_strategy="clip_iqr",
    )
    cleaned, actions, new_profile = apply_cleaning_plan(df, plan, profile)
    assert len(cleaned) == len(df) - 1
    assert "constant_col" not in cleaned.columns
    assert "user_id" not in cleaned.columns
    assert pd.api.types.is_numeric_dtype(cleaned["income_str"])
    assert len(actions) >= 3
    assert new_profile["quality_report"]["score"] >= profile["quality_report"]["score"]


def test_task_detection_and_hybrid_pipeline():
    df = _sample_clf_df()
    profile = profile_dataset(df, target_col="purchased")
    plan = CleaningPlanRequest(**profile["suggested_cleaning"])
    cleaned, _, _ = apply_cleaning_plan(df, plan, profile)

    task, metric, _ = detect_task(cleaned, target_col="purchased", requested_task="auto")
    assert task == "binary_classification"
    assert metric == "f1_weighted"

    X = cleaned.drop(columns=["purchased"])
    y = (cleaned["purchased"] == "yes").astype(int).to_numpy()
    split = int(0.8 * len(X))
    X_train, X_test = X.iloc[:split], X.iloc[split:].copy()
    y_train, y_test = y[:split], y[split:]

    # Inject unseen categorical level in test split to verify zero crash
    X_test.loc[X_test.index[0], "city"] = "UNSEEN_CITY"

    meta = extract_meta_features(X_train, y_train, task)
    specs, reasoning = select_algorithms(meta, task, selection_mode="hybrid")
    assert len(specs) >= 3
    assert reasoning["selected"]

    fast_specs = [s for s in specs if s.name in ("Logistic Regression", "Random Forest", "Decision Tree")]
    results, failed = train_supervised_candidates(
        X_train, X_test, y_train, y_test, fast_specs, task, metric, cv_folds=2
    )
    assert not failed
    assert len(results) == len(fast_specs)

    tuned = optimize_top_candidates(
        results, X_train, X_test, y_train, y_test, task, metric, cv_folds=2, n_trials=4, top_k=1
    )
    assert tuned[0]["primary_score"] >= 0.0

    exp_info = compute_global_explainability(
        tuned[0]["pipeline"], X_test, y_test, list(X_train.columns), task
    )
    assert len(exp_info["top_features"]) > 0


def test_unsupervised_clustering_pipeline():
    rng = np.random.default_rng(7)
    X = pd.DataFrame({
        "f1": np.concatenate([rng.normal(0, 0.4, 30), rng.normal(5, 0.4, 30)]),
        "f2": np.concatenate([rng.normal(0, 0.4, 30), rng.normal(5, 0.4, 30)]),
        "cat": rng.choice(["A", "B"], size=60),
    })
    meta = extract_meta_features(X, None, "clustering")
    specs, _ = select_algorithms(meta, "clustering", selection_mode="hybrid")
    results, _ = train_unsupervised_candidates(X, specs[:3], optimization_metric="silhouette")
    assert len(results) >= 1
    assert "silhouette" in results[0]["metrics"]


def test_cv_ranking_smote_consistency_and_in_pipeline_iqr():
    # 1. CV-based ranking beats higher accidental test score
    candidates = [
        {"model_name": "OverfitModel", "primary_score": 0.99, "cv_scores": {"mean": 0.72}},
        {"model_name": "GeneralModel", "primary_score": 0.85, "cv_scores": {"mean": 0.91}},
    ]
    ranked = sort_candidates(candidates, "f1_weighted")
    assert ranked[0]["model_name"] == "GeneralModel"

    # 2. Consistent SMOTE + class_weight detection for severe imbalance
    y_imb = np.array([0] * 90 + [1] * 10)
    use_smote, cw = resolve_imbalance_strategy(y_imb, "binary_classification", handle_imbalance=True)
    assert use_smote is True
    assert cw == "balanced"

    # 3. IQROutlierClipper learns bounds only from train array
    X_tr = np.arange(0, 20, dtype=float).reshape(-1, 1)
    X_te = np.array([[10000.0], [-10000.0]])
    clipper = IQROutlierClipper().fit(X_tr)
    clipped = clipper.transform(X_te)
    assert clipped[0, 0] < 100.0
    assert clipped[1, 0] > -100.0
