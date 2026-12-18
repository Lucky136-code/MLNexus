"""Module 9: Explainable AI (SHAP + Permutation Importance) and artifact serialization."""

from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from app.core.config import RANDOM_STATE

try:
    import shap
    HAS_SHAP = True
except Exception:
    HAS_SHAP = False


def _get_transformed_feature_names(pipeline, fallback_names: list[str]) -> list[str]:
    try:
        pre = pipeline.named_steps["preprocessor"]
        names = pre.get_feature_names_out()
        cleaned = []
        for n in names:
            s = str(n)
            for prefix in ("num__", "cat__", "high_cat__", "dt__"):
                if s.startswith(prefix):
                    s = s[len(prefix):]
                    break
            cleaned.append(s)
        return cleaned
    except Exception:
        return fallback_names


def compute_global_explainability(
    pipeline,
    X_test: Optional[pd.DataFrame],
    y_test: Optional[np.ndarray],
    feature_columns: list[str],
    task_type: str,
) -> dict[str, Any]:
    """Compute global feature importance using SHAP when possible, or permutation/model fallback."""
    if X_test is None or y_test is None or task_type in ("clustering", "anomaly_detection"):
        return {
            "method": "Unsupervised Clustering / Anomaly Summary",
            "top_features": [],
            "note": "Unsupervised models operate without target labels; inspect 2D PCA cluster separation.",
        }

    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X_proc = pre.transform(X_test)
    feat_names = _get_transformed_feature_names(pipeline, feature_columns)
    if len(feat_names) != X_proc.shape[1]:
        feat_names = [f"feature_{i}" for i in range(X_proc.shape[1])]

    importances: Optional[np.ndarray] = None
    method = "Permutation Importance"

    if HAS_SHAP and len(X_proc) >= 5:
        try:
            sample_X = X_proc[: min(100, len(X_proc))]
            if hasattr(model, "feature_importances_") and "GradientBoosting" not in type(model).__name__:
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(sample_X)
                if isinstance(shap_vals, list):
                    importances = np.mean([np.abs(sv).mean(axis=0) for sv in shap_vals], axis=0)
                elif getattr(shap_vals, "ndim", 2) == 3:
                    importances = np.abs(shap_vals).mean(axis=(0, 2))
                else:
                    importances = np.abs(shap_vals).mean(axis=0)
                method = "SHAP TreeExplainer (mean |SHAP|)"
        except Exception:
            importances = None

    if importances is None:
        try:
            scoring = "f1_weighted" if "classification" in task_type else "r2"
            perm = permutation_importance(
                pipeline,
                X_test.iloc[: min(300, len(X_test))],
                y_test[: min(300, len(y_test))],
                n_repeats=5,
                random_state=RANDOM_STATE,
                scoring=scoring,
            )
            # Permutation importance maps directly to raw input columns
            raw_names = list(X_test.columns)
            ranked = sorted(
                [{"feature": col, "importance": round(float(val), 4)} for col, val in zip(raw_names, perm.importances_mean)],
                key=lambda x: abs(x["importance"]),
                reverse=True,
            )
            return {
                "method": "Permutation Importance (on holdout test set)",
                "top_features": ranked[:15],
            }
        except Exception:
            pass

    if importances is None and hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
        method = "Model Native Feature Importance"
    elif importances is None and hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        method = "Linear Coefficient Magnitude (|coef|)"

    if importances is None:
        return {"method": "Unavailable", "top_features": []}

    ranked = sorted(
        [{"feature": f, "importance": round(float(v), 4)} for f, v in zip(feat_names, importances)],
        key=lambda x: abs(x["importance"]),
        reverse=True,
    )
    return {
        "method": method,
        "top_features": ranked[:15],
    }


def explain_single_prediction(bundle: dict[str, Any], row_df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate local feature contribution scores for a single prediction row."""
    pipeline = bundle["pipeline"]
    pre = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    try:
        X_proc = pre.transform(row_df)
        feat_names = _get_transformed_feature_names(pipeline, bundle["feature_columns"])
        if len(feat_names) != X_proc.shape[1]:
            feat_names = [f"feature_{i}" for i in range(X_proc.shape[1])]

        if HAS_SHAP and hasattr(model, "feature_importances_") and "GradientBoosting" not in type(model).__name__:
            explainer = shap.TreeExplainer(model)
            sv = explainer.shap_values(X_proc)
            if isinstance(sv, list):
                vals = np.asarray(sv[-1])[0]
            elif getattr(sv, "ndim", 2) == 3:
                vals = np.asarray(sv)[0, :, -1]
            else:
                vals = np.asarray(sv)[0]
            contribs = [{"feature": f, "contribution": round(float(v), 4)} for f, v in zip(feat_names, vals)]
            contribs.sort(key=lambda x: abs(x["contribution"]), reverse=True)
            return contribs[:10]

        if hasattr(model, "coef_"):
            coef = np.asarray(model.coef_, dtype=float)
            weights = coef[-1] if coef.ndim > 1 else coef
            vals = weights * X_proc[0]
            contribs = [{"feature": f, "contribution": round(float(v), 4)} for f, v in zip(feat_names, vals)]
            contribs.sort(key=lambda x: abs(x["contribution"]), reverse=True)
            return contribs[:10]

        # Universal single-row sensitivity fallback (handles SVM, KNN, MLP, GradientBoosting, etc.)
        baseline_score = _scalar_prediction_score(pipeline, row_df)
        contribs = []
        for col in bundle["feature_columns"]:
            perturbed = row_df.copy()
            perturbed[col] = np.nan
            alt_score = _scalar_prediction_score(pipeline, perturbed)
            diff = baseline_score - alt_score
            if abs(diff) > 1e-6:
                contribs.append({"feature": col, "contribution": round(float(diff), 4)})
        contribs.sort(key=lambda x: abs(x["contribution"]), reverse=True)
        return contribs[:10]
    except Exception:
        pass

    return []


def _scalar_prediction_score(pipeline, df: pd.DataFrame) -> float:
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(df)
        return float(probs[0, -1])
    pred = pipeline.predict(df)
    return float(pred[0])


def save_artifact_bundle(path: Path, bundle: dict[str, Any]) -> str:
    """Persist fitted pipeline and metadata using joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return str(path)


def load_artifact_bundle(path: str | Path) -> dict[str, Any]:
    """Load persisted pipeline bundle from disk."""
    return joblib.load(path)
