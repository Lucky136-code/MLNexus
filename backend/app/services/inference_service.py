"""Inference & model export service for single-record and batch predictions."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sqlalchemy.orm import Session

from app.core.exceptions import DatasetValidationError, ResourceNotFoundError
from app.db import repository as repo
from app.ml.explainer import explain_single_prediction, load_artifact_bundle
from app.ml.profiler import coerce_numeric_strings
from app.schemas.prediction import (
    BatchPredictionResponse,
    ModelExplainResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)


def _load_run_and_bundle(db: Session, run_id: str) -> tuple[Any, dict[str, Any]]:
    run = repo.get_model_run(db, run_id)
    if run is None:
        raise ResourceNotFoundError(f"Model run '{run_id}' not found.")
    if not run.artifact_path or not Path(run.artifact_path).exists():
        raise ResourceNotFoundError(f"No serialized artifact found for model run '{run_id}'.")
    bundle = load_artifact_bundle(run.artifact_path)
    return run, bundle


def _align_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    aligned = pd.DataFrame(index=df.index)
    for col in feature_columns:
        aligned[col] = df[col] if col in df.columns else np.nan
    aligned, _ = coerce_numeric_strings(aligned)
    return aligned


def _decode_predictions(preds: np.ndarray, bundle: dict[str, Any]) -> list[Any]:
    encoder = bundle.get("target_encoder")
    if encoder is not None:
        return [str(v) for v in encoder.inverse_transform(np.asarray(preds, dtype=int))]
    return [float(v) if isinstance(v, (np.floating, float)) else int(v) for v in preds]


def _extract_probabilities(pipeline, X_df: pd.DataFrame, bundle: dict[str, Any]) -> list[dict[str, float]] | None:
    if not hasattr(pipeline, "predict_proba"):
        return None
    try:
        probs = pipeline.predict_proba(X_df)
        labels = bundle.get("class_names") or [str(i) for i in range(probs.shape[1])]
        return [
            {str(lbl): round(float(p), 4) for lbl, p in zip(labels, row)}
            for row in probs
        ]
    except Exception:
        return None


def predict_single(db: Session, run_id: str, req: SinglePredictionRequest) -> SinglePredictionResponse:
    """Predict on a single JSON feature dictionary using the fitted preprocessing + model pipeline."""
    run, bundle = _load_run_and_bundle(db, run_id)
    row_df = _align_features(pd.DataFrame([req.features]), bundle["feature_columns"])
    pipeline = bundle["pipeline"]

    raw_pred = pipeline.predict(row_df)
    decoded = _decode_predictions(raw_pred, bundle)[0]
    probs = _extract_probabilities(pipeline, row_df, bundle)
    local_exp = explain_single_prediction(bundle, row_df) if req.include_explanation else None

    return SinglePredictionResponse(
        run_id=run_id,
        model_name=bundle["model_name"],
        task_type=bundle["task_type"],
        prediction=decoded,
        probabilities=probs[0] if probs else None,
        local_explanation=local_exp,
    )


def predict_batch(db: Session, run_id: str, file_bytes: bytes, filename: str) -> BatchPredictionResponse:
    """Run batch predictions on an uploaded CSV/TSV/Excel file."""
    run, bundle = _load_run_and_bundle(db, run_id)
    lower = filename.lower()
    try:
        if lower.endswith((".xlsx", ".xls")):
            df = pd.read_excel(io.BytesIO(file_bytes))
        elif lower.endswith(".tsv"):
            df = pd.read_csv(io.BytesIO(file_bytes), sep="\t")
        else:
            df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DatasetValidationError(f"Could not parse batch prediction file: {exc}") from exc

    if df.empty:
        raise DatasetValidationError("Batch prediction file contains 0 rows.")

    X_aligned = _align_features(df, bundle["feature_columns"])
    pipeline = bundle["pipeline"]
    raw_preds = pipeline.predict(X_aligned)
    decoded = _decode_predictions(raw_preds, bundle)
    probs = _extract_probabilities(pipeline, X_aligned, bundle)

    return BatchPredictionResponse(
        run_id=run_id,
        model_name=bundle["model_name"],
        task_type=bundle["task_type"],
        n_rows=len(decoded),
        predictions=decoded,
        probabilities=probs,
    )


def get_model_explanation(db: Session, run_id: str) -> ModelExplainResponse:
    """Retrieve stored global explainability for a trained model run."""
    run = repo.get_model_run(db, run_id)
    if run is None:
        raise ResourceNotFoundError(f"Model run '{run_id}' not found.")
    exp = repo.get_experiment(db, run.experiment_id)
    return ModelExplainResponse(
        run_id=run.id,
        model_name=run.model_name,
        task_type=exp.task_type if exp else "unknown",
        explainability=run.explainability_json or {"method": "Not computed", "top_features": []},
    )
