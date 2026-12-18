"""AutoML experiment orchestration service (runs background training & tuning)."""

import json
import uuid
from typing import Any

import numpy as np
import pandas as pd
from fastapi import BackgroundTasks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sqlalchemy.orm import Session

from app.core.config import ARTIFACTS_DIR, RANDOM_STATE, REPORTS_DIR
from app.core.exceptions import DatasetValidationError, ResourceNotFoundError
from app.db import repository as repo
from app.db.models import Experiment, ModelRun
from app.db.session import SessionLocal
from app.ml.explainer import compute_global_explainability, save_artifact_bundle
from app.ml.optimizer import optimize_top_candidates
from app.ml.profiler import coerce_numeric_strings, load_dataframe
from app.ml.selector import extract_meta_features, select_algorithms
from app.ml.task_detector import detect_task, resolve_metric
from app.ml.trainer import train_supervised_candidates, train_unsupervised_candidates
from app.schemas.experiment import ExperimentLaunchResponse, ExperimentRunRequest


def _load_source_df(ds, use_cleaned: bool) -> pd.DataFrame:
    if use_cleaned and ds.cleaned_path:
        return load_dataframe(ds.cleaned_path, filename=ds.cleaned_path)
    return load_dataframe(ds.file_path, filename=ds.filename)


def launch_experiment(
    db: Session,
    req: ExperimentRunRequest,
    background_tasks: BackgroundTasks,
) -> ExperimentLaunchResponse:
    """Validate experiment config, create DB record, and queue background AutoML execution."""
    ds = repo.get_dataset(db, req.dataset_id)
    if ds is None:
        raise ResourceNotFoundError(f"Dataset '{req.dataset_id}' not found.")

    df = _load_source_df(ds, req.use_cleaned)
    task_type, default_metric, _ = detect_task(df, target_col=req.target_col, requested_task=req.task_type)
    metric = resolve_metric(task_type, req.optimization_metric or default_metric)

    exp_id = str(uuid.uuid4())
    exp = Experiment(
        id=exp_id,
        dataset_id=ds.id,
        target_col=None if task_type in ("clustering", "anomaly_detection") else req.target_col,
        task_type=task_type,
        optimization_metric=metric,
        status="pending",
        progress=0,
        current_stage="Queued for AutoML pipeline",
        config_json=req.model_dump(),
    )
    repo.create_experiment(db, exp)
    background_tasks.add_task(execute_experiment_job, exp_id, req.model_dump())

    return ExperimentLaunchResponse(
        experiment_id=exp_id,
        status="pending",
        task_type=task_type,
        optimization_metric=metric,
        message="AutoML experiment queued successfully.",
    )


def execute_experiment_job(experiment_id: str, req_dict: dict[str, Any]) -> None:
    """Execute the full AutoML pipeline in a background task and persist results to SQLite."""
    req = ExperimentRunRequest(**req_dict)
    db = SessionLocal()
    try:
        exp = repo.get_experiment(db, experiment_id)
        ds = repo.get_dataset(db, req.dataset_id)
        if exp is None or ds is None:
            return

        repo.update_experiment_progress(
            db, experiment_id, status="running", progress=5, current_stage="Loading & preparing dataset"
        )

        df = _load_source_df(ds, req.use_cleaned)
        df, _ = coerce_numeric_strings(df)
        task_type = exp.task_type
        metric = exp.optimization_metric

        drop_cols = [c for c in req.exclude_columns if c in df.columns and c != exp.target_col]
        if drop_cols:
            df = df.drop(columns=drop_cols)

        is_unsupervised = task_type in ("clustering", "anomaly_detection")
        target_encoder = None
        class_names: list[str] = []

        if not is_unsupervised:
            if not exp.target_col or exp.target_col not in df.columns:
                raise DatasetValidationError("Target column missing from dataset.")

            df = df.dropna(subset=[exp.target_col]).copy()
            X = df.drop(columns=[exp.target_col])
            y_raw = df[exp.target_col]

            if X.shape[1] == 0:
                raise DatasetValidationError("No feature columns remain after excluding target/selected columns.")

            if "classification" in task_type:
                target_encoder = LabelEncoder()
                y = target_encoder.fit_transform(y_raw.astype(str))
                class_names = [str(c) for c in target_encoder.classes_]

                # Drop ultra-rare classes with < 2 samples so stratified split succeeds
                counts = pd.Series(y).value_counts()
                valid_classes = counts[counts >= 2].index
                if len(valid_classes) < 2:
                    raise DatasetValidationError("Need at least 2 classes with >= 2 samples each.")
                mask = pd.Series(y).isin(valid_classes).to_numpy()
                X = X.iloc[mask].reset_index(drop=True)
                y = y[mask]

                stratify_arg = y if len(X) * req.test_size >= len(valid_classes) else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=req.test_size, random_state=RANDOM_STATE, stratify=stratify_arg
                )
            else:
                y = pd.to_numeric(y_raw, errors="coerce")
                valid_mask = y.notna().to_numpy()
                X = X.iloc[valid_mask].reset_index(drop=True)
                y = y.iloc[valid_mask].to_numpy(dtype=float)
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=req.test_size, random_state=RANDOM_STATE
                )
        else:
            X = df.copy()
            if exp.target_col and exp.target_col in X.columns:
                X = X.drop(columns=[exp.target_col])
            X_train, X_test, y_train, y_test = X, None, None, None

        feature_columns = list(X_train.columns)
        repo.update_experiment_progress(
            db, experiment_id, progress=15, current_stage="Extracting meta-features & selecting algorithms"
        )

        meta = extract_meta_features(X_train, y_train if not is_unsupervised else None, task_type)
        selected_specs, selection_reasoning = select_algorithms(meta, task_type, selection_mode=req.selection_mode)

        def on_model_progress(idx: int, total: int, name: str) -> None:
            pct = 20 + int(50 * (idx - 1) / max(1, total))
            repo.update_experiment_progress(
                db, experiment_id, progress=pct, current_stage=f"Training {name} ({idx}/{total})"
            )

        if req.clip_outliers is not None:
            clip_outliers = req.clip_outliers
        elif req.use_cleaned and ds.cleaning_runs:
            last_clean = sorted(ds.cleaning_runs, key=lambda r: r.created_at)[-1]
            clip_outliers = last_clean.actions_json.get("outlier_strategy", "clip_iqr") != "none"
        else:
            clip_outliers = True

        if not is_unsupervised:
            results, failed = train_supervised_candidates(
                X_train, X_test, y_train, y_test,
                selected_specs,
                task_type=task_type,
                optimization_metric=metric,
                cv_folds=req.cv_folds,
                handle_imbalance=req.handle_imbalance,
                scaler_type=req.scaler_type,
                use_polynomial=req.use_polynomial_features,
                clip_outliers=clip_outliers,
                progress_callback=on_model_progress,
            )
            if req.enable_tuning and results:
                repo.update_experiment_progress(
                    db, experiment_id, progress=75, current_stage=f"Optimizing top {req.top_k_to_tune} candidates with Optuna"
                )
                results = optimize_top_candidates(
                    results,
                    X_train, X_test, y_train, y_test,
                    task_type=task_type,
                    optimization_metric=metric,
                    cv_folds=req.cv_folds,
                    n_trials=req.tuning_trials,
                    top_k=req.top_k_to_tune,
                    handle_imbalance=req.handle_imbalance,
                    scaler_type=req.scaler_type,
                    use_polynomial=req.use_polynomial_features,
                    clip_outliers=clip_outliers,
                )
        else:
            results, failed = train_unsupervised_candidates(
                X_train,
                selected_specs,
                optimization_metric=metric,
                scaler_type=req.scaler_type,
                clip_outliers=clip_outliers,
                progress_callback=on_model_progress,
            )

        if not results:
            raise RuntimeError(f"All candidate models failed. Errors: {failed}")

        repo.update_experiment_progress(
            db, experiment_id, progress=88, current_stage="Computing explainability & saving model artifact"
        )

        winner = results[0]
        explainability = compute_global_explainability(
            winner["pipeline"],
            X_test if not is_unsupervised else None,
            y_test if not is_unsupervised else None,
            feature_columns=feature_columns,
            task_type=task_type,
        )

        model_runs: list[ModelRun] = []
        for idx, res in enumerate(results):
            run_id = str(uuid.uuid4())
            is_winner = idx == 0
            artifact_path = None
            if is_winner:
                bundle = {
                    "pipeline": res["pipeline"],
                    "target_encoder": target_encoder,
                    "feature_columns": feature_columns,
                    "task_type": task_type,
                    "model_name": res["model_name"],
                    "class_names": class_names,
                }
                artifact_path = save_artifact_bundle(ARTIFACTS_DIR / f"{run_id}.joblib", bundle)

            model_runs.append(
                ModelRun(
                    id=run_id,
                    experiment_id=experiment_id,
                    model_name=res["model_name"],
                    family=res["family"],
                    primary_score=res["primary_score"],
                    metrics_json=res["metrics"],
                    cv_scores_json=res["cv_scores"],
                    best_params_json=res["best_params"],
                    explainability_json=explainability if is_winner else None,
                    train_time_sec=res["train_time_sec"],
                    artifact_path=artifact_path,
                    is_winner=is_winner,
                    tuned=res["tuned"],
                )
            )

        repo.save_model_runs(db, model_runs)

        summary = {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)) if X_test is not None else 0,
            "n_features_raw": int(len(feature_columns)),
            "feature_columns": feature_columns,
            "class_names": class_names,
            "selection_reasoning": selection_reasoning,
            "failed_models": failed,
            "winner_diagnostics": winner["diagnostics"],
            "winner_explainability": explainability,
        }

        report_path = REPORTS_DIR / f"{experiment_id}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        repo.update_experiment_progress(
            db,
            experiment_id,
            status="completed",
            progress=100,
            current_stage="Completed",
            summary_json=summary,
            report_path=str(report_path),
            completed=True,
        )
    except Exception as exc:
        repo.update_experiment_progress(
            db,
            experiment_id,
            status="failed",
            progress=100,
            current_stage="Failed",
            error_message=str(exc),
            completed=True,
        )
    finally:
        db.close()
