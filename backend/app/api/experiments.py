"""AutoML experiment execution, progress polling, and leaderboard endpoints."""

from typing import Optional
from fastapi import APIRouter, BackgroundTasks, Depends, status
from sqlalchemy.orm import Session

from app.core.exceptions import ResourceNotFoundError
from app.db import repository as repo
from app.db.session import get_db
from app.ml.evaluator import is_higher_better
from app.schemas.experiment import (
    ExperimentLaunchResponse,
    ExperimentResultsResponse,
    ExperimentRunRequest,
    ExperimentStatusResponse,
    ModelRunSummary,
)
from app.services import automl_service

router = APIRouter(prefix="/experiments", tags=["Experiments"])


@router.post("/run", response_model=ExperimentLaunchResponse, status_code=status.HTTP_202_ACCEPTED)
def run_experiment(
    req: ExperimentRunRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    """Launch an AutoML training and optimization experiment asynchronously."""
    return automl_service.launch_experiment(db, req, background_tasks)


@router.get("", response_model=list[ExperimentStatusResponse])
def list_experiments(dataset_id: Optional[str] = None, db: Session = Depends(get_db)):
    """List past and active AutoML experiments."""
    exps = repo.list_experiments(db, dataset_id=dataset_id)
    return [
        ExperimentStatusResponse(
            experiment_id=e.id,
            dataset_id=e.dataset_id,
            status=e.status,
            progress=e.progress,
            current_stage=e.current_stage,
            task_type=e.task_type,
            optimization_metric=e.optimization_metric,
            error_message=e.error_message,
            created_at=e.created_at,
            completed_at=e.completed_at,
        )
        for e in exps
    ]


@router.get("/{experiment_id}/status", response_model=ExperimentStatusResponse)
def get_experiment_status(experiment_id: str, db: Session = Depends(get_db)):
    """Poll experiment progress and current pipeline stage."""
    exp = repo.get_experiment(db, experiment_id)
    if exp is None:
        raise ResourceNotFoundError(f"Experiment '{experiment_id}' not found.")
    return ExperimentStatusResponse(
        experiment_id=exp.id,
        dataset_id=exp.dataset_id,
        status=exp.status,
        progress=exp.progress,
        current_stage=exp.current_stage,
        task_type=exp.task_type,
        optimization_metric=exp.optimization_metric,
        error_message=exp.error_message,
        created_at=exp.created_at,
        completed_at=exp.completed_at,
    )


@router.get("/{experiment_id}/results", response_model=ExperimentResultsResponse)
def get_experiment_results(experiment_id: str, db: Session = Depends(get_db)):
    """Retrieve ranked model leaderboard, selection reasoning, diagnostics, and explainability."""
    exp = repo.get_experiment(db, experiment_id)
    if exp is None:
        raise ResourceNotFoundError(f"Experiment '{experiment_id}' not found.")

    reverse = is_higher_better(exp.optimization_metric)
    sorted_runs = sorted(
        exp.model_runs,
        key=lambda r: (
            float(r.cv_scores_json["mean"])
            if isinstance(r.cv_scores_json, dict) and r.cv_scores_json.get("mean") is not None
            else float(r.primary_score)
        ),
        reverse=reverse,
    )
    leaderboard = [
        ModelRunSummary(
            id=r.id,
            model_name=r.model_name,
            family=r.family,
            primary_score=r.primary_score,
            metrics=r.metrics_json,
            cv_scores=r.cv_scores_json,
            best_params=r.best_params_json,
            train_time_sec=r.train_time_sec,
            is_winner=r.is_winner,
            tuned=r.tuned,
        )
        for r in sorted_runs
    ]
    winner = next((m for m in leaderboard if m.is_winner), leaderboard[0] if leaderboard else None)
    summary = exp.summary_json or {}

    return ExperimentResultsResponse(
        experiment_id=exp.id,
        dataset_id=exp.dataset_id,
        target_col=exp.target_col,
        task_type=exp.task_type,
        optimization_metric=exp.optimization_metric,
        status=exp.status,
        selection_reasoning=summary.get("selection_reasoning", {}),
        winner=winner,
        leaderboard=leaderboard,
        explainability=summary.get("winner_explainability"),
        diagnostics=summary.get("winner_diagnostics"),
        summary={
            "n_train": summary.get("n_train"),
            "n_test": summary.get("n_test"),
            "n_features_raw": summary.get("n_features_raw"),
            "feature_columns": summary.get("feature_columns"),
            "class_names": summary.get("class_names"),
            "failed_models": summary.get("failed_models", []),
        },
    )
