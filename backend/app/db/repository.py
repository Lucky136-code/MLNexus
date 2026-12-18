"""Repository helpers for CRUD operations on datasets, experiments, and models."""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session

from app.db.models import CleaningRun, Dataset, Experiment, ModelRun


def create_dataset(db: Session, dataset: Dataset) -> Dataset:
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def get_dataset(db: Session, dataset_id: str) -> Optional[Dataset]:
    return db.query(Dataset).filter(Dataset.id == dataset_id).first()


def list_datasets(db: Session, limit: int = 50) -> list[Dataset]:
    return db.query(Dataset).order_by(Dataset.created_at.desc()).limit(limit).all()


def update_dataset_cleaned(db: Session, dataset: Dataset, cleaned_path: str, n_rows: int, n_cols: int, profile: dict, quality_score: float) -> Dataset:
    dataset.cleaned_path = cleaned_path
    dataset.n_rows = n_rows
    dataset.n_cols = n_cols
    dataset.profile_json = profile
    dataset.quality_score = quality_score
    db.commit()
    db.refresh(dataset)
    return dataset


def create_cleaning_run(db: Session, run: CleaningRun) -> CleaningRun:
    db.add(run)
    db.commit()
    db.refresh(run)
    return run


def create_experiment(db: Session, exp: Experiment) -> Experiment:
    db.add(exp)
    db.commit()
    db.refresh(exp)
    return exp


def get_experiment(db: Session, experiment_id: str) -> Optional[Experiment]:
    return db.query(Experiment).filter(Experiment.id == experiment_id).first()


def list_experiments(db: Session, dataset_id: Optional[str] = None, limit: int = 50) -> list[Experiment]:
    query = db.query(Experiment)
    if dataset_id:
        query = query.filter(Experiment.dataset_id == dataset_id)
    return query.order_by(Experiment.created_at.desc()).limit(limit).all()


def update_experiment_progress(
    db: Session,
    experiment_id: str,
    *,
    status: Optional[str] = None,
    progress: Optional[int] = None,
    current_stage: Optional[str] = None,
    error_message: Optional[str] = None,
    summary_json: Optional[dict] = None,
    report_path: Optional[str] = None,
    completed: bool = False,
) -> Optional[Experiment]:
    exp = get_experiment(db, experiment_id)
    if exp is None:
        return None
    if status is not None:
        exp.status = status
    if progress is not None:
        exp.progress = progress
    if current_stage is not None:
        exp.current_stage = current_stage
    if error_message is not None:
        exp.error_message = error_message
    if summary_json is not None:
        exp.summary_json = summary_json
    if report_path is not None:
        exp.report_path = report_path
    if completed:
        exp.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(exp)
    return exp


def save_model_runs(db: Session, runs: list[ModelRun]) -> list[ModelRun]:
    db.add_all(runs)
    db.commit()
    for run in runs:
        db.refresh(run)
    return runs


def get_model_run(db: Session, run_id: str) -> Optional[ModelRun]:
    return db.query(ModelRun).filter(ModelRun.id == run_id).first()
