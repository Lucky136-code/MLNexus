"""SQLAlchemy ORM models for datasets, cleaning runs, experiments, and model runs."""

from datetime import datetime, timezone
from typing import Optional
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Dataset(Base):
    """Uploaded dataset metadata and profiling summary."""

    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255), nullable=False)
    file_path: Mapped[str] = mapped_column(Text, nullable=False)
    cleaned_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    n_rows: Mapped[int] = mapped_column(Integer, nullable=False)
    n_cols: Mapped[int] = mapped_column(Integer, nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    profile_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    cleaning_runs: Mapped[list["CleaningRun"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )
    experiments: Mapped[list["Experiment"]] = relationship(
        back_populates="dataset", cascade="all, delete-orphan"
    )


class CleaningRun(Base):
    """Auditable record of data cleaning operations applied to a dataset."""

    __tablename__ = "cleaning_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    actions_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    changelog_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    cleaned_path: Mapped[str] = mapped_column(Text, nullable=False)
    rows_before: Mapped[int] = mapped_column(Integer, nullable=False)
    rows_after: Mapped[int] = mapped_column(Integer, nullable=False)
    cols_before: Mapped[int] = mapped_column(Integer, nullable=False)
    cols_after: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    dataset: Mapped["Dataset"] = relationship(back_populates="cleaning_runs")


class Experiment(Base):
    """AutoML pipeline execution record and configuration."""

    __tablename__ = "experiments"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=False)
    target_col: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    task_type: Mapped[str] = mapped_column(String(64), nullable=False)
    optimization_metric: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="pending")
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    current_stage: Mapped[str] = mapped_column(String(255), nullable=False, default="Queued")
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    config_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    summary_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    report_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)

    dataset: Mapped["Dataset"] = relationship(back_populates="experiments")
    model_runs: Mapped[list["ModelRun"]] = relationship(
        back_populates="experiment", cascade="all, delete-orphan"
    )


class ModelRun(Base):
    """Individual trained candidate model metrics and serialized artifact reference."""

    __tablename__ = "model_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(ForeignKey("experiments.id", ondelete="CASCADE"), nullable=False)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    family: Mapped[str] = mapped_column(String(64), nullable=False)
    primary_score: Mapped[float] = mapped_column(Float, nullable=False)
    metrics_json: Mapped[dict] = mapped_column(JSON, nullable=False, default=dict)
    cv_scores_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    best_params_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    explainability_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    train_time_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    artifact_path: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_winner: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    tuned: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    experiment: Mapped["Experiment"] = relationship(back_populates="model_runs")
