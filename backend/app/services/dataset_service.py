"""Dataset ingestion, profiling, and auditable cleaning service."""

import json
import re
import uuid
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy.orm import Session

from app.core.config import CLEANED_DIR, MAX_UPLOAD_SIZE_MB, UPLOADS_DIR
from app.core.exceptions import DatasetValidationError, ResourceNotFoundError
from app.db import repository as repo
from app.db.models import CleaningRun, Dataset
from app.ml.cleaner import apply_cleaning_plan
from app.ml.profiler import load_dataframe, profile_dataset
from app.schemas.dataset import CleaningPlanRequest, CleaningResponse


def _safe_filename(name: str) -> str:
    base = Path(name).name
    return re.sub(r"[^A-Za-z0-9._-]", "_", base) or "dataset.csv"


def _df_preview(df: pd.DataFrame, limit: int = 50) -> list[dict[str, Any]]:
    """Return JSON-safe preview records (replacing NaN with None)."""
    return json.loads(df.head(limit).to_json(orient="records", date_format="iso"))


def ingest_dataset(db: Session, file_bytes: bytes, filename: str) -> tuple[Dataset, list[dict[str, Any]]]:
    """Validate, store, profile, and persist a newly uploaded dataset."""
    max_bytes = MAX_UPLOAD_SIZE_MB * 1024 * 1024
    if len(file_bytes) > max_bytes:
        raise DatasetValidationError(f"File exceeds {MAX_UPLOAD_SIZE_MB} MB limit.")

    df = load_dataframe(file_bytes, filename=filename)
    profile = profile_dataset(df)
    quality_score = float(profile["quality_report"]["score"])

    dataset_id = str(uuid.uuid4())
    safe_name = _safe_filename(filename)
    stored_path = UPLOADS_DIR / f"{dataset_id}_{safe_name}"
    stored_path.parent.mkdir(parents=True, exist_ok=True)
    stored_path.write_bytes(file_bytes)

    dataset = Dataset(
        id=dataset_id,
        filename=safe_name,
        file_path=str(stored_path),
        n_rows=int(df.shape[0]),
        n_cols=int(df.shape[1]),
        quality_score=quality_score,
        profile_json=profile,
    )
    saved = repo.create_dataset(db, dataset)
    return saved, _df_preview(df)


def get_dataset_profile(db: Session, dataset_id: str, use_cleaned: bool = False) -> dict[str, Any]:
    """Fetch stored dataset metadata and preview rows."""
    ds = repo.get_dataset(db, dataset_id)
    if ds is None:
        raise ResourceNotFoundError(f"Dataset '{dataset_id}' not found.")

    path = ds.cleaned_path if (use_cleaned and ds.cleaned_path) else ds.file_path
    df = load_dataframe(path, filename=path)
    return {
        "id": ds.id,
        "filename": ds.filename,
        "n_rows": ds.n_rows,
        "n_cols": ds.n_cols,
        "quality_score": ds.quality_score,
        "has_cleaned_version": bool(ds.cleaned_path),
        "preview": _df_preview(df),
        "profile": ds.profile_json,
    }


def apply_dataset_cleaning(db: Session, dataset_id: str, plan: CleaningPlanRequest) -> CleaningResponse:
    """Apply an approved cleaning plan to a dataset and persist the snapshot & changelog."""
    ds = repo.get_dataset(db, dataset_id)
    if ds is None:
        raise ResourceNotFoundError(f"Dataset '{dataset_id}' not found.")

    df_raw = load_dataframe(ds.file_path, filename=ds.filename)
    rows_before, cols_before = df_raw.shape
    cleaned_df, actions, new_profile = apply_cleaning_plan(df_raw, plan, ds.profile_json)

    cleaned_path = CLEANED_DIR / f"{dataset_id}_cleaned.csv"
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(cleaned_path, index=False)

    run_id = str(uuid.uuid4())
    cleaning_run = CleaningRun(
        id=run_id,
        dataset_id=dataset_id,
        actions_json=plan.model_dump(),
        changelog_json={"actions": [a.model_dump() for a in actions]},
        cleaned_path=str(cleaned_path),
        rows_before=int(rows_before),
        rows_after=int(cleaned_df.shape[0]),
        cols_before=int(cols_before),
        cols_after=int(cleaned_df.shape[1]),
    )
    repo.create_cleaning_run(db, cleaning_run)

    new_score = float(new_profile["quality_report"]["score"])
    repo.update_dataset_cleaned(
        db,
        ds,
        cleaned_path=str(cleaned_path),
        n_rows=int(cleaned_df.shape[0]),
        n_cols=int(cleaned_df.shape[1]),
        profile=new_profile,
        quality_score=new_score,
    )

    return CleaningResponse(
        cleaning_run_id=run_id,
        dataset_id=dataset_id,
        rows_before=int(rows_before),
        rows_after=int(cleaned_df.shape[0]),
        cols_before=int(cols_before),
        cols_after=int(cleaned_df.shape[1]),
        quality_score_after=new_score,
        actions_applied=actions,
        profile=new_profile,
    )
