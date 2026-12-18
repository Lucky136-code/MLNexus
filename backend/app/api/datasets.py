"""Dataset upload, profiling, listing, and auditable cleaning endpoints."""

from fastapi import APIRouter, Depends, File, UploadFile
from sqlalchemy.orm import Session

from app.db import repository as repo
from app.db.session import get_db
from app.schemas.dataset import (
    CleaningPlanRequest,
    CleaningResponse,
    DatasetSummary,
    DatasetUploadResponse,
)
from app.services import dataset_service

router = APIRouter(prefix="/datasets", tags=["Datasets"])


@router.post("/upload", response_model=DatasetUploadResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload a CSV, TSV, or Excel file and run automated profiling + quality scoring."""
    raw_bytes = await file.read()
    ds, preview = dataset_service.ingest_dataset(db, raw_bytes, file.filename or "dataset.csv")
    return DatasetUploadResponse(
        id=ds.id,
        filename=ds.filename,
        n_rows=ds.n_rows,
        n_cols=ds.n_cols,
        quality_score=ds.quality_score,
        preview=preview,
        profile=ds.profile_json,
        suggested_cleaning=CleaningPlanRequest(**ds.profile_json["suggested_cleaning"]),
        created_at=ds.created_at,
    )


@router.get("", response_model=list[DatasetSummary])
def list_datasets(db: Session = Depends(get_db)):
    """List recently uploaded datasets."""
    rows = repo.list_datasets(db)
    return [
        DatasetSummary(
            id=d.id,
            filename=d.filename,
            n_rows=d.n_rows,
            n_cols=d.n_cols,
            quality_score=d.quality_score,
            has_cleaned_version=bool(d.cleaned_path),
            created_at=d.created_at,
        )
        for d in rows
    ]


@router.get("/{dataset_id}/profile")
def get_dataset_profile(dataset_id: str, use_cleaned: bool = False, db: Session = Depends(get_db)):
    """Get full profiling statistics, correlation matrix, warnings, and data preview."""
    return dataset_service.get_dataset_profile(db, dataset_id, use_cleaned=use_cleaned)


@router.post("/{dataset_id}/clean", response_model=CleaningResponse)
def clean_dataset(dataset_id: str, plan: CleaningPlanRequest, db: Session = Depends(get_db)):
    """Apply an approved cleaning plan and store a cleaned snapshot with changelog."""
    return dataset_service.apply_dataset_cleaning(db, dataset_id, plan)
