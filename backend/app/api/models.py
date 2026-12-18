"""Model explainability, artifact download, and live single/batch prediction endpoints."""

from pathlib import Path
from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from app.core.exceptions import ResourceNotFoundError
from app.db import repository as repo
from app.db.session import get_db
from app.schemas.prediction import (
    BatchPredictionResponse,
    ModelExplainResponse,
    SinglePredictionRequest,
    SinglePredictionResponse,
)
from app.services import inference_service

router = APIRouter(prefix="/models", tags=["Models & Inference"])


@router.get("/{run_id}/explain", response_model=ModelExplainResponse)
def explain_model(run_id: str, db: Session = Depends(get_db)):
    """Return global feature importance and explainability data for a model run."""
    return inference_service.get_model_explanation(db, run_id)


@router.get("/{run_id}/download")
def download_model(run_id: str, db: Session = Depends(get_db)):
    """Download the serialized fitted preprocessing + model pipeline (.joblib)."""
    run = repo.get_model_run(db, run_id)
    if run is None or not run.artifact_path or not Path(run.artifact_path).exists():
        raise ResourceNotFoundError(f"Model artifact for run '{run_id}' not found.")
    filename = f"mlnexus_{run.model_name.lower().replace(' ', '_')}_{run.id[:8]}.joblib"
    return FileResponse(path=run.artifact_path, filename=filename, media_type="application/octet-stream")


@router.post("/{run_id}/predict", response_model=SinglePredictionResponse)
def predict_single(run_id: str, req: SinglePredictionRequest, db: Session = Depends(get_db)):
    """Run single-record prediction + optional local feature contribution explanation."""
    return inference_service.predict_single(db, run_id, req)


@router.post("/{run_id}/predict-batch", response_model=BatchPredictionResponse)
async def predict_batch(run_id: str, file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Run batch predictions on an uploaded CSV, TSV, or Excel file."""
    raw_bytes = await file.read()
    return inference_service.predict_batch(db, run_id, raw_bytes, file.filename or "batch.csv")
