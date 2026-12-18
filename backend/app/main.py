"""FastAPI application entry point for MLNexus AutoML Studio."""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api import datasets, experiments, models
from app.core.config import API_V1_PREFIX, APP_TITLE, APP_VERSION, ensure_storage_dirs
from app.core.exceptions import MLNexusError
from app.db.session import init_db


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_storage_dirs()
    init_db()
    yield


app = FastAPI(
    title=APP_TITLE,
    version=APP_VERSION,
    description="Leakage-Free Automated Machine Learning REST API with Intelligent Algorithm Selection, Optuna Tuning, Explainability, and Deployment.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(MLNexusError)
async def mlnexus_exception_handler(_: Request, exc: MLNexusError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message})


@app.get("/health", tags=["System"])
def health_check():
    """Health check endpoint."""
    return {"status": "ok", "service": APP_TITLE, "version": APP_VERSION}


app.include_router(datasets.router, prefix=API_V1_PREFIX)
app.include_router(experiments.router, prefix=API_V1_PREFIX)
app.include_router(models.router, prefix=API_V1_PREFIX)
