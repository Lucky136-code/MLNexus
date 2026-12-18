"""Application configuration and filesystem path definitions."""

from pathlib import Path

# MLNexus/backend/app/core/config.py -> parents[3] is MLNexus/
BASE_DIR = Path(__file__).resolve().parents[3]
BACKEND_DIR = BASE_DIR / "backend"
DATABASE_DIR = BASE_DIR / "database"

UPLOADS_DIR = DATABASE_DIR / "uploads"
CLEANED_DIR = DATABASE_DIR / "cleaned"
ARTIFACTS_DIR = DATABASE_DIR / "artifacts"
REPORTS_DIR = DATABASE_DIR / "reports"

SQLITE_DB_PATH = DATABASE_DIR / "mlnexus.db"
DATABASE_URL = f"sqlite:///{SQLITE_DB_PATH.as_posix()}"

APP_TITLE = "MLNexus — AutoML Studio API"
APP_VERSION = "1.0.0"
API_V1_PREFIX = "/api/v1"

RANDOM_STATE = 42
MAX_UPLOAD_SIZE_MB = 250
MIN_DATASET_ROWS = 10
MIN_DATASET_COLS = 2
DEFAULT_TEST_SIZE = 0.2
DEFAULT_CV_FOLDS = 3
HIGH_CARDINALITY_THRESHOLD = 25
SVM_ROW_CAP = 5000


def ensure_storage_dirs() -> None:
    """Ensure all database and storage directories exist."""
    for directory in (DATABASE_DIR, UPLOADS_DIR, CLEANED_DIR, ARTIFACTS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
