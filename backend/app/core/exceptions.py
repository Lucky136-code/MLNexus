"""Custom domain exceptions and FastAPI exception handlers."""

from fastapi import HTTPException, status


class MLNexusError(Exception):
    """Base domain exception for MLNexus."""

    def __init__(self, message: str, status_code: int = status.HTTP_400_BAD_REQUEST):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class DatasetValidationError(MLNexusError):
    """Raised when an uploaded dataset fails format or quality validation."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_422_UNPROCESSABLE_ENTITY)


class ResourceNotFoundError(MLNexusError):
    """Raised when a requested dataset, experiment, or model run is missing."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_404_NOT_FOUND)


class PipelineExecutionError(MLNexusError):
    """Raised when training, tuning, or inference encounters an unrecoverable error."""

    def __init__(self, message: str):
        super().__init__(message, status_code=status.HTTP_500_INTERNAL_SERVER_ERROR)


def to_http_exception(exc: MLNexusError) -> HTTPException:
    """Convert a domain exception into an HTTPException."""
    return HTTPException(status_code=exc.status_code, detail=exc.message)
