"""API routes."""

from .recognition import router as recognition_router
from .enrollment import router as enrollment_router
from .employees import router as employees_router
from .attendance import router as attendance_router
from .metrics import router as metrics_router

__all__ = [
    "recognition_router",
    "enrollment_router",
    "employees_router",
    "attendance_router",
    "metrics_router",
]
