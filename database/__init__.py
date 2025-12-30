"""Database module."""

from .base import Base, engine, async_session_maker, get_session, init_db, drop_db
from .models import Employee, FaceEmbedding, Attendance, AuditLog
from .repository import (
    EmployeeRepository,
    FaceEmbeddingRepository,
    AttendanceRepository,
    AuditLogRepository,
)

__all__ = [
    "Base",
    "engine",
    "async_session_maker",
    "get_session",
    "init_db",
    "drop_db",
    "Employee",
    "FaceEmbedding",
    "Attendance",
    "AuditLog",
    "EmployeeRepository",
    "FaceEmbeddingRepository",
    "AttendanceRepository",
    "AuditLogRepository",
]
