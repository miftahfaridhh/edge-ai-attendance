"""API schemas."""

from .employee import (
    EmployeeBase,
    EmployeeCreate,
    EmployeeUpdate,
    EmployeeResponse,
    EmployeeListResponse,
    EmployeeStats,
)
from .attendance import (
    AttendanceBase,
    AttendanceCreate,
    AttendanceCheckOut,
    AttendanceResponse,
    AttendanceWithEmployee,
    AttendanceListResponse,
    AttendanceSummary,
    AttendanceReport,
    AttendanceFilter,
)
from .recognition import (
    BoundingBox,
    Landmarks,
    FaceDetectionResult,
    RecognitionResultSchema,
    RecognitionResponse,
    EnrollmentSession,
    EnrollmentCaptureRequest,
    EnrollmentCaptureResponse,
    EnrollmentStartRequest,
    EnrollmentStartResponse,
    EnrollmentCompleteResponse,
    FaceQuality,
    LivenessCheck,
    StreamConfig,
)

__all__ = [
    # Employee
    "EmployeeBase",
    "EmployeeCreate",
    "EmployeeUpdate",
    "EmployeeResponse",
    "EmployeeListResponse",
    "EmployeeStats",
    # Attendance
    "AttendanceBase",
    "AttendanceCreate",
    "AttendanceCheckOut",
    "AttendanceResponse",
    "AttendanceWithEmployee",
    "AttendanceListResponse",
    "AttendanceSummary",
    "AttendanceReport",
    "AttendanceFilter",
    # Recognition
    "BoundingBox",
    "Landmarks",
    "FaceDetectionResult",
    "RecognitionResultSchema",
    "RecognitionResponse",
    "EnrollmentSession",
    "EnrollmentCaptureRequest",
    "EnrollmentCaptureResponse",
    "EnrollmentStartRequest",
    "EnrollmentStartResponse",
    "EnrollmentCompleteResponse",
    "FaceQuality",
    "LivenessCheck",
    "StreamConfig",
]
