"""Recognition and enrollment schemas."""

from datetime import datetime
from typing import Optional, List, Dict
from uuid import UUID

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    """Face bounding box."""
    x1: int
    y1: int
    x2: int
    y2: int


class Landmarks(BaseModel):
    """Facial landmarks."""
    left_eye: List[float]
    right_eye: List[float]
    nose: List[float]
    left_mouth: List[float]
    right_mouth: List[float]


class FaceDetectionResult(BaseModel):
    """Face detection result."""
    face_id: str
    bbox: BoundingBox
    confidence: float
    landmarks: Optional[Landmarks] = None


class RecognitionResultSchema(BaseModel):
    """Recognition result."""
    face_id: str
    bbox: BoundingBox
    confidence: float
    employee_id: Optional[str] = None
    employee_name: Optional[str] = None
    similarity: float = 0.0
    is_recognized: bool = False
    is_real: bool = True
    liveness_score: float = 1.0
    quality_score: float = 0.0
    attendance_action: Optional[str] = None  # check_in, check_out, duplicate


class RecognitionResponse(BaseModel):
    """Recognition API response."""
    success: bool
    message: str
    faces: List[RecognitionResultSchema]
    metrics: Dict[str, float]
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class EnrollmentSession(BaseModel):
    """Enrollment session."""
    session_id: str
    employee_id: str
    angles_required: List[str] = ["front", "left", "right", "up", "down"]
    angles_captured: List[str] = []
    is_complete: bool = False
    started_at: datetime
    expires_at: datetime


class EnrollmentCaptureRequest(BaseModel):
    """Enrollment capture request."""
    session_id: str
    angle: str = Field(..., pattern="^(front|left|right|up|down)$")


class EnrollmentCaptureResponse(BaseModel):
    """Enrollment capture response."""
    success: bool
    message: str
    angle: str
    quality_score: float
    remaining_angles: List[str]
    is_complete: bool


class EnrollmentStartRequest(BaseModel):
    """Start enrollment request."""
    employee_id: str


class EnrollmentStartResponse(BaseModel):
    """Start enrollment response."""
    success: bool
    message: str
    session: EnrollmentSession


class EnrollmentCompleteResponse(BaseModel):
    """Complete enrollment response."""
    success: bool
    message: str
    employee_id: str
    total_embeddings: int


class FaceQuality(BaseModel):
    """Face quality metrics."""
    overall: float
    blur: float
    brightness: float
    size: float


class LivenessCheck(BaseModel):
    """Liveness check result."""
    is_real: bool
    score: float
    method: str = "minifasnet"


class StreamConfig(BaseModel):
    """Stream configuration."""
    source: str = "0"  # Camera index or RTSP URL
    detection_threshold: float = Field(default=0.7, ge=0.1, le=1.0)
    recognition_threshold: float = Field(default=0.4, ge=0.1, le=1.0)
    enable_antispoofing: bool = True
    skip_frames: int = Field(default=0, ge=0, le=10)
