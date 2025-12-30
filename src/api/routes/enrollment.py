"""Enrollment API routes."""

import logging
import secrets
from datetime import datetime, timedelta
from typing import Dict, Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, Query

from src.api.schemas import (
    EnrollmentStartRequest,
    EnrollmentStartResponse,
    EnrollmentCaptureRequest,
    EnrollmentCaptureResponse,
    EnrollmentCompleteResponse,
    EnrollmentSession,
)
from src.api.deps import get_face_pipeline, get_db_session
from database import EmployeeRepository, FaceEmbeddingRepository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/enroll", tags=["enrollment"])

# In-memory enrollment sessions (for simplicity; use Redis in production)
_enrollment_sessions: Dict[str, EnrollmentSession] = {}

# Required angles for enrollment
REQUIRED_ANGLES = ["front", "left", "right", "up", "down"]
SESSION_TIMEOUT_MINUTES = 10


def _get_session(session_id: str) -> EnrollmentSession:
    """Get enrollment session or raise error."""
    session = _enrollment_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Enrollment session not found")

    if datetime.utcnow() > session.expires_at:
        del _enrollment_sessions[session_id]
        raise HTTPException(status_code=410, detail="Enrollment session expired")

    return session


@router.post("/start", response_model=EnrollmentStartResponse)
async def start_enrollment(
    request: EnrollmentStartRequest,
    pipeline = Depends(get_face_pipeline),
    db = Depends(get_db_session),
):
    """
    Start enrollment session for an employee.

    Creates a new session that allows capturing face images from multiple angles.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    # Verify employee exists
    repo = EmployeeRepository(db)
    employee = await repo.get_by_employee_id(request.employee_id)
    if not employee:
        raise HTTPException(status_code=404, detail="Employee not found")

    if employee.is_enrolled:
        raise HTTPException(status_code=400, detail="Employee already enrolled")

    # Create session
    session_id = secrets.token_urlsafe(16)
    session = EnrollmentSession(
        session_id=session_id,
        employee_id=request.employee_id,
        angles_required=REQUIRED_ANGLES.copy(),
        angles_captured=[],
        is_complete=False,
        started_at=datetime.utcnow(),
        expires_at=datetime.utcnow() + timedelta(minutes=SESSION_TIMEOUT_MINUTES),
    )

    _enrollment_sessions[session_id] = session

    return EnrollmentStartResponse(
        success=True,
        message="Enrollment session started",
        session=session,
    )


@router.post("/capture", response_model=EnrollmentCaptureResponse)
async def capture_face(
    file: UploadFile = File(...),
    session_id: str = Query(..., description="Enrollment session ID"),
    angle: str = Query(..., description="Face angle", pattern="^(front|left|right|up|down)$"),
    pipeline = Depends(get_face_pipeline),
    db = Depends(get_db_session),
):
    """
    Capture face for enrollment.

    Validates face quality and stores embedding for the specified angle.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    # Get session
    session = _get_session(session_id)

    if angle in session.angles_captured:
        raise HTTPException(status_code=400, detail=f"Angle '{angle}' already captured")

    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Enroll face
    success, result, message = pipeline.enroll_face(
        image=image,
        employee_id=session.employee_id,
        angle=angle,
    )

    if not success:
        return EnrollmentCaptureResponse(
            success=False,
            message=message,
            angle=angle,
            quality_score=0.0,
            remaining_angles=[a for a in session.angles_required if a not in session.angles_captured],
            is_complete=False,
        )

    # Update session
    session.angles_captured.append(angle)
    session.is_complete = set(session.angles_captured) == set(session.angles_required)

    remaining = [a for a in session.angles_required if a not in session.angles_captured]

    return EnrollmentCaptureResponse(
        success=True,
        message=message,
        angle=angle,
        quality_score=result.quality_score if result else 0.0,
        remaining_angles=remaining,
        is_complete=session.is_complete,
    )


@router.post("/complete/{session_id}", response_model=EnrollmentCompleteResponse)
async def complete_enrollment(
    session_id: str,
    pipeline = Depends(get_face_pipeline),
    db = Depends(get_db_session),
):
    """
    Complete enrollment session.

    Finalizes enrollment and marks employee as enrolled.
    Requires at least 'front' angle to be captured.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    session = _get_session(session_id)

    # Check minimum requirement (at least front angle)
    if "front" not in session.angles_captured:
        raise HTTPException(
            status_code=400,
            detail="At least 'front' angle must be captured"
        )

    # Update employee as enrolled
    repo = EmployeeRepository(db)
    employee = await repo.get_by_employee_id(session.employee_id)
    if employee:
        await repo.update(employee.id, is_enrolled=True)

    # Save embeddings
    pipeline.save_embeddings()

    # Get total embeddings
    total = len(session.angles_captured)

    # Clean up session
    del _enrollment_sessions[session_id]

    return EnrollmentCompleteResponse(
        success=True,
        message=f"Enrollment completed with {total} face captures",
        employee_id=session.employee_id,
        total_embeddings=total,
    )


@router.delete("/{employee_id}")
async def remove_enrollment(
    employee_id: str,
    pipeline = Depends(get_face_pipeline),
    db = Depends(get_db_session),
):
    """
    Remove employee's face enrollment.

    Deletes all face embeddings for the employee.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    # Remove from pipeline
    removed = pipeline.remove_employee(employee_id)

    # Update employee
    repo = EmployeeRepository(db)
    employee = await repo.get_by_employee_id(employee_id)
    if employee:
        await repo.update(employee.id, is_enrolled=False)

    # Remove from database
    if employee:
        emb_repo = FaceEmbeddingRepository(db)
        await emb_repo.delete_by_employee(employee.id)

    return {
        "success": removed,
        "message": f"Enrollment removed for {employee_id}" if removed else "Employee not found",
    }


@router.get("/session/{session_id}")
async def get_session_status(session_id: str):
    """Get enrollment session status."""
    session = _get_session(session_id)
    return {
        "session": session,
        "remaining_angles": [a for a in session.angles_required if a not in session.angles_captured],
    }


@router.delete("/session/{session_id}")
async def cancel_enrollment(
    session_id: str,
    pipeline = Depends(get_face_pipeline),
):
    """Cancel enrollment session."""
    session = _enrollment_sessions.get(session_id)
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    # Remove any captured embeddings
    if pipeline:
        pipeline.remove_employee(session.employee_id)

    del _enrollment_sessions[session_id]

    return {"success": True, "message": "Enrollment session cancelled"}
