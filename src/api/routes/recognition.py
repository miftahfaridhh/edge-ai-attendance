"""Recognition API routes."""

import logging
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from fastapi import APIRouter, File, UploadFile, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse

from src.api.schemas import (
    RecognitionResponse,
    RecognitionResultSchema,
    BoundingBox,
    StreamConfig,
)
from src.api.deps import get_face_pipeline, get_attendance_tracker

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/recognize", tags=["recognition"])


@router.post("", response_model=RecognitionResponse)
async def recognize_face(
    file: UploadFile = File(...),
    skip_antispoofing: bool = Query(False, description="Skip anti-spoofing check"),
    pipeline = Depends(get_face_pipeline),
    tracker = Depends(get_attendance_tracker),
):
    """
    Recognize faces in uploaded image.

    - Detects all faces in the image
    - Performs liveness check (unless skipped)
    - Matches against enrolled employees
    - Records attendance if recognized
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    # Read image
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Run recognition
    results, metrics = pipeline.recognize(image, skip_antispoofing=skip_antispoofing)

    # Process results and record attendance
    face_results = []
    for result in results:
        face_schema = RecognitionResultSchema(
            face_id=result.face_id,
            bbox=BoundingBox(
                x1=result.bbox[0],
                y1=result.bbox[1],
                x2=result.bbox[2],
                y2=result.bbox[3],
            ),
            confidence=result.confidence,
            employee_id=result.employee_id,
            similarity=result.similarity,
            is_recognized=result.is_recognized,
            is_real=result.is_real,
            liveness_score=result.liveness_score,
            quality_score=result.quality_score,
        )

        # Record attendance if recognized and real
        if result.is_recognized and result.is_real and tracker:
            event = tracker.process_recognition(
                employee_id=result.employee_id,
                confidence=result.similarity,
                liveness_score=result.liveness_score,
                face_id=result.face_id,
            )
            face_schema.attendance_action = event.action.value

        face_results.append(face_schema)

    return RecognitionResponse(
        success=True,
        message=f"Detected {len(results)} face(s)",
        faces=face_results,
        metrics=metrics.to_dict(),
    )


@router.post("/detect")
async def detect_faces(
    file: UploadFile = File(...),
    pipeline = Depends(get_face_pipeline),
):
    """
    Detect faces in image without recognition.

    Returns bounding boxes and landmarks only.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    detections, detection_time = pipeline.detect_faces(image)

    return {
        "success": True,
        "faces": [det.to_dict() for det in detections],
        "count": len(detections),
        "detection_ms": round(detection_time, 2),
    }


@router.post("/liveness")
async def check_liveness(
    file: UploadFile = File(...),
    x1: int = Query(..., description="Bounding box x1"),
    y1: int = Query(..., description="Bounding box y1"),
    x2: int = Query(..., description="Bounding box x2"),
    y2: int = Query(..., description="Bounding box y2"),
    pipeline = Depends(get_face_pipeline),
):
    """
    Check liveness for a specific face region.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    is_real, score, check_time = pipeline.check_liveness(image, (x1, y1, x2, y2))

    return {
        "success": True,
        "is_real": is_real,
        "liveness_score": round(score, 4),
        "check_ms": round(check_time, 2),
    }


@router.get("/stats")
async def get_recognition_stats(
    pipeline = Depends(get_face_pipeline),
):
    """Get recognition pipeline statistics."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Face pipeline not initialized")

    return {
        "num_employees": pipeline.num_employees,
        "avg_frame_time_ms": round(pipeline.avg_frame_time, 2),
        "fps": round(pipeline.fps, 1),
        "detector_avg_ms": round(pipeline.detector.avg_inference_time, 2),
        "recognizer_avg_ms": round(pipeline.recognizer.avg_inference_time, 2),
    }
