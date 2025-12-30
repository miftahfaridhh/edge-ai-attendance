"""
Postprocessing functions for face detection.

Includes NMS and result formatting.
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class FaceDetection:
    """Face detection result."""
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    landmarks: np.ndarray  # Shape (5, 2) - 5 facial landmarks
    id: Optional[str] = None

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "id": self.id,
            "bbox": {
                "x1": int(self.bbox[0]),
                "y1": int(self.bbox[1]),
                "x2": int(self.bbox[2]),
                "y2": int(self.bbox[3]),
            },
            "confidence": float(self.confidence),
            "landmarks": {
                "left_eye": [float(self.landmarks[0, 0]), float(self.landmarks[0, 1])],
                "right_eye": [float(self.landmarks[1, 0]), float(self.landmarks[1, 1])],
                "nose": [float(self.landmarks[2, 0]), float(self.landmarks[2, 1])],
                "left_mouth": [float(self.landmarks[3, 0]), float(self.landmarks[3, 1])],
                "right_mouth": [float(self.landmarks[4, 0]), float(self.landmarks[4, 1])],
            },
        }

    @property
    def area(self) -> float:
        """Calculate bounding box area."""
        return (self.bbox[2] - self.bbox[0]) * (self.bbox[3] - self.bbox[1])

    @property
    def center(self) -> Tuple[float, float]:
        """Get bounding box center."""
        return (
            (self.bbox[0] + self.bbox[2]) / 2,
            (self.bbox[1] + self.bbox[3]) / 2,
        )


def nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.4,
) -> np.ndarray:
    """
    Non-maximum suppression.

    Args:
        boxes: Bounding boxes, shape (N, 4) as (x1, y1, x2, y2)
        scores: Confidence scores, shape (N,)
        iou_threshold: IoU threshold for suppression

    Returns:
        keep: Indices of boxes to keep
    """
    if len(boxes) == 0:
        return np.array([], dtype=np.int64)

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)

        if order.size == 1:
            break

        # Compute IoU with remaining boxes
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h

        iou = inter / (areas[i] + areas[order[1:]] - inter)

        # Keep boxes with IoU below threshold
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return np.array(keep, dtype=np.int64)


def filter_detections(
    detections: List[FaceDetection],
    min_size: int = 20,
    max_detections: int = 100,
    image_size: Optional[Tuple[int, int]] = None,
) -> List[FaceDetection]:
    """
    Filter detections by various criteria.

    Args:
        detections: List of face detections
        min_size: Minimum face size in pixels
        max_detections: Maximum number of detections to return
        image_size: Optional image size (width, height) for boundary check

    Returns:
        Filtered list of detections
    """
    filtered = []

    for det in detections:
        # Check minimum size
        w = det.bbox[2] - det.bbox[0]
        h = det.bbox[3] - det.bbox[1]
        if w < min_size or h < min_size:
            continue

        # Check boundaries if image size provided
        if image_size is not None:
            img_w, img_h = image_size
            if (det.bbox[0] < 0 or det.bbox[1] < 0 or
                det.bbox[2] > img_w or det.bbox[3] > img_h):
                # Clip to image boundaries
                det.bbox = (
                    max(0, det.bbox[0]),
                    max(0, det.bbox[1]),
                    min(img_w, det.bbox[2]),
                    min(img_h, det.bbox[3]),
                )

        filtered.append(det)

    # Sort by confidence and limit
    filtered.sort(key=lambda x: x.confidence, reverse=True)
    return filtered[:max_detections]


def format_detections(
    boxes: np.ndarray,
    landmarks: np.ndarray,
    scores: np.ndarray,
    keep_indices: np.ndarray,
) -> List[FaceDetection]:
    """
    Format detection results.

    Args:
        boxes: Bounding boxes, shape (N, 4)
        landmarks: Landmarks, shape (N, 10)
        scores: Confidence scores, shape (N,)
        keep_indices: Indices to keep after NMS

    Returns:
        List of FaceDetection objects
    """
    detections = []

    for idx, i in enumerate(keep_indices):
        bbox = tuple(boxes[i].astype(int))
        confidence = float(scores[i])
        lms = landmarks[i].reshape(5, 2)

        det = FaceDetection(
            bbox=bbox,
            confidence=confidence,
            landmarks=lms,
            id=f"face_{idx:03d}",
        )
        detections.append(det)

    return detections


def calculate_face_quality(
    image: np.ndarray,
    detection: FaceDetection,
) -> Dict[str, float]:
    """
    Calculate face quality metrics.

    Args:
        image: Input image
        detection: Face detection

    Returns:
        Dictionary of quality metrics
    """
    x1, y1, x2, y2 = detection.bbox
    face_region = image[y1:y2, x1:x2]

    if face_region.size == 0:
        return {"overall": 0.0, "blur": 0.0, "brightness": 0.0, "size": 0.0}

    # Calculate blur score (Laplacian variance)
    import cv2
    gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY) if len(face_region.shape) == 3 else face_region
    blur_score = cv2.Laplacian(gray, cv2.CV_64F).var()
    blur_normalized = min(blur_score / 500.0, 1.0)  # Normalize to 0-1

    # Calculate brightness
    brightness = gray.mean() / 255.0
    brightness_score = 1.0 - abs(brightness - 0.5) * 2  # Best around 0.5

    # Calculate size score
    face_area = (x2 - x1) * (y2 - y1)
    size_score = min(face_area / (112 * 112), 1.0)  # Normalize based on target size

    # Overall quality
    overall = (blur_normalized * 0.4 + brightness_score * 0.3 + size_score * 0.3)

    return {
        "overall": round(overall, 3),
        "blur": round(blur_normalized, 3),
        "brightness": round(brightness_score, 3),
        "size": round(size_score, 3),
    }
