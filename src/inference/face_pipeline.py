"""
Face recognition pipeline.

Combines face detection, alignment, anti-spoofing, and recognition.
"""

import logging
import time
from pathlib import Path
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass, field
from datetime import datetime

import cv2
import numpy as np

from src.models.face_detection import RetinaFaceDetector, FaceDetection, calculate_face_quality
from src.models.face_recognition import (
    ArcFaceRecognizer,
    align_face,
    EmbeddingStore,
    FaceMatcher,
    MatchResult,
)
from src.models.anti_spoofing import AntiSpoofingDetector, DummyAntiSpoofing

logger = logging.getLogger(__name__)


@dataclass
class RecognitionResult:
    """Face recognition result."""
    face_id: str
    bbox: Tuple[int, int, int, int]
    landmarks: np.ndarray
    confidence: float  # Detection confidence

    # Recognition results
    employee_id: Optional[str] = None
    similarity: float = 0.0
    is_recognized: bool = False

    # Anti-spoofing results
    is_real: bool = True
    liveness_score: float = 1.0

    # Quality metrics
    quality_score: float = 0.0

    # Timing
    detection_ms: float = 0.0
    recognition_ms: float = 0.0
    antispoofing_ms: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "face_id": self.face_id,
            "bbox": {
                "x1": int(self.bbox[0]),
                "y1": int(self.bbox[1]),
                "x2": int(self.bbox[2]),
                "y2": int(self.bbox[3]),
            },
            "confidence": round(self.confidence, 4),
            "employee_id": self.employee_id,
            "similarity": round(self.similarity, 4),
            "is_recognized": self.is_recognized,
            "is_real": self.is_real,
            "liveness_score": round(self.liveness_score, 4),
            "quality_score": round(self.quality_score, 4),
            "timing": {
                "detection_ms": round(self.detection_ms, 2),
                "recognition_ms": round(self.recognition_ms, 2),
                "antispoofing_ms": round(self.antispoofing_ms, 2),
            },
        }


@dataclass
class PipelineMetrics:
    """Pipeline performance metrics."""
    total_ms: float = 0.0
    detection_ms: float = 0.0
    recognition_ms: float = 0.0
    antispoofing_ms: float = 0.0
    num_faces: int = 0
    fps: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "total_ms": round(self.total_ms, 2),
            "detection_ms": round(self.detection_ms, 2),
            "recognition_ms": round(self.recognition_ms, 2),
            "antispoofing_ms": round(self.antispoofing_ms, 2),
            "num_faces": self.num_faces,
            "fps": round(self.fps, 1),
        }


class FacePipeline:
    """
    Complete face recognition pipeline.

    Flow:
    1. Face detection (RetinaFace)
    2. Face alignment (5-point landmarks)
    3. Anti-spoofing check (MiniFASNet)
    4. Face embedding extraction (ArcFace)
    5. Embedding matching (cosine similarity)
    """

    def __init__(
        self,
        detector_path: str,
        recognizer_path: str,
        antispoofing_path: Optional[str] = None,
        embedding_store_path: Optional[str] = None,
        detection_threshold: float = 0.7,
        recognition_threshold: float = 0.4,
        liveness_threshold: float = 0.5,
        device: str = "cuda",
    ):
        """
        Initialize face pipeline.

        Args:
            detector_path: Path to face detection model
            recognizer_path: Path to face recognition model
            antispoofing_path: Optional path to anti-spoofing model
            embedding_store_path: Optional path to embedding store
            detection_threshold: Face detection confidence threshold
            recognition_threshold: Face recognition similarity threshold
            liveness_threshold: Anti-spoofing liveness threshold
            device: Device to use ('cuda' or 'cpu')
        """
        logger.info("Initializing face pipeline...")

        # Load face detector
        self.detector = RetinaFaceDetector(
            model_path=detector_path,
            conf_threshold=detection_threshold,
            device=device,
        )

        # Load face recognizer
        self.recognizer = ArcFaceRecognizer(
            model_path=recognizer_path,
            device=device,
        )

        # Load anti-spoofing (or use dummy)
        if antispoofing_path and Path(antispoofing_path).exists():
            self.antispoofing = AntiSpoofingDetector(
                model_path=antispoofing_path,
                threshold=liveness_threshold,
                device=device,
            )
        else:
            logger.warning("Anti-spoofing model not provided, using dummy detector")
            self.antispoofing = DummyAntiSpoofing(threshold=liveness_threshold)

        # Initialize embedding store
        self.embedding_store = EmbeddingStore(
            storage_path=embedding_store_path,
        )

        # Initialize matcher
        self.matcher = FaceMatcher(
            threshold=recognition_threshold,
        )

        # Thresholds
        self.detection_threshold = detection_threshold
        self.recognition_threshold = recognition_threshold
        self.liveness_threshold = liveness_threshold

        # Metrics
        self._frame_times: List[float] = []

        logger.info("Face pipeline initialized successfully")

    def detect_faces(
        self,
        image: np.ndarray,
    ) -> Tuple[List[FaceDetection], float]:
        """
        Detect faces in image.

        Args:
            image: Input image (BGR)

        Returns:
            (detections, detection_time_ms)
        """
        start = time.perf_counter()
        detections = self.detector.detect(image)
        detection_time = (time.perf_counter() - start) * 1000
        return detections, detection_time

    def extract_embedding(
        self,
        image: np.ndarray,
        landmarks: np.ndarray,
    ) -> Tuple[np.ndarray, float]:
        """
        Extract face embedding.

        Args:
            image: Input image (BGR)
            landmarks: 5-point facial landmarks

        Returns:
            (embedding, extraction_time_ms)
        """
        start = time.perf_counter()
        embedding = self.recognizer.get_embedding(image, landmarks)
        extraction_time = (time.perf_counter() - start) * 1000
        return embedding, extraction_time

    def check_liveness(
        self,
        image: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ) -> Tuple[bool, float, float]:
        """
        Check face liveness.

        Args:
            image: Input image (BGR)
            bbox: Face bounding box

        Returns:
            (is_real, liveness_score, check_time_ms)
        """
        start = time.perf_counter()
        is_real, score = self.antispoofing.check_liveness(image, bbox)
        check_time = (time.perf_counter() - start) * 1000
        return is_real, score, check_time

    def recognize(
        self,
        image: np.ndarray,
        skip_antispoofing: bool = False,
    ) -> Tuple[List[RecognitionResult], PipelineMetrics]:
        """
        Recognize faces in image.

        Args:
            image: Input image (BGR)
            skip_antispoofing: Skip anti-spoofing check

        Returns:
            (recognition_results, pipeline_metrics)
        """
        total_start = time.perf_counter()

        # Detect faces
        detections, detection_time = self.detect_faces(image)

        results = []
        total_recognition_time = 0.0
        total_antispoofing_time = 0.0

        for idx, det in enumerate(detections):
            result = RecognitionResult(
                face_id=f"face_{idx:03d}",
                bbox=det.bbox,
                landmarks=det.landmarks,
                confidence=det.confidence,
                detection_ms=detection_time / len(detections) if detections else 0,
            )

            # Calculate face quality
            quality = calculate_face_quality(image, det)
            result.quality_score = quality["overall"]

            # Anti-spoofing check
            if not skip_antispoofing:
                is_real, liveness, antispoofing_time = self.check_liveness(image, det.bbox)
                result.is_real = is_real
                result.liveness_score = liveness
                result.antispoofing_ms = antispoofing_time
                total_antispoofing_time += antispoofing_time

                # Skip recognition if spoof detected
                if not is_real:
                    results.append(result)
                    continue

            # Extract embedding and match
            embedding, recognition_time = self.extract_embedding(image, det.landmarks)
            result.recognition_ms = recognition_time
            total_recognition_time += recognition_time

            # Match against database
            match = self.embedding_store.search_best_match(
                embedding,
                threshold=self.recognition_threshold,
            )

            if match:
                result.employee_id = match[0]
                result.similarity = match[1]
                result.is_recognized = True

            results.append(result)

        # Calculate metrics
        total_time = (time.perf_counter() - total_start) * 1000
        self._frame_times.append(total_time)
        if len(self._frame_times) > 100:
            self._frame_times.pop(0)

        metrics = PipelineMetrics(
            total_ms=total_time,
            detection_ms=detection_time,
            recognition_ms=total_recognition_time,
            antispoofing_ms=total_antispoofing_time,
            num_faces=len(detections),
            fps=1000.0 / total_time if total_time > 0 else 0,
        )

        return results, metrics

    def enroll_face(
        self,
        image: np.ndarray,
        employee_id: str,
        angle: str = "front",
    ) -> Tuple[bool, Optional[RecognitionResult], str]:
        """
        Enroll a face for an employee.

        Args:
            image: Input image (BGR)
            employee_id: Employee identifier
            angle: Face angle (front, left, right, up, down)

        Returns:
            (success, recognition_result, message)
        """
        # Detect faces
        detections, _ = self.detect_faces(image)

        if not detections:
            return False, None, "No face detected"

        if len(detections) > 1:
            return False, None, "Multiple faces detected, please show only one face"

        det = detections[0]

        # Check face quality
        quality = calculate_face_quality(image, det)
        if quality["overall"] < 0.5:
            return False, None, f"Face quality too low ({quality['overall']:.2f})"

        # Check liveness
        is_real, liveness, _ = self.check_liveness(image, det.bbox)
        if not is_real:
            return False, None, f"Liveness check failed ({liveness:.2f})"

        # Extract embedding
        embedding, _ = self.extract_embedding(image, det.landmarks)

        # Store embedding
        success = self.embedding_store.add_embedding(
            employee_id=employee_id,
            embedding=embedding,
            angle=angle,
            quality_score=quality["overall"],
        )

        if not success:
            return False, None, "Failed to store embedding"

        # Create result
        result = RecognitionResult(
            face_id="enrolled",
            bbox=det.bbox,
            landmarks=det.landmarks,
            confidence=det.confidence,
            employee_id=employee_id,
            is_real=is_real,
            liveness_score=liveness,
            quality_score=quality["overall"],
        )

        return True, result, f"Face enrolled successfully (angle: {angle})"

    def remove_employee(self, employee_id: str) -> bool:
        """Remove employee from database."""
        return self.embedding_store.remove_employee(employee_id)

    def save_embeddings(self, path: Optional[str] = None):
        """Save embeddings to file."""
        self.embedding_store.save(path)

    @property
    def num_employees(self) -> int:
        """Number of enrolled employees."""
        return self.embedding_store.num_employees

    @property
    def avg_frame_time(self) -> float:
        """Average frame processing time in ms."""
        if not self._frame_times:
            return 0.0
        return sum(self._frame_times) / len(self._frame_times)

    @property
    def fps(self) -> float:
        """Current FPS."""
        avg_time = self.avg_frame_time
        return 1000.0 / avg_time if avg_time > 0 else 0.0

    def benchmark(
        self,
        iterations: int = 100,
        warmup: int = 10,
    ) -> Dict[str, Any]:
        """
        Run pipeline benchmark.

        Args:
            iterations: Number of iterations
            warmup: Number of warmup iterations

        Returns:
            Benchmark results
        """
        # Create dummy image with face-like content
        dummy = np.random.randint(100, 200, (480, 640, 3), dtype=np.uint8)

        # Warmup
        for _ in range(warmup):
            self.recognize(dummy, skip_antispoofing=True)

        # Benchmark
        self._frame_times.clear()
        times = []

        for _ in range(iterations):
            start = time.perf_counter()
            self.recognize(dummy, skip_antispoofing=True)
            times.append((time.perf_counter() - start) * 1000)

        return {
            "iterations": iterations,
            "avg_total_ms": np.mean(times),
            "min_ms": np.min(times),
            "max_ms": np.max(times),
            "std_ms": np.std(times),
            "fps": 1000.0 / np.mean(times),
            "detector_avg_ms": self.detector.avg_inference_time,
            "recognizer_avg_ms": self.recognizer.avg_inference_time,
        }

    def draw_results(
        self,
        image: np.ndarray,
        results: List[RecognitionResult],
        draw_landmarks: bool = True,
    ) -> np.ndarray:
        """
        Draw recognition results on image.

        Args:
            image: Input image (BGR)
            results: Recognition results
            draw_landmarks: Whether to draw landmarks

        Returns:
            Annotated image
        """
        output = image.copy()

        for result in results:
            x1, y1, x2, y2 = result.bbox

            # Choose color based on status
            if not result.is_real:
                color = (0, 0, 255)  # Red for spoof
                label = "SPOOF"
            elif result.is_recognized:
                color = (0, 255, 0)  # Green for recognized
                label = f"{result.employee_id} ({result.similarity:.2f})"
            else:
                color = (255, 165, 0)  # Orange for unknown
                label = "Unknown"

            # Draw bounding box
            cv2.rectangle(output, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(
                output,
                (x1, y1 - label_size[1] - 10),
                (x1 + label_size[0], y1),
                color,
                -1,
            )
            cv2.putText(
                output,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )

            # Draw landmarks
            if draw_landmarks and result.landmarks is not None:
                for point in result.landmarks:
                    cv2.circle(output, (int(point[0]), int(point[1])), 2, color, -1)

        return output
