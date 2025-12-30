"""
Anchor generation for RetinaFace.

Generates prior boxes (anchors) for face detection.
"""

import numpy as np
from itertools import product
from typing import List, Tuple


def generate_anchors(
    image_size: Tuple[int, int] = (320, 320),
    steps: List[int] = [8, 16, 32],
    min_sizes: List[List[int]] = [[16, 32], [64, 128], [256, 512]],
) -> np.ndarray:
    """
    Generate anchor boxes for RetinaFace.

    Args:
        image_size: Input image size (height, width)
        steps: Feature map strides
        min_sizes: Anchor sizes for each feature level

    Returns:
        anchors: Array of shape (num_anchors, 4) with (cx, cy, w, h)
    """
    height, width = image_size
    feature_maps = [
        (int(np.ceil(height / step)), int(np.ceil(width / step)))
        for step in steps
    ]

    anchors = []
    for k, (fh, fw) in enumerate(feature_maps):
        for i, j in product(range(fh), range(fw)):
            for min_size in min_sizes[k]:
                # Normalized center coordinates
                cx = (j + 0.5) * steps[k] / width
                cy = (i + 0.5) * steps[k] / height
                # Normalized width and height
                s_kx = min_size / width
                s_ky = min_size / height
                anchors.append([cx, cy, s_kx, s_ky])

    return np.array(anchors, dtype=np.float32)


def decode_boxes(
    loc: np.ndarray,
    priors: np.ndarray,
    variances: List[float] = [0.1, 0.2],
) -> np.ndarray:
    """
    Decode bounding box predictions.

    Args:
        loc: Predicted offsets, shape (num_anchors, 4)
        priors: Prior boxes (anchors), shape (num_anchors, 4)
        variances: Variance values for decoding

    Returns:
        boxes: Decoded boxes, shape (num_anchors, 4) as (x1, y1, x2, y2)
    """
    # Decode center coordinates
    cx = priors[:, 0] + loc[:, 0] * variances[0] * priors[:, 2]
    cy = priors[:, 1] + loc[:, 1] * variances[0] * priors[:, 3]

    # Decode width and height
    w = priors[:, 2] * np.exp(loc[:, 2] * variances[1])
    h = priors[:, 3] * np.exp(loc[:, 3] * variances[1])

    # Convert to (x1, y1, x2, y2) format
    boxes = np.stack([
        cx - w / 2,
        cy - h / 2,
        cx + w / 2,
        cy + h / 2,
    ], axis=1)

    return boxes


def decode_landmarks(
    landms: np.ndarray,
    priors: np.ndarray,
    variances: List[float] = [0.1, 0.2],
) -> np.ndarray:
    """
    Decode landmark predictions.

    Args:
        landms: Predicted landmark offsets, shape (num_anchors, 10)
        priors: Prior boxes (anchors), shape (num_anchors, 4)
        variances: Variance values for decoding

    Returns:
        landmarks: Decoded landmarks, shape (num_anchors, 10)
    """
    landmarks = np.zeros_like(landms)

    # Decode 5 landmarks (x, y for each)
    for i in range(5):
        landmarks[:, 2 * i] = priors[:, 0] + landms[:, 2 * i] * variances[0] * priors[:, 2]
        landmarks[:, 2 * i + 1] = priors[:, 1] + landms[:, 2 * i + 1] * variances[0] * priors[:, 3]

    return landmarks


class AnchorGenerator:
    """Anchor generator with caching."""

    def __init__(
        self,
        image_size: Tuple[int, int] = (320, 320),
        steps: List[int] = [8, 16, 32],
        min_sizes: List[List[int]] = [[16, 32], [64, 128], [256, 512]],
    ):
        """
        Initialize anchor generator.

        Args:
            image_size: Input image size (height, width)
            steps: Feature map strides
            min_sizes: Anchor sizes for each feature level
        """
        self.image_size = image_size
        self.steps = steps
        self.min_sizes = min_sizes
        self._anchors = None

    @property
    def anchors(self) -> np.ndarray:
        """Get cached anchors."""
        if self._anchors is None:
            self._anchors = generate_anchors(
                self.image_size,
                self.steps,
                self.min_sizes,
            )
        return self._anchors

    def decode(
        self,
        loc: np.ndarray,
        conf: np.ndarray,
        landms: np.ndarray,
        scale: Tuple[int, int],
        conf_threshold: float = 0.5,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Decode network output to boxes, landmarks, and scores.

        Args:
            loc: Box predictions, shape (1, num_anchors, 4)
            conf: Confidence predictions, shape (1, num_anchors, 2)
            landms: Landmark predictions, shape (1, num_anchors, 10)
            scale: Original image scale (width, height)
            conf_threshold: Confidence threshold

        Returns:
            boxes: Decoded boxes in original image coordinates
            landmarks: Decoded landmarks in original image coordinates
            scores: Confidence scores
        """
        # Remove batch dimension
        loc = loc.squeeze(0)
        conf = conf.squeeze(0)
        landms = landms.squeeze(0)

        # Get face confidence (second column)
        scores = conf[:, 1]

        # Filter by confidence
        mask = scores > conf_threshold
        if not np.any(mask):
            return np.array([]), np.array([]), np.array([])

        loc = loc[mask]
        landms = landms[mask]
        scores = scores[mask]
        priors = self.anchors[mask]

        # Decode boxes and landmarks
        boxes = decode_boxes(loc, priors)
        landmarks = decode_landmarks(landms, priors)

        # Scale to original image size
        scale_w, scale_h = scale
        boxes[:, [0, 2]] *= scale_w
        boxes[:, [1, 3]] *= scale_h

        for i in range(5):
            landmarks[:, 2 * i] *= scale_w
            landmarks[:, 2 * i + 1] *= scale_h

        return boxes, landmarks, scores
