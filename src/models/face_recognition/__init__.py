"""Face recognition module."""

from .arcface import ArcFaceRecognizer, align_face, get_affine_transform, REFERENCE_LANDMARKS
from .embedding_store import EmbeddingStore, FaceEmbeddingRecord
from .matcher import (
    FaceMatcher,
    MatchResult,
    cosine_similarity,
    euclidean_distance,
    compute_far_frr,
    find_eer_threshold,
)

__all__ = [
    "ArcFaceRecognizer",
    "align_face",
    "get_affine_transform",
    "REFERENCE_LANDMARKS",
    "EmbeddingStore",
    "FaceEmbeddingRecord",
    "FaceMatcher",
    "MatchResult",
    "cosine_similarity",
    "euclidean_distance",
    "compute_far_frr",
    "find_eer_threshold",
]
