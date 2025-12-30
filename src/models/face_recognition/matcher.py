"""
Face matching utilities.

Provides functions for comparing face embeddings.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass


@dataclass
class MatchResult:
    """Face match result."""
    employee_id: str
    similarity: float
    is_match: bool
    rank: int = 1

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "employee_id": self.employee_id,
            "similarity": round(self.similarity, 4),
            "is_match": self.is_match,
            "rank": self.rank,
        }


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate cosine similarity between two vectors.

    Args:
        a: First vector
        b: Second vector

    Returns:
        Cosine similarity score in range [-1, 1]
    """
    a_norm = a / np.linalg.norm(a)
    b_norm = b / np.linalg.norm(b)
    return float(np.dot(a_norm, b_norm))


def euclidean_distance(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate Euclidean distance between two vectors.

    Args:
        a: First vector
        b: Second vector

    Returns:
        Euclidean distance
    """
    return float(np.linalg.norm(a - b))


def cosine_to_euclidean(cosine_sim: float) -> float:
    """
    Convert cosine similarity to Euclidean distance (for normalized vectors).

    For L2-normalized vectors:
    ||a - b||^2 = 2 - 2 * cos(a, b)
    ||a - b|| = sqrt(2 - 2 * cos(a, b))

    Args:
        cosine_sim: Cosine similarity

    Returns:
        Equivalent Euclidean distance
    """
    return np.sqrt(2 - 2 * cosine_sim)


def euclidean_to_cosine(euclidean_dist: float) -> float:
    """
    Convert Euclidean distance to cosine similarity (for normalized vectors).

    Args:
        euclidean_dist: Euclidean distance

    Returns:
        Equivalent cosine similarity
    """
    return 1 - (euclidean_dist ** 2) / 2


class FaceMatcher:
    """
    Face matching engine.

    Compares face embeddings against a gallery of known faces.
    """

    # Default thresholds for face verification
    THRESHOLD_STRICT = 0.5      # Very strict, low FAR
    THRESHOLD_NORMAL = 0.4      # Balanced
    THRESHOLD_LENIENT = 0.3     # More lenient, low FRR

    def __init__(
        self,
        threshold: float = 0.4,
        metric: str = "cosine",
    ):
        """
        Initialize face matcher.

        Args:
            threshold: Similarity threshold for matching
            metric: Distance metric ('cosine' or 'euclidean')
        """
        self.threshold = threshold
        self.metric = metric

    def compute_similarity(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
    ) -> float:
        """
        Compute similarity between two embeddings.

        Args:
            embedding1: First embedding
            embedding2: Second embedding

        Returns:
            Similarity score (higher = more similar)
        """
        if self.metric == "cosine":
            return cosine_similarity(embedding1, embedding2)
        elif self.metric == "euclidean":
            # Convert to similarity (inverse distance)
            dist = euclidean_distance(embedding1, embedding2)
            return euclidean_to_cosine(dist)
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def verify(
        self,
        embedding1: np.ndarray,
        embedding2: np.ndarray,
        threshold: Optional[float] = None,
    ) -> Tuple[bool, float]:
        """
        Verify if two face embeddings belong to the same person.

        Args:
            embedding1: First embedding
            embedding2: Second embedding
            threshold: Optional threshold override

        Returns:
            (is_same_person, similarity_score)
        """
        threshold = threshold or self.threshold
        similarity = self.compute_similarity(embedding1, embedding2)
        is_same = similarity >= threshold
        return is_same, similarity

    def match(
        self,
        query_embedding: np.ndarray,
        gallery_embeddings: np.ndarray,
        gallery_ids: List[str],
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> List[MatchResult]:
        """
        Match query embedding against gallery.

        Args:
            query_embedding: Query face embedding
            gallery_embeddings: Gallery embeddings, shape (N, D)
            gallery_ids: Gallery employee IDs
            top_k: Number of top matches to return
            threshold: Optional threshold override

        Returns:
            List of MatchResult objects
        """
        threshold = threshold or self.threshold

        if len(gallery_embeddings) == 0:
            return []

        # Compute all similarities
        if self.metric == "cosine":
            query_norm = query_embedding / np.linalg.norm(query_embedding)
            gallery_norm = gallery_embeddings / np.linalg.norm(gallery_embeddings, axis=1, keepdims=True)
            similarities = np.dot(gallery_norm, query_norm)
        else:
            similarities = np.array([
                euclidean_to_cosine(euclidean_distance(query_embedding, g))
                for g in gallery_embeddings
            ])

        # Sort by similarity
        sorted_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for rank, idx in enumerate(sorted_indices, 1):
            sim = float(similarities[idx])
            is_match = sim >= threshold

            result = MatchResult(
                employee_id=gallery_ids[idx],
                similarity=sim,
                is_match=is_match,
                rank=rank,
            )
            results.append(result)

        return results

    def find_best_match(
        self,
        query_embedding: np.ndarray,
        gallery_embeddings: np.ndarray,
        gallery_ids: List[str],
        threshold: Optional[float] = None,
    ) -> Optional[MatchResult]:
        """
        Find best matching identity.

        Args:
            query_embedding: Query face embedding
            gallery_embeddings: Gallery embeddings
            gallery_ids: Gallery employee IDs
            threshold: Optional threshold override

        Returns:
            Best MatchResult if above threshold, else None
        """
        results = self.match(
            query_embedding,
            gallery_embeddings,
            gallery_ids,
            top_k=1,
            threshold=threshold,
        )

        if results and results[0].is_match:
            return results[0]
        return None


def compute_far_frr(
    genuine_scores: List[float],
    impostor_scores: List[float],
    thresholds: Optional[List[float]] = None,
) -> Dict[str, List[float]]:
    """
    Compute FAR (False Accept Rate) and FRR (False Reject Rate) at various thresholds.

    Args:
        genuine_scores: Similarity scores for genuine pairs
        impostor_scores: Similarity scores for impostor pairs
        thresholds: Optional list of thresholds to evaluate

    Returns:
        Dictionary with 'thresholds', 'far', 'frr' lists
    """
    if thresholds is None:
        all_scores = genuine_scores + impostor_scores
        thresholds = np.linspace(min(all_scores), max(all_scores), 100).tolist()

    genuine = np.array(genuine_scores)
    impostor = np.array(impostor_scores)

    far_list = []
    frr_list = []

    for t in thresholds:
        # FAR: impostor accepted (score >= threshold)
        far = np.sum(impostor >= t) / len(impostor) if len(impostor) > 0 else 0
        # FRR: genuine rejected (score < threshold)
        frr = np.sum(genuine < t) / len(genuine) if len(genuine) > 0 else 0

        far_list.append(float(far))
        frr_list.append(float(frr))

    return {
        "thresholds": thresholds,
        "far": far_list,
        "frr": frr_list,
    }


def find_eer_threshold(
    genuine_scores: List[float],
    impostor_scores: List[float],
) -> Tuple[float, float]:
    """
    Find the Equal Error Rate (EER) threshold.

    EER is the point where FAR = FRR.

    Args:
        genuine_scores: Similarity scores for genuine pairs
        impostor_scores: Similarity scores for impostor pairs

    Returns:
        (threshold, eer_value)
    """
    result = compute_far_frr(genuine_scores, impostor_scores)

    # Find point where FAR = FRR
    far = np.array(result["far"])
    frr = np.array(result["frr"])
    thresholds = np.array(result["thresholds"])

    # Find crossing point
    diff = np.abs(far - frr)
    eer_idx = np.argmin(diff)

    eer_threshold = thresholds[eer_idx]
    eer_value = (far[eer_idx] + frr[eer_idx]) / 2

    return float(eer_threshold), float(eer_value)
