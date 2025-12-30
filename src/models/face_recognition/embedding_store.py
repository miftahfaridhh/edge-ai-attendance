"""
Embedding storage and management.

Handles face embedding database operations.
"""

import logging
import pickle
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class FaceEmbeddingRecord:
    """Face embedding record."""
    employee_id: str
    embedding: np.ndarray
    angle: str = "front"  # front, left, right, up, down
    quality_score: float = 1.0
    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            "employee_id": self.employee_id,
            "embedding": self.embedding.tolist(),
            "angle": self.angle,
            "quality_score": self.quality_score,
            "created_at": self.created_at.isoformat(),
        }


class EmbeddingStore:
    """
    In-memory embedding store with persistence.

    Stores face embeddings for fast similarity search.
    Thread-safe for concurrent access.
    """

    def __init__(
        self,
        storage_path: Optional[str] = None,
        max_embeddings_per_person: int = 5,
    ):
        """
        Initialize embedding store.

        Args:
            storage_path: Optional path to persist embeddings
            max_embeddings_per_person: Maximum embeddings per employee
        """
        self.storage_path = Path(storage_path) if storage_path else None
        self.max_embeddings_per_person = max_embeddings_per_person

        # Embeddings: employee_id -> list of FaceEmbeddingRecord
        self._embeddings: Dict[str, List[FaceEmbeddingRecord]] = {}

        # Embedding matrix for fast search (rebuilt on updates)
        self._embedding_matrix: Optional[np.ndarray] = None
        self._employee_ids: List[str] = []
        self._matrix_dirty = True

        # Thread lock
        self._lock = threading.RLock()

        # Load from storage
        if self.storage_path and self.storage_path.exists():
            self._load()

    def add_embedding(
        self,
        employee_id: str,
        embedding: np.ndarray,
        angle: str = "front",
        quality_score: float = 1.0,
    ) -> bool:
        """
        Add face embedding for employee.

        Args:
            employee_id: Employee identifier
            embedding: Face embedding vector
            angle: Face angle (front, left, right, up, down)
            quality_score: Quality score of the face image

        Returns:
            True if added successfully
        """
        with self._lock:
            if employee_id not in self._embeddings:
                self._embeddings[employee_id] = []

            # Check max embeddings
            embeddings = self._embeddings[employee_id]
            if len(embeddings) >= self.max_embeddings_per_person:
                # Replace lowest quality embedding
                min_idx = min(range(len(embeddings)), key=lambda i: embeddings[i].quality_score)
                if embeddings[min_idx].quality_score < quality_score:
                    embeddings.pop(min_idx)
                else:
                    logger.warning(f"Max embeddings reached for {employee_id}")
                    return False

            # Add new embedding
            record = FaceEmbeddingRecord(
                employee_id=employee_id,
                embedding=embedding.copy(),
                angle=angle,
                quality_score=quality_score,
            )
            self._embeddings[employee_id].append(record)
            self._matrix_dirty = True

            logger.info(f"Added embedding for {employee_id} (angle: {angle})")
            return True

    def remove_employee(self, employee_id: str) -> bool:
        """
        Remove all embeddings for employee.

        Args:
            employee_id: Employee identifier

        Returns:
            True if removed successfully
        """
        with self._lock:
            if employee_id in self._embeddings:
                del self._embeddings[employee_id]
                self._matrix_dirty = True
                logger.info(f"Removed all embeddings for {employee_id}")
                return True
            return False

    def get_embeddings(self, employee_id: str) -> List[FaceEmbeddingRecord]:
        """
        Get all embeddings for employee.

        Args:
            employee_id: Employee identifier

        Returns:
            List of embedding records
        """
        with self._lock:
            return self._embeddings.get(employee_id, []).copy()

    def get_average_embedding(self, employee_id: str) -> Optional[np.ndarray]:
        """
        Get average embedding for employee.

        Args:
            employee_id: Employee identifier

        Returns:
            Average embedding or None
        """
        with self._lock:
            records = self._embeddings.get(employee_id, [])
            if not records:
                return None

            embeddings = np.stack([r.embedding for r in records])
            avg_embedding = embeddings.mean(axis=0)
            avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
            return avg_embedding

    def _rebuild_matrix(self):
        """Rebuild embedding matrix for fast search."""
        with self._lock:
            if not self._matrix_dirty:
                return

            all_embeddings = []
            all_ids = []

            for employee_id, records in self._embeddings.items():
                # Use average embedding for each employee
                embeddings = np.stack([r.embedding for r in records])
                avg_embedding = embeddings.mean(axis=0)
                avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)

                all_embeddings.append(avg_embedding)
                all_ids.append(employee_id)

            if all_embeddings:
                self._embedding_matrix = np.stack(all_embeddings)
                self._employee_ids = all_ids
            else:
                self._embedding_matrix = None
                self._employee_ids = []

            self._matrix_dirty = False

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 1,
        threshold: float = 0.4,
    ) -> List[Tuple[str, float]]:
        """
        Search for similar embeddings.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of top results to return
            threshold: Minimum similarity threshold

        Returns:
            List of (employee_id, similarity_score) tuples
        """
        with self._lock:
            self._rebuild_matrix()

            if self._embedding_matrix is None or len(self._embedding_matrix) == 0:
                return []

            # Normalize query
            query = query_embedding / np.linalg.norm(query_embedding)

            # Compute cosine similarities
            similarities = np.dot(self._embedding_matrix, query)

            # Get top-k indices
            top_indices = np.argsort(similarities)[::-1][:top_k]

            results = []
            for idx in top_indices:
                sim = float(similarities[idx])
                if sim >= threshold:
                    results.append((self._employee_ids[idx], sim))

            return results

    def search_best_match(
        self,
        query_embedding: np.ndarray,
        threshold: float = 0.4,
    ) -> Optional[Tuple[str, float]]:
        """
        Find best matching employee.

        Args:
            query_embedding: Query embedding vector
            threshold: Minimum similarity threshold

        Returns:
            (employee_id, similarity) or None if no match
        """
        results = self.search(query_embedding, top_k=1, threshold=threshold)
        return results[0] if results else None

    @property
    def num_employees(self) -> int:
        """Number of employees in store."""
        with self._lock:
            return len(self._embeddings)

    @property
    def num_embeddings(self) -> int:
        """Total number of embeddings."""
        with self._lock:
            return sum(len(records) for records in self._embeddings.values())

    def get_all_employee_ids(self) -> List[str]:
        """Get all employee IDs."""
        with self._lock:
            return list(self._embeddings.keys())

    def save(self, path: Optional[str] = None):
        """
        Save embeddings to file.

        Args:
            path: Optional override path
        """
        save_path = Path(path) if path else self.storage_path
        if save_path is None:
            raise ValueError("No storage path specified")

        with self._lock:
            save_path.parent.mkdir(parents=True, exist_ok=True)

            data = {
                employee_id: [r.to_dict() for r in records]
                for employee_id, records in self._embeddings.items()
            }

            with open(save_path, "wb") as f:
                pickle.dump(data, f)

            logger.info(f"Saved {self.num_embeddings} embeddings to {save_path}")

    def _load(self):
        """Load embeddings from storage."""
        if not self.storage_path or not self.storage_path.exists():
            return

        try:
            with open(self.storage_path, "rb") as f:
                data = pickle.load(f)

            for employee_id, records_data in data.items():
                self._embeddings[employee_id] = []
                for r in records_data:
                    record = FaceEmbeddingRecord(
                        employee_id=r["employee_id"],
                        embedding=np.array(r["embedding"]),
                        angle=r.get("angle", "front"),
                        quality_score=r.get("quality_score", 1.0),
                        created_at=datetime.fromisoformat(r["created_at"]) if "created_at" in r else datetime.now(),
                    )
                    self._embeddings[employee_id].append(record)

            self._matrix_dirty = True
            logger.info(f"Loaded {self.num_embeddings} embeddings from {self.storage_path}")

        except Exception as e:
            logger.error(f"Failed to load embeddings: {e}")

    def clear(self):
        """Clear all embeddings."""
        with self._lock:
            self._embeddings.clear()
            self._embedding_matrix = None
            self._employee_ids = []
            self._matrix_dirty = True
            logger.info("Cleared all embeddings")
