"""Sentence-Transformers embedding generation and cosine similarity helpers."""

from collections.abc import Sequence
import threading
from typing import Any, Protocol

import numpy as np

from app.config import DEFAULT_EMBEDDING_MODEL


class TextEncoder(Protocol):
    """Minimal protocol satisfied by SentenceTransformer or test doubles."""

    def encode(
        self,
        sentences: str | list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> Any:
        """Encode one or more strings into dense vector embeddings."""


_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, TextEncoder] = {}


def get_cached_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL) -> TextEncoder:
    """Load and cache the SentenceTransformer model once per model_name."""
    cached = _MODEL_CACHE.get(model_name)
    if cached is not None:
        return cached

    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(model_name)
        if cached is not None:
            return cached

        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(model_name)
        _MODEL_CACHE[model_name] = model
        return model


def normalize_vector(vector: Sequence[float] | np.ndarray) -> np.ndarray:
    """Return an L2-normalized float32 NumPy vector (zero-safe)."""
    arr = np.asarray(vector, dtype=np.float32)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr
    return arr / norm


def cosine_similarity(
    vector_a: Sequence[float] | np.ndarray,
    vector_b: Sequence[float] | np.ndarray,
) -> float:
    """Calculate cosine similarity between two vectors in [-1.0, 1.0]."""
    arr_a = np.asarray(vector_a, dtype=np.float32).reshape(-1)
    arr_b = np.asarray(vector_b, dtype=np.float32).reshape(-1)
    if arr_a.size == 0 or arr_a.size != arr_b.size:
        return 0.0
    norm_a = float(np.linalg.norm(arr_a))
    norm_b = float(np.linalg.norm(arr_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    score = float(np.dot(arr_a, arr_b) / (norm_a * norm_b))
    return max(-1.0, min(1.0, score))


class EmbeddingService:
    """Generates normalized embeddings using a reusable SentenceTransformer model."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        encoder: TextEncoder | None = None,
    ) -> None:
        self.model_name = model_name
        self._encoder = encoder

    def _get_encoder(self) -> TextEncoder:
        if self._encoder is not None:
            return self._encoder
        return get_cached_embedding_model(self.model_name)

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate L2-normalized embedding vectors for a batch of text chunks."""
        if not texts:
            return []
        encoder = self._get_encoder()
        raw_vectors = encoder.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        matrix = np.asarray(raw_vectors, dtype=np.float32)
        if matrix.ndim == 1:
            matrix = matrix.reshape(1, -1)
        return [normalize_vector(row).tolist() for row in matrix]

    def embed_query(self, question: str) -> list[float]:
        """Generate an L2-normalized embedding vector for a user question."""
        vectors = self.embed_texts([question])
        return vectors[0] if vectors else []
