"""Sentence-Transformer embedding service with lazy model initialization."""

from __future__ import annotations

from typing import Optional
import numpy as np

from backend.config import settings


class EmbeddingService:
    """Generates L2-normalized dense text embeddings for semantic similarity search."""

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self._model = None

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def is_loaded(self) -> bool:
        """Return True if the embedding model has already been loaded into memory."""
        return self._model is not None

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Encode a list of texts into float32 L2-normalized vectors."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        model = self._get_model()
        embeddings = model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        """Encode a single query string into a 2D (1, dim) float32 normalized vector."""
        return self.embed_texts([query])


embedding_service = EmbeddingService()
