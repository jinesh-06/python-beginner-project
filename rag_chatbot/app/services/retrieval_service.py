"""Semantic document retrieval service backed by persisted SQLite embeddings."""

from collections.abc import Sequence
from dataclasses import dataclass
import json

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import DEFAULT_SIMILARITY_THRESHOLD, DEFAULT_TOP_K_CHUNKS
from app.models import ChunkEmbedding, DocumentChunk
from app.services.embedding_service import cosine_similarity


@dataclass(frozen=True)
class RetrievedChunk:
    """A matched document chunk along with its cosine similarity score."""

    chunk_id: int
    chunk_uid: str
    document_id: int
    filename: str
    page_number: int | None
    content: str
    similarity: float


class RetrievalService:
    """Searches indexed chunks in SQLite and returns top-K thresholded matches."""

    def __init__(
        self,
        top_k: int = DEFAULT_TOP_K_CHUNKS,
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be >= 1.")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0.0 and 1.0.")
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold

    def retrieve(
        self,
        db: Session,
        query_embedding: Sequence[float],
        *,
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Rank all persisted chunk embeddings and return top matches above threshold."""
        effective_top_k = self.top_k if top_k is None else top_k
        effective_threshold = (
            self.similarity_threshold if threshold is None else threshold
        )

        rows = db.execute(
            select(DocumentChunk, ChunkEmbedding).join(
                ChunkEmbedding, ChunkEmbedding.chunk_id == DocumentChunk.id
            )
        ).all()
        if not rows:
            return []

        matches: list[RetrievedChunk] = []
        for chunk, embedding in rows:
            vector = json.loads(embedding.vector_json)
            score = cosine_similarity(query_embedding, vector)
            if score >= effective_threshold:
                matches.append(
                    RetrievedChunk(
                        chunk_id=chunk.id,
                        chunk_uid=chunk.chunk_uid,
                        document_id=chunk.document_id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        content=chunk.content,
                        similarity=round(score, 4),
                    )
                )

        matches.sort(key=lambda item: (-item.similarity, item.chunk_id))
        return matches[:effective_top_k]
