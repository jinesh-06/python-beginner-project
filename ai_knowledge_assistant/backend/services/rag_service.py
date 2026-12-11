"""Document ingestion, chunking, FAISS indexing, and cosine similarity retrieval."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import faiss
import numpy as np
from pypdf import PdfReader

from backend.config import settings
from backend.services.embedding_service import EmbeddingService, embedding_service
from backend.utils.text_processing import chunk_text, clean_text


class UnsupportedDocumentError(ValueError):
    """Raised when an uploaded file has an unsupported extension or empty content."""


class RAGService:
    """Manages persistent FAISS vector index and document chunk metadata."""

    def __init__(
        self,
        documents_dir: Path | None = None,
        vector_store_dir: Path | None = None,
        embedder: EmbeddingService | None = None,
    ) -> None:
        self.documents_dir = documents_dir or settings.DOCUMENTS_DIR
        self.vector_store_dir = vector_store_dir or settings.VECTOR_STORE_DIR
        self.embedder = embedder or embedding_service

        self._index: faiss.IndexFlatIP | None = None
        self._metadata: list[dict[str, Any]] = []

    @property
    def index_path(self) -> Path:
        return self.vector_store_dir / "index.faiss"

    @property
    def metadata_path(self) -> Path:
        return self.vector_store_dir / "metadata.json"

    def _ensure_dirs(self) -> None:
        self.documents_dir.mkdir(parents=True, exist_ok=True)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)

    def _load_store(self) -> None:
        """Load persisted FAISS index and metadata from disk if available."""
        if self._index is not None:
            return

        if self.index_path.exists() and self.metadata_path.exists():
            self._index = faiss.read_index(str(self.index_path))
            with self.metadata_path.open("r", encoding="utf-8") as f:
                self._metadata = json.load(f)
        else:
            self._index = None
            self._metadata = []

    def _save_store(self) -> None:
        """Persist FAISS index and chunk metadata to disk."""
        self._ensure_dirs()
        if self._index is not None and len(self._metadata) > 0:
            faiss.write_index(self._index, str(self.index_path))
            with self.metadata_path.open("w", encoding="utf-8") as f:
                json.dump(self._metadata, f, indent=2)
        else:
            if self.index_path.exists():
                self.index_path.unlink()
            if self.metadata_path.exists():
                self.metadata_path.unlink()

    def extract_document_pages(self, file_path: Path) -> list[tuple[int | None, str]]:
        """Extract cleaned text from PDF (per page) or TXT files."""
        suffix = file_path.suffix.lower()
        if suffix not in settings.ALLOWED_EXTENSIONS:
            raise UnsupportedDocumentError(
                f"Unsupported file type '{suffix}'. Allowed types: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            )

        pages: list[tuple[int | None, str]] = []
        if suffix == ".pdf":
            reader = PdfReader(str(file_path))
            for idx, page in enumerate(reader.pages, start=1):
                raw_text = page.extract_text() or ""
                cleaned = clean_text(raw_text)
                if cleaned:
                    pages.append((idx, cleaned))
        elif suffix == ".txt":
            raw_bytes = file_path.read_bytes()
            try:
                raw_text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError:
                raw_text = raw_bytes.decode("latin-1", errors="ignore")
            cleaned = clean_text(raw_text)
            if cleaned:
                pages.append((1, cleaned))

        return pages

    def build_chunks_for_file(
        self,
        file_path: Path,
        filename: str,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> list[dict[str, Any]]:
        """Extract pages and split into chunk records preserving document, page, and chunk_id."""
        c_size = chunk_size or settings.CHUNK_SIZE
        c_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

        pages = self.extract_document_pages(file_path)
        chunk_records: list[dict[str, Any]] = []

        for page_num, page_text in pages:
            pieces = chunk_text(page_text, chunk_size=c_size, chunk_overlap=c_overlap)
            for idx, piece in enumerate(pieces):
                chunk_id = f"{filename}::p{page_num or 1}::c{idx}_{uuid4().hex[:6]}"
                chunk_records.append(
                    {
                        "chunk_id": chunk_id,
                        "document": filename,
                        "page": page_num,
                        "text": piece,
                    }
                )
        return chunk_records

    def index_document(self, file_path: Path, filename: str) -> int:
        """Index a single document (replacing any prior chunks from the same filename)."""
        self._load_store()
        new_chunks = self.build_chunks_for_file(file_path, filename)
        if not new_chunks:
            raise UnsupportedDocumentError(
                f"No extractable text found in '{filename}'."
            )

        # Remove old chunks for this filename if re-uploading, then rebuild cleanly
        remaining_chunks = [c for c in self._metadata if c.get("document") != filename]
        all_chunks = remaining_chunks + new_chunks
        self._rebuild_index_from_chunks(all_chunks)
        return len(new_chunks)

    def _rebuild_index_from_chunks(self, chunks: list[dict[str, Any]]) -> None:
        """Encode all chunks and construct a fresh FAISS inner-product index."""
        if not chunks:
            self._index = None
            self._metadata = []
            self._save_store()
            return

        texts = [c["text"] for c in chunks]
        vectors = self.embedder.embed_texts(texts)
        dim = vectors.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vectors)

        self._index = index
        self._metadata = chunks
        self._save_store()

    def reindex_all(self) -> dict[str, int]:
        """Rebuild the entire vector index from all supported files in DOCUMENTS_DIR."""
        self._ensure_dirs()
        all_chunks: list[dict[str, Any]] = []
        file_counts: dict[str, int] = {}

        for file_path in sorted(self.documents_dir.iterdir()):
            if file_path.is_file() and file_path.suffix.lower() in settings.ALLOWED_EXTENSIONS:
                chunks = self.build_chunks_for_file(file_path, file_path.name)
                if chunks:
                    all_chunks.extend(chunks)
                    file_counts[file_path.name] = len(chunks)

        self._rebuild_index_from_chunks(all_chunks)
        return file_counts

    def retrieve(
        self,
        query: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve top relevant chunks above cosine similarity threshold."""
        self._load_store()
        if self._index is None or not self._metadata:
            return []

        k = min(top_k or settings.TOP_K_RESULTS, len(self._metadata))
        threshold = min_score if min_score is not None else settings.SIMILARITY_THRESHOLD

        query_vec = self.embedder.embed_query(query)
        scores, indices = self._index.search(query_vec, k)

        results: list[dict[str, Any]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0 or idx >= len(self._metadata):
                continue
            similarity = float(score)
            if similarity < threshold:
                continue
            chunk = self._metadata[idx]
            results.append(
                {
                    "document": chunk["document"],
                    "page": chunk.get("page"),
                    "chunk_id": chunk.get("chunk_id"),
                    "score": round(similarity, 4),
                    "text": chunk["text"],
                }
            )
        return results

    def get_indexed_chunk_count(self) -> int:
        """Return total number of chunks currently indexed in the vector store."""
        self._load_store()
        return len(self._metadata)


rag_service = RAGService()
