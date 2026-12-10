"""Reusable overlapping text chunking service."""

from dataclasses import dataclass
from uuid import uuid4

from app.config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE
from app.services.document_service import ExtractedDocument


@dataclass(frozen=True)
class TextChunk:
    """A single indexed text chunk with preserved source metadata."""

    chunk_uid: str
    filename: str
    page_number: int | None
    chunk_index: int
    content: str


class ChunkingService:
    """Splits extracted text into overlapping chunks without losing text."""

    def __init__(
        self,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(
        self,
        text: str,
        filename: str,
        page_number: int | None = None,
        start_index: int = 0,
    ) -> list[TextChunk]:
        """Split one text string into overlapping chunks preserving every character."""
        cleaned = text.strip()
        if not cleaned:
            return []

        length = len(cleaned)
        if length <= self.chunk_size:
            return [
                TextChunk(
                    chunk_uid=uuid4().hex,
                    filename=filename,
                    page_number=page_number,
                    chunk_index=start_index,
                    content=cleaned,
                )
            ]

        chunks: list[TextChunk] = []
        start = 0
        chunk_index = start_index
        min_break_offset = max(self.chunk_overlap + 1, self.chunk_size // 2)

        while start < length:
            raw_end = min(start + self.chunk_size, length)
            end = raw_end

            if raw_end < length:
                # Prefer snapping to whitespace so words stay intact while remaining near chunk_size.
                boundary_search_start = start + min_break_offset
                last_whitespace = -1
                for idx in range(raw_end, boundary_search_start - 1, -1):
                    if idx < length and cleaned[idx].isspace():
                        last_whitespace = idx
                        break
                if last_whitespace > start:
                    end = last_whitespace

            piece = cleaned[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        chunk_uid=uuid4().hex,
                        filename=filename,
                        page_number=page_number,
                        chunk_index=chunk_index,
                        content=piece,
                    )
                )
                chunk_index += 1

            if end >= length:
                break

            next_start = max(start + 1, end - self.chunk_overlap)
            # Nudge next_start slightly backward to a word boundary when safe so overlap >= target.
            if next_start > start and next_start < length and not cleaned[next_start - 1].isspace():
                word_start = next_start
                steps = 0
                while (
                    word_start > start + 1
                    and steps < 25
                    and not cleaned[word_start - 1].isspace()
                ):
                    word_start -= 1
                    steps += 1
                if cleaned[word_start - 1].isspace() and word_start > start:
                    next_start = word_start

            while next_start < end and cleaned[next_start].isspace():
                next_start += 1

            if next_start <= start:
                next_start = min(end, start + 1)

            start = next_start

        return chunks

    def chunk_document(self, document: ExtractedDocument) -> list[TextChunk]:
        """Chunk every page of an ExtractedDocument while preserving filename and page numbers."""
        all_chunks: list[TextChunk] = []
        next_index = 0
        for page in document.pages:
            page_chunks = self.chunk_text(
                text=page.text,
                filename=document.filename,
                page_number=page.page_number,
                start_index=next_index,
            )
            all_chunks.extend(page_chunks)
            next_index += len(page_chunks)
        return all_chunks
