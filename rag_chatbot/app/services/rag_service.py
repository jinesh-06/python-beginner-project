"""RAG orchestration service for document ingestion, management, and grounded Q&A."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import json
import logging
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import RAG_NOT_FOUND_MESSAGE, Settings, get_settings
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.schemas import (
    DocumentDeleteResponse,
    DocumentSource,
    DocumentSummary,
    DocumentUploadResponse,
    UploadedDocumentResult,
)
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentProcessingError, DocumentService
from app.services.embedding_service import EmbeddingService
from app.services.gemini_service import (
    GeminiMissingApiKeyError,
    GeminiNetworkError,
    GeminiQuotaError,
    GeminiService,
    GeminiServiceError,
)
from app.services.retrieval_service import RetrievalService, RetrievedChunk

logger = logging.getLogger(__name__)


class DocumentNotFoundError(Exception):
    """Raised when a requested document ID does not exist."""


@dataclass(frozen=True)
class RagAnswerResult:
    """Internal result of a RAG document Q&A request."""

    answer: str
    sources: list[DocumentSource]
    found: bool
    provider: Literal["gemini", "fallback", "retrieval"]
    fallback_reason: str | None = None


def _build_sources(chunks: Sequence[RetrievedChunk]) -> list[DocumentSource]:
    """Deduplicate retrieved chunks by (filename, page) preserving highest similarity."""
    deduped: dict[tuple[str, int | None], float] = {}
    for chunk in chunks:
        key = (chunk.filename, chunk.page_number)
        if key not in deduped or chunk.similarity > deduped[key]:
            deduped[key] = chunk.similarity

    sources = [
        DocumentSource(filename=filename, page=page, similarity=round(score, 4))
        for (filename, page), score in deduped.items()
    ]
    sources.sort(key=lambda item: -item.similarity)
    return sources


def _log_rag_gemini_fallback(exc: GeminiServiceError) -> None:
    """Log Gemini errors during RAG Q&A without exposing secrets."""
    if isinstance(exc, GeminiMissingApiKeyError):
        logger.info("GEMINI_API_KEY is missing; using document-excerpt RAG fallback.")
    elif isinstance(exc, (GeminiQuotaError, GeminiNetworkError)):
        logger.warning(
            "Gemini unavailable during RAG Q&A (%s); using document-excerpt fallback.",
            exc.reason_code,
        )
    else:
        logger.error(
            "Gemini provider error during RAG Q&A (%s); using document-excerpt fallback.",
            exc.reason_code,
        )


def _build_grounded_fallback_answer(chunks: Sequence[RetrievedChunk]) -> str:
    """Return an extractive fallback grounded solely in retrieved document chunks."""
    top_chunk = chunks[0]
    page_info = f", Page {top_chunk.page_number}" if top_chunk.page_number is not None else ""
    return (
        "Gemini is currently unavailable. Based strictly on the uploaded documents "
        f"({top_chunk.filename}{page_info}):\n\n{top_chunk.content}"
    )


class RagService:
    """Coordinates document ingestion, SQLite persistence, retrieval, and Gemini Q&A."""

    def __init__(
        self,
        *,
        settings_provider: Callable[[], Settings] = get_settings,
        document_service: DocumentService | None = None,
        chunking_service: ChunkingService | None = None,
        embedding_service: EmbeddingService | None = None,
        retrieval_service: RetrievalService | None = None,
        gemini_service: GeminiService | None = None,
    ) -> None:
        self.settings_provider = settings_provider
        self.document_service = document_service or DocumentService()
        self._chunking_service = chunking_service
        self._embedding_service = embedding_service
        self._retrieval_service = retrieval_service
        self.gemini_service = gemini_service or GeminiService(
            settings_provider=settings_provider
        )

    def _get_chunking_service(self, settings: Settings) -> ChunkingService:
        if self._chunking_service is not None:
            return self._chunking_service
        return ChunkingService(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )

    def _get_embedding_service(self, settings: Settings) -> EmbeddingService:
        if self._embedding_service is not None:
            return self._embedding_service
        return EmbeddingService(model_name=settings.embedding_model)

    def _get_retrieval_service(self, settings: Settings) -> RetrievalService:
        if self._retrieval_service is not None:
            return self._retrieval_service
        return RetrievalService(
            top_k=settings.top_k_chunks,
            similarity_threshold=settings.similarity_threshold,
        )

    def ingest_files(
        self,
        db: Session,
        uploads: Sequence[tuple[str, bytes]],
    ) -> DocumentUploadResponse:
        """Extract, chunk, embed, and persist uploaded PDF/TXT documents."""
        if not uploads:
            raise DocumentProcessingError(
                "Please upload at least one PDF or TXT document."
            )

        settings = self.settings_provider()
        if len(uploads) > settings.max_upload_files:
            raise DocumentProcessingError(
                f"You can upload at most {settings.max_upload_files} documents per request."
            )

        chunking_service = self._get_chunking_service(settings)
        embedding_service = self._get_embedding_service(settings)

        prepared_items: list[dict[str, object]] = []
        seen_hashes: dict[str, Document | UploadedDocumentResult] = {}

        # Validate, extract, and chunk upfront so invalid batches fail before persisting.
        for filename, content in uploads:
            self.document_service.validate_extension(filename)
            file_hash = self.document_service.compute_hash(content)

            existing = db.scalar(
                select(Document).where(Document.file_hash == file_hash)
            )
            if existing is not None:
                prepared_items.append({"kind": "existing", "doc": existing})
                continue

            if file_hash in seen_hashes:
                prepared_items.append({"kind": "batch_dup", "file_hash": file_hash})
                continue

            extracted = self.document_service.extract_text(filename, content)
            chunks = chunking_service.chunk_document(extracted)
            if not chunks:
                raise DocumentProcessingError(
                    f"Document '{extracted.filename}' produced no indexable text chunks."
                )

            seen_hashes[file_hash] = None  # type: ignore[assignment]
            prepared_items.append(
                {
                    "kind": "new",
                    "file_hash": file_hash,
                    "content": content,
                    "extracted": extracted,
                    "chunks": chunks,
                }
            )

        results: list[UploadedDocumentResult] = []
        uploaded_count = 0
        skipped_duplicates = 0

        for item in prepared_items:
            kind = item["kind"]
            if kind == "existing":
                existing_doc = item["doc"]
                assert isinstance(existing_doc, Document)
                skipped_duplicates += 1
                results.append(
                    UploadedDocumentResult(
                        id=existing_doc.id,
                        filename=existing_doc.filename,
                        file_type=existing_doc.file_type,  # type: ignore[arg-type]
                        file_size=existing_doc.file_size,
                        page_count=existing_doc.page_count,
                        chunk_count=existing_doc.chunk_count,
                        status="duplicate",
                        message="Document already indexed; skipped duplicate processing.",
                        created_at=existing_doc.created_at,
                    )
                )
                continue

            if kind == "batch_dup":
                dup_hash = str(item["file_hash"])
                first_result = seen_hashes[dup_hash]
                assert isinstance(first_result, UploadedDocumentResult)
                skipped_duplicates += 1
                results.append(
                    UploadedDocumentResult(
                        id=first_result.id,
                        filename=first_result.filename,
                        file_type=first_result.file_type,
                        file_size=first_result.file_size,
                        page_count=first_result.page_count,
                        chunk_count=first_result.chunk_count,
                        status="duplicate",
                        message="Duplicate file in upload batch; skipped reprocessing.",
                        created_at=first_result.created_at,
                    )
                )
                continue

            file_hash = str(item["file_hash"])
            content = item["content"]
            extracted = item["extracted"]
            chunks = item["chunks"]
            assert isinstance(content, bytes)

            vectors = embedding_service.embed_texts([chunk.content for chunk in chunks])  # type: ignore[attr-defined]
            stored_filename, stored_path = self.document_service.save_uploaded_file(
                settings.documents_dir,
                extracted.filename,  # type: ignore[attr-defined]
                file_hash,
                content,
            )

            try:
                doc_record = Document(
                    filename=extracted.filename,  # type: ignore[attr-defined]
                    stored_filename=stored_filename,
                    file_path=str(stored_path),
                    file_type=extracted.file_type,  # type: ignore[attr-defined]
                    file_size=len(content),
                    file_hash=file_hash,
                    page_count=extracted.page_count,  # type: ignore[attr-defined]
                    chunk_count=len(chunks),  # type: ignore[arg-type]
                )
                db.add(doc_record)
                db.flush()

                for chunk, vector in zip(chunks, vectors, strict=True):  # type: ignore[arg-type]
                    chunk_record = DocumentChunk(
                        chunk_uid=chunk.chunk_uid,
                        document_id=doc_record.id,
                        filename=chunk.filename,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        content=chunk.content,
                        char_count=len(chunk.content),
                    )
                    db.add(chunk_record)
                    db.flush()

                    db.add(
                        ChunkEmbedding(
                            chunk_id=chunk_record.id,
                            model_name=embedding_service.model_name,
                            dimensions=len(vector),
                            vector_json=json.dumps(vector),
                        )
                    )

                db.commit()
                db.refresh(doc_record)
            except Exception:
                db.rollback()
                self.document_service.delete_stored_file(stored_path)
                raise

            uploaded_count += 1
            uploaded_result = UploadedDocumentResult(
                id=doc_record.id,
                filename=doc_record.filename,
                file_type=doc_record.file_type,  # type: ignore[arg-type]
                file_size=doc_record.file_size,
                page_count=doc_record.page_count,
                chunk_count=doc_record.chunk_count,
                status="indexed",
                message="Document uploaded and indexed successfully.",
                created_at=doc_record.created_at,
            )
            seen_hashes[file_hash] = uploaded_result
            results.append(uploaded_result)

        overall_status: Literal["success", "duplicate"] = (
            "duplicate" if uploaded_count == 0 and skipped_duplicates > 0 else "success"
        )
        return DocumentUploadResponse(
            status=overall_status,
            uploaded_count=uploaded_count,
            skipped_duplicates=skipped_duplicates,
            documents=results,
        )

    def list_documents(self, db: Session) -> list[DocumentSummary]:
        """Return all uploaded documents ordered by ID."""
        records = db.scalars(select(Document).order_by(Document.id)).all()
        return [DocumentSummary.model_validate(record) for record in records]

    def delete_document(
        self, db: Session, document_id: int
    ) -> DocumentDeleteResponse:
        """Delete a document, its chunks/embeddings, and its stored file."""
        doc = db.get(Document, document_id)
        if doc is None:
            raise DocumentNotFoundError(f"Document with id {document_id} not found.")

        filename = doc.filename
        file_path = doc.file_path
        deleted_chunks = doc.chunk_count

        db.delete(doc)
        db.commit()
        self.document_service.delete_stored_file(file_path)

        return DocumentDeleteResponse(
            id=document_id,
            filename=filename,
            deleted=True,
            deleted_chunks=deleted_chunks,
            message=f"Deleted '{filename}' and {deleted_chunks} associated chunk(s).",
        )

    async def answer_question(
        self,
        db: Session,
        question: str,
    ) -> RagAnswerResult:
        """Retrieve relevant chunks and generate a grounded answer via Gemini."""
        settings = self.settings_provider()
        embedding_service = self._get_embedding_service(settings)
        retrieval_service = self._get_retrieval_service(settings)

        query_embedding = embedding_service.embed_query(question)
        matched_chunks = retrieval_service.retrieve(db, query_embedding)

        if not matched_chunks:
            return RagAnswerResult(
                answer=RAG_NOT_FOUND_MESSAGE,
                sources=[],
                found=False,
                provider="retrieval",
            )

        sources = _build_sources(matched_chunks)

        try:
            answer = await self.gemini_service.generate_rag_answer(
                question, matched_chunks
            )
            provider: Literal["gemini", "fallback"] = "gemini"
            fallback_reason: str | None = None
        except GeminiServiceError as exc:
            _log_rag_gemini_fallback(exc)
            answer = _build_grounded_fallback_answer(matched_chunks)
            provider = "fallback"
            fallback_reason = exc.reason_code

        if answer.strip() == RAG_NOT_FOUND_MESSAGE:
            return RagAnswerResult(
                answer=RAG_NOT_FOUND_MESSAGE,
                sources=[],
                found=False,
                provider=provider,
                fallback_reason=fallback_reason,
            )

        return RagAnswerResult(
            answer=answer,
            sources=sources,
            found=True,
            provider=provider,
            fallback_reason=fallback_reason,
        )
