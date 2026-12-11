"""Document upload, listing, and re-indexing router for the RAG knowledge base."""

from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.config import settings
from backend.database import get_db
from backend.models.database_models import DocumentRecord, utc_now
from backend.models.schemas import DocumentOut, DocumentUploadResponse
from backend.services.rag_service import UnsupportedDocumentError, rag_service

router = APIRouter(prefix="/documents", tags=["Documents & RAG"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and index a PDF or TXT document",
)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Validate, extract, chunk, embed, and index an uploaded PDF or TXT file."""
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    safe_filename = Path(file.filename).name
    suffix = Path(safe_filename).suffix.lower()

    if suffix not in settings.ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type '{suffix}'. "
                f"Supported formats: {', '.join(settings.ALLOWED_EXTENSIONS)}"
            ),
        )

    rag_service.documents_dir.mkdir(parents=True, exist_ok=True)
    dest_path = rag_service.documents_dir / safe_filename

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    dest_path.write_bytes(content)

    try:
        chunks_indexed = rag_service.index_document(dest_path, safe_filename)
    except UnsupportedDocumentError as exc:
        if dest_path.exists():
            dest_path.unlink()
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to index document '{safe_filename}': {exc}",
        ) from exc

    existing_doc = db.execute(
        select(DocumentRecord).where(DocumentRecord.filename == safe_filename)
    ).scalar_one_or_none()

    if existing_doc is not None:
        existing_doc.upload_date = utc_now()
        existing_doc.status = "indexed"
        existing_doc.chunk_count = chunks_indexed
        doc_record = existing_doc
    else:
        doc_record = DocumentRecord(
            filename=safe_filename,
            status="indexed",
            chunk_count=chunks_indexed,
        )
        db.add(doc_record)

    db.commit()
    db.refresh(doc_record)

    return DocumentUploadResponse(
        message=f"Successfully indexed '{safe_filename}' ({chunks_indexed} chunks).",
        document=DocumentOut.model_validate(doc_record),
        chunks_indexed=chunks_indexed,
    )


@router.get("", response_model=list[DocumentOut], summary="List uploaded knowledge base documents")
def list_documents(db: Session = Depends(get_db)) -> list[DocumentOut]:
    """Return all uploaded document records ordered by upload date descending."""
    docs = (
        db.execute(select(DocumentRecord).order_by(DocumentRecord.upload_date.desc(), DocumentRecord.id.desc()))
        .scalars()
        .all()
    )
    return [DocumentOut.model_validate(doc) for doc in docs]


@router.post("/reindex", summary="Rebuild vector index from all stored documents")
def reindex_documents(db: Session = Depends(get_db)) -> dict[str, object]:
    """Re-chunk and re-embed all PDF/TXT files currently in the documents directory."""
    try:
        file_counts = rag_service.reindex_all()
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to re-index documents: {exc}",
        ) from exc

    for filename, count in file_counts.items():
        existing_doc = db.execute(
            select(DocumentRecord).where(DocumentRecord.filename == filename)
        ).scalar_one_or_none()
        if existing_doc is not None:
            existing_doc.status = "indexed"
            existing_doc.chunk_count = count
        else:
            db.add(DocumentRecord(filename=filename, status="indexed", chunk_count=count))

    db.commit()
    return {
        "message": "Knowledge base re-indexed successfully.",
        "documents_indexed": len(file_counts),
        "total_chunks": sum(file_counts.values()),
        "files": file_counts,
    }
