"""Document upload, management, and RAG Q&A endpoints."""

from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Response,
    UploadFile,
    status,
)
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import (
    DocumentChatRequest,
    DocumentChatResponse,
    DocumentDeleteResponse,
    DocumentSummary,
    DocumentUploadResponse,
)
from app.services.document_service import DocumentProcessingError
from app.services.rag_service import DocumentNotFoundError, RagService

router = APIRouter(prefix="/documents", tags=["documents"])
DatabaseSession = Annotated[Session, Depends(get_db)]


def get_rag_service() -> RagService:
    """Provide a RagService instance for request handling and test overrides."""
    return RagService()


RagServiceDep = Annotated[RagService, Depends(get_rag_service)]


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_documents(
    response: Response,
    db: DatabaseSession,
    rag_service: RagServiceDep,
    files: list[UploadFile] | None = File(default=None),
    file: UploadFile | None = File(default=None),
) -> DocumentUploadResponse:
    """Upload one or more PDF/TXT files, extract text, chunk, embed, and index."""
    upload_items: list[UploadFile] = []
    if files:
        upload_items.extend(files)
    if file is not None:
        upload_items.append(file)

    if not upload_items:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Please upload at least one PDF or TXT document.",
        )

    payloads: list[tuple[str, bytes]] = []
    for item in upload_items:
        raw_bytes = await item.read()
        payloads.append((item.filename or "", raw_bytes))

    try:
        result = rag_service.ingest_files(db, payloads)
    except DocumentProcessingError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    if result.status == "duplicate":
        response.status_code = status.HTTP_200_OK
    return result


@router.get("", response_model=list[DocumentSummary])
def list_documents(
    db: DatabaseSession,
    rag_service: RagServiceDep,
) -> list[DocumentSummary]:
    """List all uploaded documents along with their chunk counts."""
    return rag_service.list_documents(db)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    status_code=status.HTTP_200_OK,
)
def delete_document(
    document_id: int,
    db: DatabaseSession,
    rag_service: RagServiceDep,
) -> DocumentDeleteResponse:
    """Delete a document and its associated chunks and embeddings."""
    try:
        return rag_service.delete_document(db, document_id)
    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(exc),
        ) from exc


@router.post(
    "/chat",
    response_model=DocumentChatResponse,
    status_code=status.HTTP_200_OK,
)
async def document_chat(
    chat_request: DocumentChatRequest,
    response: Response,
    db: DatabaseSession,
    rag_service: RagServiceDep,
) -> DocumentChatResponse:
    """Answer a question strictly using uploaded document chunks via RAG."""
    result = await rag_service.answer_question(db, chat_request.question)
    response.headers["X-Chat-Provider"] = result.provider
    if result.fallback_reason:
        response.headers["X-Fallback-Reason"] = result.fallback_reason

    return DocumentChatResponse(
        answer=result.answer,
        sources=result.sources,
        found=result.found,
    )
