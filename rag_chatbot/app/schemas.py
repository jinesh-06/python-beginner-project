"""Pydantic request and response schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class StudentBase(BaseModel):
    """Fields shared by student create and update requests."""

    model_config = ConfigDict(str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=100)
    email: EmailStr
    department: str = Field(min_length=1, max_length=100)


class StudentCreate(StudentBase):
    """Request body for creating a student."""


class StudentUpdate(StudentBase):
    """Request body for replacing a student's details."""


class StudentResponse(StudentBase):
    """Student data returned by the API."""

    model_config = ConfigDict(from_attributes=True, str_strip_whitespace=True)

    id: int


class MessageCreate(BaseModel):
    """Request body for creating a chat message."""

    model_config = ConfigDict(str_strip_whitespace=True)

    sender: str = Field(min_length=1, max_length=100)
    message: str = Field(min_length=1)
    session_id: str | None = Field(default=None, min_length=1, max_length=100)
    role: Literal["user", "assistant"] | None = None


class MessageResponse(MessageCreate):
    """Message data returned by the API."""

    model_config = ConfigDict(from_attributes=True, str_strip_whitespace=True)

    id: int
    created_at: datetime


class ChatRequest(BaseModel):
    """Request body for chat and streaming chat endpoints."""

    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: str = Field(
        min_length=1,
        max_length=100,
        examples=["session_001"],
    )
    message: str = Field(
        min_length=1,
        max_length=10000,
        examples=["What is Python inheritance?"],
    )


class ChatResponse(BaseModel):
    """Response body returned by POST /chat."""

    session_id: str
    reply: str
    provider: Literal["gemini", "fallback"]


class UploadedDocumentResult(BaseModel):
    """Per-file outcome returned by POST /documents/upload."""

    id: int
    filename: str
    file_type: Literal["pdf", "txt"]
    file_size: int
    page_count: int | None = None
    chunk_count: int
    status: Literal["indexed", "duplicate"]
    message: str
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Summary response returned by POST /documents/upload."""

    status: Literal["success", "duplicate"]
    uploaded_count: int
    skipped_duplicates: int
    documents: list[UploadedDocumentResult]


class DocumentSummary(BaseModel):
    """Document metadata returned by GET /documents."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    file_type: str
    file_size: int
    page_count: int | None = None
    chunk_count: int
    created_at: datetime


class DocumentDeleteResponse(BaseModel):
    """Response body returned by DELETE /documents/{document_id}."""

    id: int
    filename: str
    deleted: bool
    deleted_chunks: int
    message: str


class DocumentChatRequest(BaseModel):
    """Request body for POST /documents/chat."""

    model_config = ConfigDict(str_strip_whitespace=True)

    question: str = Field(
        min_length=1,
        max_length=10000,
        examples=["What is the minimum attendance percentage?"],
    )


class DocumentSource(BaseModel):
    """Source citation metadata returned under a RAG answer."""

    filename: str
    page: int | None = None
    similarity: float


class DocumentChatResponse(BaseModel):
    """Response body returned by POST /documents/chat."""

    answer: str
    sources: list[DocumentSource]
    found: bool
