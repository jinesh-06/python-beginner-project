"""Pydantic schemas for request validation and API responses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, ConfigDict, Field, field_validator


class SourceReference(BaseModel):
    """Citation metadata for a retrieved document chunk."""

    document: str
    page: Optional[int] = None
    chunk_id: Optional[str] = None
    score: Optional[float] = None


class ChatRequest(BaseModel):
    """Request payload for POST /chat."""

    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=4000)

    @field_validator("session_id", "message")
    @classmethod
    def must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Field must not be empty or whitespace only.")
        return cleaned


class ChatResponse(BaseModel):
    """Response payload for POST /chat."""

    session_id: str
    answer: str
    sources: list[SourceReference] = Field(default_factory=list)
    grounded: bool = True


class PredictionRequest(BaseModel):
    """Request payload for POST /predict."""

    text: str = Field(..., min_length=1, max_length=10000)

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Input text must not be empty or whitespace only.")
        return cleaned


class PredictionResponse(BaseModel):
    """Response payload for POST /predict."""

    input_text: str
    prediction: str
    confidence: Optional[float] = None


class PredictionHistoryItem(BaseModel):
    """Stored prediction item returned by GET /predictions."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    input_text: str
    predicted_label: str
    confidence: Optional[float] = None
    created_at: datetime


class DocumentOut(BaseModel):
    """Stored document item returned by GET /documents."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    upload_date: datetime
    status: str
    chunk_count: int = 0


class DocumentUploadResponse(BaseModel):
    """Response payload for POST /documents/upload."""

    message: str
    document: DocumentOut
    chunks_indexed: int


class ChatMessageOut(BaseModel):
    """Single message returned by GET /history/{session_id}."""

    id: int
    session_id: str
    role: str
    content: str
    sources: list[SourceReference] = Field(default_factory=list)
    created_at: datetime


class ChatSessionSummary(BaseModel):
    """Summary of a chat session for history sidebar/list."""

    session_id: str
    created_at: datetime
    message_count: int
    last_message_preview: Optional[str] = None


class HistoryResponse(BaseModel):
    """Chronological conversation history for a session."""

    session_id: str
    messages: list[ChatMessageOut] = Field(default_factory=list)


class DeleteHistoryResponse(BaseModel):
    """Response payload for DELETE /history/{session_id}."""

    message: str
    session_id: str


class HealthResponse(BaseModel):
    """Response payload for GET /health."""

    status: str
    database: str
    model_loaded: bool
    gemini_configured: bool
    indexed_documents: int


class ModelEvaluationSummary(BaseModel):
    """Summary of ML model evaluation metrics from evaluation_results.json."""

    available: bool
    selected_model: Optional[str] = None
    dataset_name: Optional[str] = None
    details: dict[str, Any] = Field(default_factory=dict)
