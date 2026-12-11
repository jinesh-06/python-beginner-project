"""Chat router implementing grounded RAG question answering with Gemini."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.database_models import ChatMessage, ChatSession
from backend.models.schemas import ChatRequest, ChatResponse, SourceReference
from backend.services.gemini_service import (
    GeminiAPIError,
    GeminiConfigurationError,
    GeminiQuotaError,
    gemini_service,
)
from backend.services.rag_service import rag_service

router = APIRouter(tags=["AI Chat"])


@router.post("/chat", response_model=ChatResponse, summary="Ask the AI Knowledge Assistant")
def chat_endpoint(payload: ChatRequest, db: Session = Depends(get_db)) -> ChatResponse:
    """Retrieve relevant document chunks, generate a grounded Gemini answer, and save history."""
    session = db.execute(
        select(ChatSession).where(ChatSession.session_id == payload.session_id)
    ).scalar_one_or_none()

    if session is None:
        session = ChatSession(session_id=payload.session_id)
        db.add(session)
        db.flush()

    # Load prior conversation turns for context before adding the new user message
    prior_messages = (
        db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == payload.session_id)
            .order_by(ChatMessage.id.asc())
        )
        .scalars()
        .all()
    )
    conversation_history = [{"role": m.role, "content": m.content} for m in prior_messages]

    # Step 1-4: Embed question & retrieve top relevant document chunks
    retrieved_chunks = rag_service.retrieve(payload.message)

    # Step 5-6: Generate grounded answer (or honest insufficient-context reply)
    try:
        answer, grounded = gemini_service.generate_grounded_answer(
            question=payload.message,
            retrieved_chunks=retrieved_chunks,
            conversation_history=conversation_history,
        )
    except GeminiConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except GeminiQuotaError as exc:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=str(exc),
        ) from exc
    except GeminiAPIError as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from exc

    sources: list[SourceReference] = []
    if grounded and retrieved_chunks:
        sources = [
            SourceReference(
                document=chunk["document"],
                page=chunk.get("page"),
                chunk_id=chunk.get("chunk_id"),
                score=chunk.get("score"),
            )
            for chunk in retrieved_chunks
        ]

    # Step 7: Persist user message and assistant response in SQLite
    user_msg = ChatMessage(
        session_id=payload.session_id,
        role="user",
        content=payload.message,
        sources_json=None,
    )
    assistant_msg = ChatMessage(
        session_id=payload.session_id,
        role="assistant",
        content=answer,
        sources_json=json.dumps([s.model_dump() for s in sources]),
    )
    db.add(user_msg)
    db.add(assistant_msg)
    db.commit()

    return ChatResponse(
        session_id=payload.session_id,
        answer=answer,
        sources=sources,
        grounded=grounded,
    )
