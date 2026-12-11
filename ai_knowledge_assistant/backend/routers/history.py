"""Conversation history router for listing, retrieving, and deleting sessions."""

from __future__ import annotations

import json
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.database_models import ChatMessage, ChatSession
from backend.models.schemas import (
    ChatMessageOut,
    ChatSessionSummary,
    DeleteHistoryResponse,
    HistoryResponse,
    SourceReference,
)

router = APIRouter(prefix="/history", tags=["Conversation History"])


def _parse_sources(sources_json: str | None) -> list[SourceReference]:
    if not sources_json:
        return []
    try:
        raw_items = json.loads(sources_json)
        return [SourceReference(**item) for item in raw_items]
    except Exception:
        return []


@router.get("", response_model=list[ChatSessionSummary], summary="List all chat sessions")
def list_sessions(db: Session = Depends(get_db)) -> list[ChatSessionSummary]:
    """Return all saved chat sessions with message counts and previews."""
    sessions = (
        db.execute(select(ChatSession).order_by(ChatSession.created_at.desc(), ChatSession.id.desc()))
        .scalars()
        .all()
    )

    summaries: list[ChatSessionSummary] = []
    for sess in sessions:
        messages = (
            db.execute(
                select(ChatMessage)
                .where(ChatMessage.session_id == sess.session_id)
                .order_by(ChatMessage.id.asc())
            )
            .scalars()
            .all()
        )
        preview = None
        if messages:
            first_user_msg = next((m for m in messages if m.role == "user"), messages[0])
            text = first_user_msg.content
            preview = text[:80] + ("..." if len(text) > 80 else "")

        summaries.append(
            ChatSessionSummary(
                session_id=sess.session_id,
                created_at=sess.created_at,
                message_count=len(messages),
                last_message_preview=preview,
            )
        )
    return summaries


@router.get(
    "/{session_id}",
    response_model=HistoryResponse,
    summary="Get chronological messages for a chat session",
)
def get_session_history(session_id: str, db: Session = Depends(get_db)) -> HistoryResponse:
    """Return all messages in a conversation in chronological order."""
    session = db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    ).scalar_one_or_none()

    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session '{session_id}' not found.",
        )

    messages = (
        db.execute(
            select(ChatMessage)
            .where(ChatMessage.session_id == session_id)
            .order_by(ChatMessage.id.asc())
        )
        .scalars()
        .all()
    )

    return HistoryResponse(
        session_id=session_id,
        messages=[
            ChatMessageOut(
                id=m.id,
                session_id=m.session_id,
                role=m.role,
                content=m.content,
                sources=_parse_sources(m.sources_json),
                created_at=m.created_at,
            )
            for m in messages
        ],
    )


@router.delete(
    "/{session_id}",
    response_model=DeleteHistoryResponse,
    summary="Delete a chat session and all its messages",
)
def delete_session_history(session_id: str, db: Session = Depends(get_db)) -> DeleteHistoryResponse:
    """Delete a conversation session and its associated messages from SQLite."""
    session = db.execute(
        select(ChatSession).where(ChatSession.session_id == session_id)
    ).scalar_one_or_none()

    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat session '{session_id}' not found.",
        )

    db.execute(delete(ChatMessage).where(ChatMessage.session_id == session_id))
    db.delete(session)
    db.commit()

    return DeleteHistoryResponse(
        message="Conversation history deleted successfully.",
        session_id=session_id,
    )
