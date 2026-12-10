"""Conversation memory and provider orchestration service."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
import logging
from typing import Literal

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import CHAT_HISTORY_LIMIT
from app.models import Message
from app.services.fallback_service import FallbackService
from app.services.gemini_service import (
    GeminiMissingApiKeyError,
    GeminiNetworkError,
    GeminiQuotaError,
    GeminiService,
    GeminiServiceError,
)

logger = logging.getLogger(__name__)

ProviderName = Literal["gemini", "fallback"]


@dataclass(frozen=True)
class ChatResult:
    """Result of a non-streaming chat turn."""

    session_id: str
    reply: str
    provider: ProviderName
    fallback_reason: str | None = None


@dataclass(frozen=True)
class PreparedChatStream:
    """Prepared streaming response along with the verified active provider."""

    provider: ProviderName
    fallback_reason: str | None
    chunks: AsyncIterator[str]


async def _chain_first_chunk(
    first_chunk: str,
    rest: AsyncIterator[str],
) -> AsyncIterator[str]:
    """Yield an already-fetched first chunk followed by remaining chunks."""
    try:
        yield first_chunk
        async for chunk in rest:
            yield chunk
    finally:
        aclose = getattr(rest, "aclose", None)
        if callable(aclose):
            await aclose()


def _log_gemini_fallback(exc: GeminiServiceError, session_id: str) -> None:
    """Log why Gemini fell back to rule-based responses without logging secrets."""
    if isinstance(exc, GeminiMissingApiKeyError):
        logger.info(
            "GEMINI_API_KEY is missing; using rule-based fallback (session_id=%s).",
            session_id,
        )
    elif isinstance(exc, (GeminiQuotaError, GeminiNetworkError)):
        logger.warning(
            "Gemini unavailable (%s); using rule-based fallback (session_id=%s).",
            exc.reason_code,
            session_id,
        )
    else:
        logger.error(
            "Gemini provider error (%s); using rule-based fallback (session_id=%s).",
            exc.reason_code,
            session_id,
        )


class ChatService:
    """Coordinates SQLite conversation memory, Gemini, and rule-based fallback."""

    def __init__(
        self,
        gemini_service: GeminiService | None = None,
        fallback_service: FallbackService | None = None,
        history_limit: int = CHAT_HISTORY_LIMIT,
    ) -> None:
        self.gemini_service = gemini_service or GeminiService()
        self.fallback_service = fallback_service or FallbackService()
        self.history_limit = history_limit

    def get_recent_history(
        self,
        db: Session,
        session_id: str,
        limit: int | None = None,
    ) -> list[Message]:
        """Retrieve up to the latest N messages for a session in chronological order."""
        effective_limit = limit or self.history_limit
        statement = (
            select(Message)
            .where(Message.session_id == session_id)
            .order_by(Message.created_at.desc(), Message.id.desc())
            .limit(effective_limit)
        )
        recent_messages = list(db.scalars(statement).all())
        recent_messages.reverse()
        return recent_messages

    def save_message(
        self,
        db: Session,
        session_id: str,
        role: Literal["user", "assistant"],
        content: str,
    ) -> Message:
        """Persist one user or assistant message for the given session."""
        record = Message(
            session_id=session_id,
            role=role,
            sender=role,
            message=content,
        )
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    def save_exchange(
        self,
        db: Session,
        session_id: str,
        user_message: str,
        assistant_reply: str,
    ) -> None:
        """Persist both sides of a completed chat turn atomically."""
        db.add_all(
            [
                Message(
                    session_id=session_id,
                    role="user",
                    sender="user",
                    message=user_message,
                ),
                Message(
                    session_id=session_id,
                    role="assistant",
                    sender="assistant",
                    message=assistant_reply,
                ),
            ]
        )
        db.commit()

    async def handle_chat(
        self,
        db: Session,
        session_id: str,
        user_message: str,
    ) -> ChatResult:
        """Process a standard non-streaming chat turn and persist it in SQLite."""
        history = self.get_recent_history(db, session_id)

        try:
            reply = await self.gemini_service.generate_reply(history, user_message)
            provider: ProviderName = "gemini"
            fallback_reason: str | None = None
        except GeminiServiceError as exc:
            _log_gemini_fallback(exc, session_id)
            reply = self.fallback_service.generate_reply(user_message, history=history)
            provider = "fallback"
            fallback_reason = exc.reason_code

        self.save_exchange(db, session_id, user_message, reply)
        return ChatResult(
            session_id=session_id,
            reply=reply,
            provider=provider,
            fallback_reason=fallback_reason,
        )

    async def prepare_stream(
        self,
        db: Session,
        session_id: str,
        user_message: str,
    ) -> PreparedChatStream:
        """Prepare a Gemini stream or seamlessly switch to fallback before sending headers."""
        history = self.get_recent_history(db, session_id)
        gemini_stream = self.gemini_service.stream_reply(history, user_message)

        try:
            first_chunk = await anext(gemini_stream)
        except StopAsyncIteration:
            await gemini_stream.aclose()
            exc = GeminiServiceError("Gemini stream produced no text.")
            _log_gemini_fallback(exc, session_id)
            return PreparedChatStream(
                provider="fallback",
                fallback_reason=exc.reason_code,
                chunks=self.fallback_service.stream_reply(user_message, history=history),
            )
        except GeminiServiceError as exc:
            await gemini_stream.aclose()
            _log_gemini_fallback(exc, session_id)
            return PreparedChatStream(
                provider="fallback",
                fallback_reason=exc.reason_code,
                chunks=self.fallback_service.stream_reply(user_message, history=history),
            )

        return PreparedChatStream(
            provider="gemini",
            fallback_reason=None,
            chunks=_chain_first_chunk(first_chunk, gemini_stream),
        )
