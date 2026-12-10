"""Chat endpoints supporting standard JSON replies and progressive streaming."""

import asyncio
from collections.abc import AsyncIterator
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session

from app.database import get_db
from app.schemas import ChatRequest, ChatResponse
from app.services.chat_service import ChatService
from app.services.gemini_service import GeminiServiceError

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])
DatabaseSession = Annotated[Session, Depends(get_db)]


def get_chat_service() -> ChatService:
    """Provide a ChatService instance for request handling and easy test overrides."""
    return ChatService()


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


@router.post(
    "/chat",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
)
async def chat(
    chat_request: ChatRequest,
    response: Response,
    db: DatabaseSession,
    chat_service: ChatServiceDep,
) -> ChatResponse:
    """Handle a chat message using Gemini with SQLite history and rule-based fallback."""
    result = await chat_service.handle_chat(
        db=db,
        session_id=chat_request.session_id,
        user_message=chat_request.message,
    )
    response.headers["X-Chat-Provider"] = result.provider
    if result.fallback_reason:
        response.headers["X-Fallback-Reason"] = result.fallback_reason

    return ChatResponse(
        session_id=result.session_id,
        reply=result.reply,
        provider=result.provider,
    )


@router.post(
    "/chat/stream",
    status_code=status.HTTP_200_OK,
)
async def chat_stream(
    chat_request: ChatRequest,
    request: Request,
    db: DatabaseSession,
    chat_service: ChatServiceDep,
) -> StreamingResponse:
    """Stream an assistant response progressively and persist completed turns."""
    prepared = await chat_service.prepare_stream(
        db=db,
        session_id=chat_request.session_id,
        user_message=chat_request.message,
    )
    chat_service.save_message(
        db=db,
        session_id=chat_request.session_id,
        role="user",
        content=chat_request.message,
    )

    headers = {
        "X-Chat-Provider": prepared.provider,
        "Cache-Control": "no-cache",
    }
    if prepared.fallback_reason:
        headers["X-Fallback-Reason"] = prepared.fallback_reason

    async def stream_response() -> AsyncIterator[str]:
        collected_chunks: list[str] = []
        completed = False

        try:
            async for chunk in prepared.chunks:
                if await request.is_disconnected():
                    logger.info(
                        "Client disconnected during chat stream (session_id=%s).",
                        chat_request.session_id,
                    )
                    return
                collected_chunks.append(chunk)
                yield chunk
            completed = True
        except asyncio.CancelledError:
            logger.info(
                "Chat stream cancelled by client (session_id=%s).",
                chat_request.session_id,
            )
            raise
        except GeminiServiceError as exc:
            logger.warning(
                "Mid-stream Gemini error (%s) for session_id=%s.",
                exc.reason_code,
                chat_request.session_id,
            )
            yield "\n\n[Error: Streaming was interrupted by a provider error. Please try again.]"
        except Exception:
            logger.exception(
                "Unexpected mid-stream error for session_id=%s.",
                chat_request.session_id,
            )
            yield "\n\n[Error: Streaming was interrupted unexpectedly. Please try again.]"
        finally:
            aclose = getattr(prepared.chunks, "aclose", None)
            if callable(aclose):
                await aclose()

            if completed:
                full_reply = "".join(collected_chunks).strip()
                if full_reply:
                    try:
                        chat_service.save_message(
                            db=db,
                            session_id=chat_request.session_id,
                            role="assistant",
                            content=full_reply,
                        )
                    except Exception:
                        db.rollback()
                        logger.exception(
                            "Failed to persist streamed assistant message (session_id=%s).",
                            chat_request.session_id,
                        )

    return StreamingResponse(
        stream_response(),
        media_type="text/plain; charset=utf-8",
        headers=headers,
    )
