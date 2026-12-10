"""Chat message endpoints."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Response, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import get_db
from app.models import Message
from app.schemas import MessageCreate, MessageResponse

router = APIRouter(prefix="/messages", tags=["messages"])
DatabaseSession = Annotated[Session, Depends(get_db)]


@router.post(
    "",
    response_model=MessageResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_message(message_data: MessageCreate, db: DatabaseSession) -> Message:
    """Store a chat message."""
    message = Message(**message_data.model_dump())
    db.add(message)
    db.commit()
    db.refresh(message)
    return message


@router.get("", response_model=list[MessageResponse])
def get_messages(db: DatabaseSession) -> list[Message]:
    """Return all messages in creation order."""
    return list(db.scalars(select(Message).order_by(Message.id)).all())


@router.get("/{message_id}", response_model=MessageResponse)
def get_message(message_id: int, db: DatabaseSession) -> Message:
    """Return one message or a 404 response."""
    message = db.get(Message, message_id)
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found.",
        )
    return message


@router.delete(
    "/{message_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
)
def delete_message(message_id: int, db: DatabaseSession) -> Response:
    """Delete one message or return a 404 response."""
    message = db.get(Message, message_id)
    if message is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Message not found.",
        )
    db.delete(message)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
