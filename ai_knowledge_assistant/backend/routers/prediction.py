"""ML text classification prediction and prediction history router."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.database import get_db
from backend.models.database_models import PredictionRecord
from backend.models.schemas import (
    PredictionHistoryItem,
    PredictionRequest,
    PredictionResponse,
)
from backend.services.classification_service import (
    ModelNotFoundError,
    classification_service,
)

router = APIRouter(tags=["ML Text Classification"])


@router.post("/predict", response_model=PredictionResponse, summary="Classify text as Normal or Abuse / Offensive")
def predict_text(payload: PredictionRequest, db: Session = Depends(get_db)) -> PredictionResponse:
    """Run the trained TF-IDF + classifier pipeline and persist the prediction to SQLite."""
    try:
        label, confidence = classification_service.predict(payload.text)
    except ModelNotFoundError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    record = PredictionRecord(
        input_text=payload.text,
        predicted_label=label,
        confidence=confidence,
    )
    db.add(record)
    db.commit()

    return PredictionResponse(
        input_text=payload.text,
        prediction=label,
        confidence=confidence,
    )


@router.get(
    "/predictions",
    response_model=list[PredictionHistoryItem],
    summary="List saved prediction history",
)
def get_predictions(db: Session = Depends(get_db)) -> list[PredictionHistoryItem]:
    """Return past text classification predictions ordered newest first."""
    records = (
        db.execute(
            select(PredictionRecord).order_by(
                PredictionRecord.created_at.desc(),
                PredictionRecord.id.desc(),
            )
        )
        .scalars()
        .all()
    )
    return [PredictionHistoryItem.model_validate(r) for r in records]
