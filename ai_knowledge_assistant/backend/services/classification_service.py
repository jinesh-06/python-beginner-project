"""ML text classification inference service using saved scikit-learn pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import joblib

from backend.config import settings
from ml.evaluate import LABEL_NAMES


class ModelNotFoundError(FileNotFoundError):
    """Raised when the serialized ML pipeline file does not exist."""


class ClassificationService:
    """Loads the trained Joblib pipeline and performs binary text classification."""

    def __init__(
        self,
        model_path: Path | None = None,
        evaluation_path: Path | None = None,
    ) -> None:
        self.model_path = model_path or settings.MODEL_PATH
        self.evaluation_path = evaluation_path or settings.EVALUATION_RESULTS_PATH
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is None:
            if not self.model_path.exists():
                raise ModelNotFoundError(
                    f"Trained ML model not found at {self.model_path}. "
                    "Run `python -m ml.train` first."
                )
            self._pipeline = joblib.load(self.model_path)
        return self._pipeline

    def reload_model(self) -> None:
        """Clear cached pipeline so the next prediction loads from disk."""
        self._pipeline = None

    def is_model_available(self) -> bool:
        """Return True if the trained model artifact exists on disk."""
        return self.model_path.exists()

    def predict(self, text: str) -> tuple[str, Optional[float]]:
        """Classify text into 'Normal' or 'Abuse / Offensive' with calibrated confidence.

        Confidence is only returned when the loaded pipeline exposes calibrated
        `predict_proba`; uncalibrated decision-function scores are never returned as confidence.
        """
        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Input text must not be empty.")

        pipeline = self._load_pipeline()
        raw_pred = int(pipeline.predict([cleaned])[0])
        label = LABEL_NAMES.get(raw_pred, "Abuse / Offensive" if raw_pred == 1 else "Normal")

        confidence: Optional[float] = None
        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba([cleaned])[0]
            classes = list(pipeline.classes_)
            pred_index = classes.index(raw_pred) if raw_pred in classes else raw_pred
            confidence = round(float(probabilities[pred_index]), 4)

        return label, confidence

    def get_evaluation_summary(self) -> dict[str, Any]:
        """Return saved model evaluation metrics for dashboard display."""
        if not self.evaluation_path.exists():
            return {"available": False, "details": {}}

        with self.evaluation_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return {
            "available": True,
            "selected_model": data.get("selected_model"),
            "dataset_name": data.get("dataset_name"),
            "details": data,
        }


classification_service = ClassificationService()
