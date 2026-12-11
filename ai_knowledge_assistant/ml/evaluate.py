"""Evaluation utilities and CLI reporting for the text classification pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


LABEL_NAMES: dict[int, str] = {
    0: "Normal",
    1: "Abuse / Offensive",
}


def compute_binary_metrics(y_true: Any, y_pred: Any) -> dict[str, Any]:
    """Compute binary classification metrics with 'Abuse / Offensive' (1) as positive class."""
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    rec = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[LABEL_NAMES[0], LABEL_NAMES[1]],
        zero_division=0,
    )
    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": cm,
        "confusion_matrix_labels": [LABEL_NAMES[0], LABEL_NAMES[1]],
        "classification_report": report_dict,
        "classification_report_text": report_text,
    }


def evaluate_saved_model(
    model_path: Path | None = None,
    results_path: Path | None = None,
) -> dict[str, Any]:
    """Load saved evaluation results and verify the serialized model artifact."""
    model_file = model_path or (PROJECT_ROOT / "ml" / "saved_models" / "trained_model.joblib")
    results_file = results_path or (PROJECT_ROOT / "ml" / "saved_models" / "evaluation_results.json")

    if not model_file.exists():
        raise FileNotFoundError(f"Trained model not found at {model_file}. Run `python -m ml.train` first.")
    if not results_file.exists():
        raise FileNotFoundError(f"Evaluation results not found at {results_file}. Run `python -m ml.train` first.")

    # Verify the pipeline loads cleanly
    pipeline = joblib.load(model_file)
    with results_file.open("r", encoding="utf-8") as f:
        results = json.load(f)

    results["model_artifact_exists"] = True
    results["supports_predict_proba"] = hasattr(pipeline, "predict_proba")
    return results


if __name__ == "__main__":
    summary = evaluate_saved_model()
    print(f"Dataset: {summary.get('dataset_name')}")
    print(f"Selected Model: {summary.get('selected_model')}")
    test_metrics = summary.get("test_evaluation", {})
    print(f"Test Accuracy : {test_metrics.get('accuracy')}")
    print(f"Test Precision: {test_metrics.get('precision')}")
    print(f"Test Recall   : {test_metrics.get('recall')}")
    print(f"Test F1-Score : {test_metrics.get('f1_score')}")
    print("Confusion Matrix [Normal, Abuse / Offensive]:", test_metrics.get("confusion_matrix"))
    print("\nClassification Report:\n")
    print(test_metrics.get("classification_report_text", ""))
