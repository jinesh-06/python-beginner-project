"""Train, compare, select, evaluate, and persist the binary text classifier.

Dataset:
    Davidson et al. (2017) Hate Speech and Offensive Language Dataset
    Source: https://github.com/t-davidson/hate-speech-and-offensive-language (MIT License)
    Mapping:
        class 0 (hate speech) or class 1 (offensive language) -> 1 ("Abuse / Offensive")
        class 2 (neither) -> 0 ("Normal")
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import requests
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.utils.text_processing import clean_ml_text
from ml.evaluate import LABEL_NAMES, compute_binary_metrics

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "t-davidson/hate-speech-and-offensive-language/master/data/labeled_data.csv"
)
DATASET_PATH = PROJECT_ROOT / "ml" / "dataset" / "labeled_data.csv"
SAVED_MODELS_DIR = PROJECT_ROOT / "ml" / "saved_models"
MODEL_OUTPUT_PATH = SAVED_MODELS_DIR / "trained_model.joblib"
RESULTS_OUTPUT_PATH = SAVED_MODELS_DIR / "evaluation_results.json"


def download_dataset_if_needed(dataset_path: Path = DATASET_PATH) -> Path:
    """Download the public Davidson et al. dataset if not already cached locally."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    if dataset_path.exists() and dataset_path.stat().st_size > 1000:
        return dataset_path

    print(f"Downloading public offensive language dataset from {DATASET_URL} ...")
    response = requests.get(DATASET_URL, timeout=60)
    response.raise_for_status()
    dataset_path.write_bytes(response.content)
    print(f"Dataset saved to {dataset_path} ({dataset_path.stat().st_size} bytes)")
    return dataset_path


def load_and_prepare_dataset(dataset_path: Path = DATASET_PATH) -> pd.DataFrame:
    """Load CSV, handle missing values, clean text, and map classes to binary labels."""
    df = pd.read_csv(dataset_path)

    if "tweet" not in df.columns or "class" not in df.columns:
        raise ValueError("Expected columns 'tweet' and 'class' in dataset.")

    # Handle missing values and non-string entries
    df = df[["tweet", "class"]].dropna(subset=["tweet", "class"]).copy()
    df["tweet"] = df["tweet"].astype(str)
    df["cleaned_text"] = df["tweet"].apply(clean_ml_text)
    df = df[df["cleaned_text"].str.len() > 0].copy()

    # Map 3-class labels (0=hate, 1=offensive, 2=neither) to binary labels
    # 1 = Abuse / Offensive, 0 = Normal
    df["label"] = df["class"].apply(lambda c: 0 if int(c) == 2 else 1)
    return df.reset_index(drop=True)


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Create TF-IDF + classifier pipelines for candidate models.

    Note: LinearSVC does not natively output probabilities, so it is wrapped in
    CalibratedClassifierCV (Platt scaling) to provide properly calibrated
    probabilities via predict_proba rather than exposing uncalibrated margins.
    """
    tfidf_params: dict[str, Any] = {
        "preprocessor": clean_ml_text,
        "ngram_range": (1, 2),
        "max_features": 25000,
        "min_df": 2,
        "sublinear_tf": True,
    }

    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    LogisticRegression(
                        C=2.0,
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        ),
        "Linear SVM (Calibrated)": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        estimator=LinearSVC(
                            C=1.0,
                            class_weight="balanced",
                            random_state=42,
                            max_iter=5000,
                        ),
                        cv=3,
                        method="sigmoid",
                    ),
                ),
            ]
        ),
        "Multinomial Naive Bayes": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**tfidf_params)),
                ("clf", MultinomialNB(alpha=0.5)),
            ]
        ),
    }


def train_and_evaluate(dataset_path: Path | None = None) -> dict[str, Any]:
    """Run stratified split, CV comparison, best model selection, and held-out test eval."""
    csv_path = download_dataset_if_needed(dataset_path or DATASET_PATH)
    df = load_and_prepare_dataset(csv_path)

    X = df["tweet"]
    y = df["label"]

    # Stratified 80/20 split: held-out test set is never touched during model selection
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=42,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "f1_macro": "f1_macro",
    }

    pipelines = build_candidate_pipelines()
    validation_comparison: dict[str, dict[str, float]] = {}

    print(
        f"Training on {len(X_train_val)} samples (5-fold CV) "
        f"with {len(X_test)} held-out test samples..."
    )

    for name, pipeline in pipelines.items():
        # TF-IDF is fit strictly inside each CV fold -> zero data leakage
        cv_scores = cross_validate(
            pipeline,
            X_train_val,
            y_train_val,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        summary = {
            "cv_accuracy": round(float(cv_scores["test_accuracy"].mean()), 4),
            "cv_precision": round(float(cv_scores["test_precision"].mean()), 4),
            "cv_recall": round(float(cv_scores["test_recall"].mean()), 4),
            "cv_f1_score": round(float(cv_scores["test_f1"].mean()), 4),
            "cv_macro_f1": round(float(cv_scores["test_f1_macro"].mean()), 4),
        }
        validation_comparison[name] = summary
        print(
            f"  {name}: CV Macro-F1={summary['cv_macro_f1']:.4f}, "
            f"F1={summary['cv_f1_score']:.4f}, Acc={summary['cv_accuracy']:.4f}"
        )

    # Select best model based on validation Macro-F1 (accounts for class imbalance)
    best_model_name = max(
        validation_comparison,
        key=lambda model_name: validation_comparison[model_name]["cv_macro_f1"],
    )
    print(f"\nSelected best model (by 5-fold CV Macro-F1): {best_model_name}")

    # Refit only the selected pipeline on the full training/validation split
    best_pipeline = pipelines[best_model_name]
    best_pipeline.fit(X_train_val, y_train_val)

    # Evaluate once on the held-out test set
    y_test_pred = best_pipeline.predict(X_test)
    test_metrics = compute_binary_metrics(y_test, y_test_pred)

    print("\nHeld-Out Test Evaluation:")
    print(f"  Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"  Precision: {test_metrics['precision']:.4f}")
    print(f"  Recall   : {test_metrics['recall']:.4f}")
    print(f"  F1-Score : {test_metrics['f1_score']:.4f}")
    print(f"  Macro F1 : {test_metrics['macro_f1']:.4f}")
    print(f"  Confusion Matrix: {test_metrics['confusion_matrix']}")
    print("\nClassification Report:\n" + test_metrics["classification_report_text"])

    SAVED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_OUTPUT_PATH)

    class_counts = df["label"].value_counts().to_dict()
    results: dict[str, Any] = {
        "dataset_name": "Davidson et al. (2017) Hate Speech and Offensive Language Dataset",
        "dataset_source": DATASET_URL,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": int(len(df)),
        "train_val_samples": int(len(X_train_val)),
        "test_samples": int(len(X_test)),
        "class_distribution": {
            LABEL_NAMES[0]: int(class_counts.get(0, 0)),
            LABEL_NAMES[1]: int(class_counts.get(1, 0)),
        },
        "selection_metric": "cv_macro_f1",
        "selected_model": best_model_name,
        "supports_calibrated_probabilities": hasattr(best_pipeline, "predict_proba"),
        "validation_comparison": validation_comparison,
        "test_evaluation": test_metrics,
    }

    with RESULTS_OUTPUT_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved trained pipeline to {MODEL_OUTPUT_PATH}")
    print(f"Saved evaluation results to {RESULTS_OUTPUT_PATH}")
    return results


if __name__ == "__main__":
    train_and_evaluate()
