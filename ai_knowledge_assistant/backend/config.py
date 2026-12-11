"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Load environment variables from .env if present (never hardcode secrets)
load_dotenv(PROJECT_ROOT / ".env")


class Settings:
    """Centralized settings for backend, RAG, ML, and database."""

    APP_NAME: str = "AI Knowledge Assistant & Smart Text Classifier"
    APP_VERSION: str = "1.0.0"

    GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "").strip()
    GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./app.db").strip()

    MODEL_PATH: Path = Path(
        os.getenv("MODEL_PATH", str(PROJECT_ROOT / "ml" / "saved_models" / "trained_model.joblib"))
    )
    EVALUATION_RESULTS_PATH: Path = Path(
        os.getenv(
            "EVALUATION_RESULTS_PATH",
            str(PROJECT_ROOT / "ml" / "saved_models" / "evaluation_results.json"),
        )
    )

    DOCUMENTS_DIR: Path = Path(os.getenv("DOCUMENTS_DIR", str(PROJECT_ROOT / "rag" / "documents")))
    VECTOR_STORE_DIR: Path = Path(
        os.getenv("VECTOR_STORE_DIR", str(PROJECT_ROOT / "rag" / "vector_store"))
    )

    EMBEDDING_MODEL_NAME: str = os.getenv("EMBEDDING_MODEL_NAME", "all-MiniLM-L6-v2").strip()
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "500"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "100"))
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "4"))
    SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))

    ALLOWED_EXTENSIONS: tuple[str, ...] = (".pdf", ".txt")
    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv(
            "CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5500,http://127.0.0.1:5500,http://localhost:8000,http://127.0.0.1:8000,http://localhost:8080,http://127.0.0.1:8080",
        ).split(",")
        if origin.strip()
    ]


settings = Settings()
