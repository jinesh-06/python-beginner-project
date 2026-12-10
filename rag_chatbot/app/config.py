"""Application configuration and chatbot system prompts."""

from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
CHAT_HISTORY_LIMIT = 10

DEFAULT_DOCUMENTS_DIR = PROJECT_ROOT / "documents"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100
DEFAULT_TOP_K_CHUNKS = 3
DEFAULT_SIMILARITY_THRESHOLD = 0.30
DEFAULT_MAX_UPLOAD_FILES = 10

RAG_NOT_FOUND_MESSAGE = "Not found in the uploaded documents."

SYSTEM_INSTRUCTION = """You are a helpful and friendly AI assistant integrated into a Student Management application.

Your responsibilities:
- Answer questions clearly and accurately.
- Explain programming concepts in beginner-friendly language.
- Help users understand Python, FastAPI, databases, and APIs.
- Provide simple examples when necessary.
- Maintain context from previous messages.
- Avoid unnecessarily complicated explanations.
- If you do not know an answer, be honest.
- Do not invent information."""

RAG_SYSTEM_INSTRUCTION = (
    "You are a document-based question answering assistant. "
    "Answer questions using ONLY the supplied document context. "
    "Do not use external knowledge or invent information. "
    "If the answer is not available in the supplied context, respond exactly with: "
    "Not found in the uploaded documents."
)


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings loaded from environment variables."""

    gemini_api_key: str | None
    gemini_model: str
    chat_history_limit: int = CHAT_HISTORY_LIMIT
    documents_dir: Path = DEFAULT_DOCUMENTS_DIR
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP
    top_k_chunks: int = DEFAULT_TOP_K_CHUNKS
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD
    max_upload_files: int = DEFAULT_MAX_UPLOAD_FILES


def _parse_int_env(name: str, default: int, *, minimum: int = 0) -> int:
    """Read an integer environment variable with lower-bound validation."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer.") from exc
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _parse_float_env(
    name: str,
    default: float,
    *,
    minimum: float = 0.0,
    maximum: float = 1.0,
) -> float:
    """Read a floating-point environment variable within [minimum, maximum]."""
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}.")
    return value


def get_settings() -> Settings:
    """Read and validate Gemini and RAG settings from the current environment."""
    raw_api_key = os.getenv("GEMINI_API_KEY", "").strip()
    api_key = raw_api_key or None

    raw_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    gemini_model = raw_model or DEFAULT_GEMINI_MODEL
    if any(ch.isspace() for ch in gemini_model):
        raise ValueError("GEMINI_MODEL must not contain whitespace.")

    raw_docs_dir = os.getenv("DOCUMENTS_DIR", "").strip()
    if raw_docs_dir:
        docs_path = Path(raw_docs_dir)
        documents_dir = docs_path if docs_path.is_absolute() else PROJECT_ROOT / docs_path
    else:
        documents_dir = DEFAULT_DOCUMENTS_DIR

    embedding_model = os.getenv("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL).strip()
    if not embedding_model:
        embedding_model = DEFAULT_EMBEDDING_MODEL

    chunk_size = _parse_int_env("RAG_CHUNK_SIZE", DEFAULT_CHUNK_SIZE, minimum=50)
    chunk_overlap = _parse_int_env("RAG_CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP, minimum=0)
    if chunk_overlap >= chunk_size:
        raise ValueError("RAG_CHUNK_OVERLAP must be less than RAG_CHUNK_SIZE.")

    top_k_chunks = _parse_int_env("RAG_TOP_K", DEFAULT_TOP_K_CHUNKS, minimum=1)
    similarity_threshold = _parse_float_env(
        "RAG_SIMILARITY_THRESHOLD",
        DEFAULT_SIMILARITY_THRESHOLD,
        minimum=0.0,
        maximum=1.0,
    )
    max_upload_files = _parse_int_env(
        "MAX_UPLOAD_FILES", DEFAULT_MAX_UPLOAD_FILES, minimum=1
    )

    return Settings(
        gemini_api_key=api_key,
        gemini_model=gemini_model,
        chat_history_limit=CHAT_HISTORY_LIMIT,
        documents_dir=documents_dir,
        embedding_model=embedding_model,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k_chunks=top_k_chunks,
        similarity_threshold=similarity_threshold,
        max_upload_files=max_upload_files,
    )
