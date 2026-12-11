"""Text cleaning and document chunking utilities shared across ML and RAG."""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters while preserving meaning."""
    if not isinstance(text, str):
        return ""
    cleaned = re.sub(r"\s+", " ", text)
    return cleaned.strip()


def clean_ml_text(text: str) -> str:
    """Clean social/comment text for TF-IDF text classification.

    Removes URLs, @mentions, RT markers, HTML entities, and collapses whitespace
    while preserving words and negation cues.
    """
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\brt\b", " ", text)
    text = re.sub(r"&#?\w+;", " ", text)
    text = re.sub(r"[^a-z0-9\s'!?]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 500, chunk_overlap: int = 100) -> list[str]:
    """Split text into overlapping character-bounded chunks on word boundaries."""
    normalized = clean_text(text)
    if not normalized:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size")

    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    text_length = len(normalized)

    while start < text_length:
        end = min(start + chunk_size, text_length)
        if end < text_length:
            # Prefer breaking on whitespace so words are not split mid-token
            last_space = normalized.rfind(" ", start, end)
            if last_space > start + chunk_size // 2:
                end = last_space

        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks
