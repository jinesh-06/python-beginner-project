"""Tests for POST /chat and POST /documents/upload with mocked AI & embedding services."""

from __future__ import annotations

import numpy as np

from backend.services.gemini_service import INSUFFICIENT_CONTEXT_MESSAGE, gemini_service
from backend.services.rag_service import rag_service


def test_invalid_chat_request_returns_validation_error(client):
    """Missing fields or blank message/session_id must return HTTP 422."""
    resp_missing = client.post("/chat", json={"session_id": "s1"})
    assert resp_missing.status_code == 422

    resp_blank = client.post("/chat", json={"session_id": "   ", "message": "   "})
    assert resp_blank.status_code == 422


def test_chat_endpoint_with_mocked_gemini_and_retrieval(client, monkeypatch):
    """Chat endpoint retrieves chunks, calls Gemini, persists history, and returns sources."""
    fake_chunks = [
        {
            "document": "machine_learning.pdf",
            "page": 2,
            "chunk_id": "machine_learning.pdf::p2::c0_abc123",
            "score": 0.89,
            "text": "Machine learning algorithms learn patterns from historical data.",
        }
    ]

    monkeypatch.setattr(rag_service, "retrieve", lambda query: fake_chunks)
    monkeypatch.setattr(
        gemini_service,
        "generate_grounded_answer",
        lambda question, retrieved_chunks, conversation_history=None: (
            "Machine learning algorithms learn patterns from data.",
            True,
        ),
    )

    response = client.post(
        "/chat",
        json={"session_id": "demo-session-1", "message": "What is machine learning?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["session_id"] == "demo-session-1"
    assert "learn patterns from data" in body["answer"]
    assert body["grounded"] is True
    assert len(body["sources"]) == 1
    assert body["sources"][0]["document"] == "machine_learning.pdf"
    assert body["sources"][0]["page"] == 2


def test_chat_returns_insufficient_context_when_no_chunks_found(client, monkeypatch):
    """When retrieval finds nothing relevant, assistant must not invent sources."""
    monkeypatch.setattr(rag_service, "retrieve", lambda query: [])
    # Ensure real Gemini API is NOT called (would fail without API key if called)
    monkeypatch.setattr(gemini_service, "api_key", "")

    response = client.post(
        "/chat",
        json={"session_id": "empty-rag-session", "message": "What is quantum teleportation?"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["grounded"] is False
    assert body["sources"] == []
    assert body["answer"] == INSUFFICIENT_CONTEXT_MESSAGE


def test_document_upload_rejects_unsupported_file_types(client):
    """Uploading unsupported file extensions such as .exe or .csv must return HTTP 400."""
    response = client.post(
        "/documents/upload",
        files={"file": ("malware.exe", b"binary-data", "application/octet-stream")},
    )
    assert response.status_code == 400
    assert "Unsupported file type" in response.json()["detail"]


def test_document_upload_accepts_txt_with_mocked_embedder(client, monkeypatch):
    """Uploading a valid TXT file chunks and indexes it cleanly into FAISS."""
    monkeypatch.setattr(
        rag_service.embedder,
        "embed_texts",
        lambda texts: np.ones((len(texts), 8), dtype=np.float32),
    )
    monkeypatch.setattr(
        rag_service.embedder,
        "embed_query",
        lambda query: np.ones((1, 8), dtype=np.float32),
    )

    response = client.post(
        "/documents/upload",
        files={
            "file": (
                "notes.txt",
                b"FastAPI is a modern Python web framework for building APIs.",
                "text/plain",
            )
        },
    )
    assert response.status_code == 201
    data = response.json()
    assert data["document"]["filename"] == "notes.txt"
    assert data["document"]["status"] == "indexed"
    assert data["chunks_indexed"] >= 1

    list_resp = client.get("/documents")
    assert list_resp.status_code == 200
    assert len(list_resp.json()) == 1
