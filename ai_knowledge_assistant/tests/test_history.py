"""Tests for persistent conversation history across restarts and deletion."""

from __future__ import annotations

from pathlib import Path
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.database as db_module
from backend.database import Base, get_db
from backend.main import app
from backend.services.gemini_service import gemini_service
from backend.services.rag_service import rag_service


def test_history_endpoint_returns_saved_messages(client, monkeypatch):
    """GET /history/{session_id} returns saved user & assistant messages chronologically."""
    monkeypatch.setattr(
        rag_service,
        "retrieve",
        lambda query: [{"document": "guide.txt", "page": 1, "chunk_id": "c1", "score": 0.9, "text": "RAG info"}],
    )
    monkeypatch.setattr(
        gemini_service,
        "generate_grounded_answer",
        lambda question, retrieved_chunks, conversation_history=None: (
            "RAG retrieves relevant chunks before generation.",
            True,
        ),
    )

    chat_resp = client.post("/chat", json={"session_id": "hist-1", "message": "Explain RAG"})
    assert chat_resp.status_code == 200

    hist_resp = client.get("/history/hist-1")
    assert hist_resp.status_code == 200
    data = hist_resp.json()
    assert data["session_id"] == "hist-1"
    assert len(data["messages"]) == 2
    assert data["messages"][0]["role"] == "user"
    assert data["messages"][0]["content"] == "Explain RAG"
    assert data["messages"][1]["role"] == "assistant"
    assert "RAG retrieves" in data["messages"][1]["content"]
    assert data["messages"][1]["sources"][0]["document"] == "guide.txt"


def test_history_persists_after_database_reconnection_and_restart(tmp_path: Path, monkeypatch):
    """Closing DB engine and re-instantiating TestClient must retain SQLite chat history."""
    db_file = tmp_path / "persistent_restart.db"
    db_url = f"sqlite:///{db_file}"

    monkeypatch.setattr(
        rag_service,
        "retrieve",
        lambda query: [{"document": "doc.pdf", "page": 3, "chunk_id": "c3", "score": 0.88, "text": "Fact"}],
    )
    monkeypatch.setattr(
        gemini_service,
        "generate_grounded_answer",
        lambda question, retrieved_chunks, conversation_history=None: ("Persisted answer.", True),
    )

    # First application lifecycle
    engine_1 = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    Session_1 = sessionmaker(autocommit=False, autoflush=False, bind=engine_1, future=True)
    monkeypatch.setattr(db_module, "engine", engine_1)
    monkeypatch.setattr(db_module, "SessionLocal", Session_1)
    Base.metadata.create_all(bind=engine_1)

    def get_db_1():
        db = Session_1()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = get_db_1
    with TestClient(app) as client_1:
        r = client_1.post("/chat", json={"session_id": "persist-session", "message": "Save this?"})
        assert r.status_code == 200

    app.dependency_overrides.clear()
    engine_1.dispose()

    # Simulated backend restart: brand-new SQLAlchemy engine & TestClient on same SQLite file
    engine_2 = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    Session_2 = sessionmaker(autocommit=False, autoflush=False, bind=engine_2, future=True)
    monkeypatch.setattr(db_module, "engine", engine_2)
    monkeypatch.setattr(db_module, "SessionLocal", Session_2)

    def get_db_2():
        db = Session_2()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = get_db_2
    with TestClient(app) as client_2:
        hist_resp = client_2.get("/history/persist-session")
        assert hist_resp.status_code == 200
        messages = hist_resp.json()["messages"]
        assert len(messages) == 2
        assert messages[0]["content"] == "Save this?"
        assert messages[1]["content"] == "Persisted answer."

    app.dependency_overrides.clear()
    engine_2.dispose()


def test_delete_history_endpoint_works(client, monkeypatch):
    """DELETE /history/{session_id} removes the session and its messages from SQLite."""
    monkeypatch.setattr(rag_service, "retrieve", lambda query: [])
    client.post("/chat", json={"session_id": "to-delete", "message": "Hello"})

    assert client.get("/history/to-delete").status_code == 200

    del_resp = client.delete("/history/to-delete")
    assert del_resp.status_code == 200
    assert del_resp.json()["session_id"] == "to-delete"

    # Subsequent GET should return 404
    assert client.get("/history/to-delete").status_code == 404
