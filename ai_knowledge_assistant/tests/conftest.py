"""Shared pytest fixtures for isolated SQLite persistence and offline API testing."""

from __future__ import annotations

from pathlib import Path
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import backend.database as db_module
from backend.database import Base, get_db
from backend.main import app


@pytest.fixture()
def temp_db_path(tmp_path: Path) -> Path:
    """Return a path to a temporary SQLite file for persistent storage tests."""
    return tmp_path / "test_app.db"


@pytest.fixture()
def client(temp_db_path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Provide a FastAPI TestClient wired to an isolated temporary SQLite database."""
    db_url = f"sqlite:///{temp_db_path}"
    test_engine = create_engine(db_url, connect_args={"check_same_thread": False}, future=True)
    TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine, future=True)

    monkeypatch.setattr(db_module, "engine", test_engine)
    monkeypatch.setattr(db_module, "SessionLocal", TestingSessionLocal)

    import backend.models.database_models  # noqa: F401
    Base.metadata.create_all(bind=test_engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    # Keep document uploads isolated in tmp_path during tests
    from backend.services.rag_service import rag_service

    monkeypatch.setattr(rag_service, "documents_dir", tmp_path / "docs")
    monkeypatch.setattr(rag_service, "vector_store_dir", tmp_path / "vec")
    rag_service._index = None
    rag_service._metadata = []

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()
    test_engine.dispose()
