"""Tests for Gemini chat integration, conversation memory, streaming, and fallback."""

from collections.abc import AsyncIterator, Generator
from pathlib import Path
import sqlite3
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from google.genai import errors
import httpx
import pytest
from sqlalchemy import URL, create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import SYSTEM_INSTRUCTION
from app.database import ensure_schema, get_db
from app.main import create_app
from app.models import Message
from app.routers.chat import get_chat_service
from app.services.chat_service import ChatService
from app.services.gemini_service import GeminiService


class FakeAsyncModels:
    """Fake google-genai AsyncModels supporting generate_content and streaming."""

    def __init__(
        self,
        reply_text: str = "Mocked Gemini reply.",
        stream_chunks: list[str] | None = None,
        error: Exception | None = None,
        stream_error_after_first: Exception | None = None,
    ) -> None:
        self.reply_text = reply_text
        self.stream_chunks = stream_chunks or ["Mocked ", "streamed ", "reply."]
        self.error = error
        self.stream_error_after_first = stream_error_after_first
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(text=self.reply_text)

    async def generate_content_stream(
        self,
        *,
        model: str,
        contents: Any,
        config: Any = None,
    ) -> AsyncIterator[SimpleNamespace]:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error

        async def _iterate() -> AsyncIterator[SimpleNamespace]:
            for index, text in enumerate(self.stream_chunks):
                if index == 1 and self.stream_error_after_first is not None:
                    raise self.stream_error_after_first
                yield SimpleNamespace(text=text)

        return _iterate()


class FakeGenAIClient:
    """Fake google-genai Client recording lifecycle cleanup calls."""

    def __init__(self, models: FakeAsyncModels) -> None:
        self.closed = False
        self.aio = SimpleNamespace(
            models=models,
            aclose=self._aclose,
        )

    async def _aclose(self) -> None:
        self.closed = True


def _build_test_client_with_fake_gemini(
    tmp_path: Path,
    fake_models: FakeAsyncModels,
) -> tuple[TestClient, list[FakeGenAIClient], sessionmaker[Session]]:
    database_path = tmp_path / "chat_test.sqlite3"
    test_engine = create_engine(
        URL.create("sqlite", database=str(database_path)),
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )
    ensure_schema(test_engine)

    created_clients: list[FakeGenAIClient] = []

    def client_factory(_api_key: str) -> FakeGenAIClient:
        fake_client = FakeGenAIClient(fake_models)
        created_clients.append(fake_client)
        return fake_client

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_chat_service() -> ChatService:
        return ChatService(
            gemini_service=GeminiService(client_factory=client_factory)
        )

    app = create_app(test_engine)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_chat_service] = override_chat_service
    return TestClient(app), created_clients, TestingSessionLocal


def test_chat_with_mocked_gemini_and_sqlite_persistence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-flash")
    fake_models = FakeAsyncModels(
        reply_text="Inheritance lets a child class reuse attributes from a parent class."
    )
    test_client, created_clients, session_factory = _build_test_client_with_fake_gemini(
        tmp_path, fake_models
    )

    with test_client:
        response = test_client.post(
            "/chat",
            json={
                "session_id": "session_001",
                "message": "What is Python inheritance?",
            },
        )

    assert response.status_code == 200
    assert response.headers["X-Chat-Provider"] == "gemini"
    assert response.json() == {
        "session_id": "session_001",
        "reply": "Inheritance lets a child class reuse attributes from a parent class.",
        "provider": "gemini",
    }
    assert len(created_clients) == 1
    assert created_clients[0].closed is True

    recorded_call = fake_models.calls[0]
    assert recorded_call["model"] == "gemini-2.5-flash"
    assert recorded_call["config"].system_instruction == SYSTEM_INSTRUCTION
    assert len(recorded_call["contents"]) == 1
    assert recorded_call["contents"][0].role == "user"
    assert recorded_call["contents"][0].parts[0].text == "What is Python inheritance?"

    with session_factory() as db:
        saved = list(
            db.scalars(
                select(Message)
                .where(Message.session_id == "session_001")
                .order_by(Message.id)
            ).all()
        )
    assert [(m.role, m.sender, m.message) for m in saved] == [
        ("user", "user", "What is Python inheritance?"),
        (
            "assistant",
            "assistant",
            "Inheritance lets a child class reuse attributes from a parent class.",
        ),
    ]


def test_chat_missing_api_key_uses_fallback_and_persists_history(
    client: TestClient,
) -> None:
    response = client.post(
        "/chat",
        json={
            "session_id": "session_fallback",
            "message": "What is Python inheritance?",
        },
    )

    assert response.status_code == 200
    assert response.headers["X-Chat-Provider"] == "fallback"
    assert response.headers["X-Fallback-Reason"] == "missing_api_key"

    body = response.json()
    assert body["session_id"] == "session_fallback"
    assert body["provider"] == "fallback"
    assert "inheritance" in body["reply"].lower()

    messages_response = client.get("/messages")
    assert messages_response.status_code == 200
    stored = messages_response.json()
    assert len(stored) == 2
    assert stored[0]["session_id"] == "session_fallback"
    assert stored[0]["role"] == "user"
    assert stored[1]["role"] == "assistant"


def test_chat_stream_with_mocked_gemini(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_models = FakeAsyncModels(stream_chunks=["FastAPI ", "makes ", "APIs easy."])
    test_client, created_clients, session_factory = _build_test_client_with_fake_gemini(
        tmp_path, fake_models
    )

    with test_client:
        with test_client.stream(
            "POST",
            "/chat/stream",
            json={"session_id": "stream_001", "message": "Explain FastAPI"},
        ) as response:
            chunks = list(response.iter_text())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["X-Chat-Provider"] == "gemini"
    assert chunks == ["FastAPI ", "makes ", "APIs easy."]
    assert "".join(chunks) == "FastAPI makes APIs easy."
    assert created_clients[0].closed is True

    with session_factory() as db:
        saved = list(
            db.scalars(
                select(Message)
                .where(Message.session_id == "stream_001")
                .order_by(Message.id)
            ).all()
        )
    assert [(m.role, m.message) for m in saved] == [
        ("user", "Explain FastAPI"),
        ("assistant", "FastAPI makes APIs easy."),
    ]


def test_chat_stream_missing_api_key_streams_fallback(client: TestClient) -> None:
    with client.stream(
        "POST",
        "/chat/stream",
        json={"session_id": "stream_fallback", "message": "How does FastAPI work?"},
    ) as response:
        chunks = list(response.iter_text())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.headers["X-Chat-Provider"] == "fallback"
    assert response.headers["X-Fallback-Reason"] == "missing_api_key"
    assert len(chunks) >= 2
    full_reply = "".join(chunks)
    assert "FastAPI" in full_reply

    stored = client.get("/messages").json()
    assert len(stored) == 2
    assert stored[0]["message"] == "How does FastAPI work?"
    assert stored[1]["message"] == full_reply


def test_history_retrieves_only_latest_10_messages_in_chronological_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_models = FakeAsyncModels(reply_text="Latest answer")
    test_client, _, session_factory = _build_test_client_with_fake_gemini(
        tmp_path, fake_models
    )

    with session_factory() as db:
        for turn in range(1, 8):
            db.add(
                Message(
                    session_id="session_long",
                    role="user",
                    sender="user",
                    message=f"user-{turn}",
                )
            )
            db.add(
                Message(
                    session_id="session_long",
                    role="assistant",
                    sender="assistant",
                    message=f"assistant-{turn}",
                )
            )
        db.commit()

    with test_client:
        response = test_client.post(
            "/chat",
            json={"session_id": "session_long", "message": "current-question"},
        )

    assert response.status_code == 200
    sent_contents = fake_models.calls[0]["contents"]
    assert len(sent_contents) == 11  # 10 latest history messages + 1 current prompt
    sent_texts = [item.parts[0].text for item in sent_contents]
    sent_roles = [item.role for item in sent_contents]

    assert sent_texts == [
        "user-3",
        "assistant-3",
        "user-4",
        "assistant-4",
        "user-5",
        "assistant-5",
        "user-6",
        "assistant-6",
        "user-7",
        "assistant-7",
        "current-question",
    ]
    assert sent_roles == [
        "user",
        "model",
        "user",
        "model",
        "user",
        "model",
        "user",
        "model",
        "user",
        "model",
        "user",
    ]


def test_different_sessions_have_isolated_histories(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_models = FakeAsyncModels(reply_text="Session reply")
    test_client, _, _ = _build_test_client_with_fake_gemini(tmp_path, fake_models)

    with test_client:
        test_client.post(
            "/chat",
            json={"session_id": "alpha", "message": "Secret alpha topic"},
        )
        test_client.post(
            "/chat",
            json={"session_id": "beta", "message": "Hello from beta"},
        )

    beta_contents = fake_models.calls[1]["contents"]
    beta_texts = [item.parts[0].text for item in beta_contents]
    assert beta_texts == ["Hello from beta"]


def test_conversation_history_persists_across_app_restarts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    db_file = tmp_path / "persistent.sqlite3"
    persistent_engine = create_engine(
        URL.create("sqlite", database=str(db_file)),
        connect_args={"check_same_thread": False},
    )
    PersistentSession = sessionmaker(
        bind=persistent_engine, autoflush=False, autocommit=False
    )

    def make_client(models: FakeAsyncModels) -> TestClient:
        def override_db() -> Generator[Session, None, None]:
            db = PersistentSession()
            try:
                yield db
            finally:
                db.close()

        app = create_app(persistent_engine)
        app.dependency_overrides[get_db] = override_db
        app.dependency_overrides[get_chat_service] = lambda: ChatService(
            gemini_service=GeminiService(
                client_factory=lambda _key: FakeGenAIClient(models)
            )
        )
        return TestClient(app)

    first_models = FakeAsyncModels(reply_text="Nice to meet you, Ada!")
    with make_client(first_models) as client_one:
        r1 = client_one.post(
            "/chat",
            json={"session_id": "persist_001", "message": "My name is Ada."},
        )
        assert r1.status_code == 200

    second_models = FakeAsyncModels(reply_text="Your name is Ada.")
    with make_client(second_models) as client_two:
        r2 = client_two.post(
            "/chat",
            json={"session_id": "persist_001", "message": "What is my name?"},
        )
        assert r2.status_code == 200

    persistent_engine.dispose()

    second_texts = [
        item.parts[0].text for item in second_models.calls[0]["contents"]
    ]
    assert second_texts == [
        "My name is Ada.",
        "Nice to meet you, Ada!",
        "What is my name?",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "session_001", "message": ""},
        {"session_id": "session_001", "message": "   "},
        {"session_id": "", "message": "Hello"},
        {"session_id": "   ", "message": "Hello"},
    ],
)
def test_empty_message_or_session_validation_returns_422(
    client: TestClient,
    payload: dict[str, str],
) -> None:
    normal_response = client.post("/chat", json=payload)
    stream_response = client.post("/chat/stream", json=payload)

    assert normal_response.status_code == 422
    assert stream_response.status_code == 422


@pytest.mark.parametrize(
    ("error", "expected_reason"),
    [
        (
            errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            ),
            "rate_limit",
        ),
        (
            httpx.ConnectError("Connection failed"),
            "network_error",
        ),
        (
            errors.APIError(
                500,
                {
                    "error": {
                        "code": 500,
                        "message": "Internal error",
                        "status": "INTERNAL",
                    }
                },
            ),
            "provider_error",
        ),
    ],
)
def test_gemini_api_failure_falls_back_gracefully_with_reason(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    expected_reason: str,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_models = FakeAsyncModels(error=error)
    test_client, created_clients, _ = _build_test_client_with_fake_gemini(
        tmp_path, fake_models
    )

    with test_client:
        response = test_client.post(
            "/chat",
            json={"session_id": "err_001", "message": "Explain FastAPI"},
        )

    assert response.status_code == 200
    assert response.json()["provider"] == "fallback"
    assert response.headers["X-Chat-Provider"] == "fallback"
    assert response.headers["X-Fallback-Reason"] == expected_reason
    assert created_clients[0].closed is True


def test_mid_stream_error_does_not_persist_incomplete_assistant_response(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fake_models = FakeAsyncModels(
        stream_chunks=["Partial chunk", "Second chunk"],
        stream_error_after_first=httpx.ReadTimeout("Timed out mid-stream"),
    )
    test_client, created_clients, session_factory = _build_test_client_with_fake_gemini(
        tmp_path, fake_models
    )

    with test_client:
        with test_client.stream(
            "POST",
            "/chat/stream",
            json={"session_id": "mid_err", "message": "Tell me about SQLite"},
        ) as response:
            body_text = "".join(response.iter_text())

    assert response.status_code == 200
    assert "Partial chunk" in body_text
    assert "interrupted" in body_text.lower()
    assert created_clients[0].closed is True

    with session_factory() as db:
        saved = list(
            db.scalars(
                select(Message)
                .where(Message.session_id == "mid_err")
                .order_by(Message.id)
            ).all()
        )
    assert [(m.role, m.message) for m in saved] == [
        ("user", "Tell me about SQLite"),
    ]


def test_frontend_static_routes_and_docs_accessible(client: TestClient) -> None:
    index_response = client.get("/")
    css_response = client.get("/static/style.css")
    js_response = client.get("/static/script.js")
    docs_response = client.get("/docs")

    assert index_response.status_code == 200
    assert "Student Assistant" in index_response.text
    assert css_response.status_code == 200
    assert js_response.status_code == 200
    assert docs_response.status_code == 200


def test_ensure_schema_upgrades_legacy_messages_table(tmp_path: Path) -> None:
    legacy_db = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(legacy_db) as conn:
        conn.execute(
            """
            CREATE TABLE messages (
                id INTEGER PRIMARY KEY,
                sender VARCHAR(100) NOT NULL,
                message TEXT NOT NULL,
                created_at DATETIME NOT NULL
            )
            """
        )
        conn.execute(
            "INSERT INTO messages (sender, message, created_at) VALUES (?, ?, ?)",
            ("Ada", "Legacy note", "2025-01-01T00:00:00+00:00"),
        )
        conn.commit()

    legacy_engine = create_engine(
        URL.create("sqlite", database=str(legacy_db)),
        connect_args={"check_same_thread": False},
    )
    ensure_schema(legacy_engine)
    legacy_engine.dispose()

    with sqlite3.connect(legacy_db) as conn:
        columns = {
            row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()
        }
        rows = conn.execute(
            "SELECT sender, message, session_id, role FROM messages"
        ).fetchall()

    assert {"id", "sender", "message", "created_at", "session_id", "role"} <= columns
    assert rows == [("Ada", "Legacy note", None, None)]


def test_default_wiring_uses_genai_client_and_never_exposes_api_key(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "super-secret-gemini-key-for-test"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)
    fake_models = FakeAsyncModels(reply_text="Wired via default genai.Client.")
    captured_keys: list[str | None] = []

    def fake_client_constructor(*, api_key: str | None = None) -> FakeGenAIClient:
        captured_keys.append(api_key)
        return FakeGenAIClient(fake_models)

    monkeypatch.setattr("app.services.gemini_service.genai.Client", fake_client_constructor)

    response = client.post(
        "/chat",
        json={"session_id": "wiring_001", "message": "Hello Gemini"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "session_id": "wiring_001",
        "reply": "Wired via default genai.Client.",
        "provider": "gemini",
    }
    assert captured_keys == [secret_key]
    assert secret_key not in response.text
    assert secret_key not in caplog.text


def test_stream_initial_provider_failure_falls_back_and_hides_secret(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_key = "another-secret-key-999"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)
    failing_models = FakeAsyncModels(
        error=errors.APIError(
            429,
            {
                "error": {
                    "code": 429,
                    "message": "Rate limit exceeded",
                    "status": "RESOURCE_EXHAUSTED",
                }
            },
        )
    )

    monkeypatch.setattr(
        "app.services.gemini_service.genai.Client",
        lambda *, api_key=None: FakeGenAIClient(failing_models),
    )

    with caplog.at_level("INFO"):
        with client.stream(
            "POST",
            "/chat/stream",
            json={"session_id": "stream_err_001", "message": "What is Pydantic?"},
        ) as response:
            body_text = "".join(response.iter_text())

    assert response.status_code == 200
    assert response.headers["X-Chat-Provider"] == "fallback"
    assert response.headers["X-Fallback-Reason"] == "rate_limit"
    assert "Pydantic" in body_text
    assert secret_key not in body_text
    assert secret_key not in caplog.text

    stored = client.get("/messages").json()
    assert len(stored) == 2
    assert stored[0]["session_id"] == "stream_err_001"
    assert stored[1]["message"] == body_text
