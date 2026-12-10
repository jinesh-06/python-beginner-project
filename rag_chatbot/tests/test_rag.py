"""Tests for Day 8 Document Q&A (RAG) pipeline and API endpoints."""

from collections.abc import Generator
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from google.genai import errors
import httpx
import numpy as np
import pymupdf
import pytest
from sqlalchemy import URL, create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.config import (
    DEFAULT_GEMINI_MODEL,
    RAG_NOT_FOUND_MESSAGE,
    RAG_SYSTEM_INSTRUCTION,
    Settings,
)
from app.database import ensure_schema, get_db
from app.main import create_app
from app.models import ChunkEmbedding, Document, DocumentChunk
from app.routers.documents import get_rag_service
from app.services.chunking_service import ChunkingService
from app.services.document_service import DocumentProcessingError, DocumentService
from app.services.embedding_service import EmbeddingService, cosine_similarity
from app.services.gemini_service import GeminiService
from app.services.rag_service import RagService
from app.services.retrieval_service import RetrievalService


def _build_pdf_bytes(pages: list[str]) -> bytes:
    """Create an in-memory multi-page PDF document using PyMuPDF."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


class KeywordFakeEncoder:
    """Deterministic semantic-like encoder mapping domain keywords to distinct axes."""

    AXES: dict[str, int] = {
        "attendance": 0,
        "minimum": 0,
        "75%": 0,
        "library": 1,
        "books": 1,
        "borrow": 1,
        "exam": 2,
        "grading": 2,
        "gpa": 2,
        "hostel": 3,
        "curfew": 3,
        "scholarship": 4,
        "merit": 4,
        "tuition": 4,
        "python": 5,
        "fastapi": 5,
    }

    def __init__(self) -> None:
        self.encode_calls = 0

    def encode(
        self,
        sentences: str | list[str],
        *,
        normalize_embeddings: bool = True,
        show_progress_bar: bool = False,
    ) -> np.ndarray:
        self.encode_calls += 1
        items = [sentences] if isinstance(sentences, str) else list(sentences)
        vectors: list[list[float]] = []
        for text in items:
            vec = [0.0] * 8
            lower = text.lower()
            matched = False
            for keyword, axis in self.AXES.items():
                if keyword in lower:
                    vec[axis] += 1.0
                    matched = True
            if not matched:
                # Place unmatched text on orthogonal fallback axes so similarity to domain topics is 0.
                vec[7] = 1.0
            if normalize_embeddings:
                norm = math.sqrt(sum(v * v for v in vec))
                if norm > 0:
                    vec = [v / norm for v in vec]
            vectors.append(vec)
        return np.asarray(vectors, dtype=np.float32)


class FakeRagAsyncModels:
    """Fake google-genai AsyncModels capturing RAG calls and simulating errors."""

    def __init__(
        self,
        reply_text: str = "Students must maintain 75% attendance.",
        error: Exception | None = None,
    ) -> None:
        self.reply_text = reply_text
        self.error = error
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


class FakeRagGenAIClient:
    """Fake google-genai Client recording close calls."""

    def __init__(self, models: FakeRagAsyncModels) -> None:
        self.closed = False
        self.aio = SimpleNamespace(models=models, aclose=self._aclose)

    async def _aclose(self) -> None:
        self.closed = True


def _create_rag_test_client(
    tmp_path: Path,
    *,
    fake_models: FakeRagAsyncModels | None = None,
    threshold: float = 0.30,
    top_k: int = 3,
    api_key: str | None = "test-rag-key",
    db_filename: str = "rag_test.sqlite3",
) -> tuple[
    TestClient,
    sessionmaker[Session],
    KeywordFakeEncoder,
    FakeRagAsyncModels,
    list[FakeRagGenAIClient],
]:
    docs_dir = tmp_path / "documents"
    db_path = tmp_path / db_filename
    test_engine = create_engine(
        URL.create("sqlite", database=str(db_path)),
        connect_args={"check_same_thread": False},
    )
    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )
    ensure_schema(test_engine)

    encoder = KeywordFakeEncoder()
    models = fake_models or FakeRagAsyncModels()
    created_clients: list[FakeRagGenAIClient] = []

    def settings_provider() -> Settings:
        return Settings(
            gemini_api_key=api_key,
            gemini_model=DEFAULT_GEMINI_MODEL,
            documents_dir=docs_dir,
            top_k_chunks=top_k,
            similarity_threshold=threshold,
        )

    def client_factory(_key: str) -> FakeRagGenAIClient:
        client = FakeRagGenAIClient(models)
        created_clients.append(client)
        return client

    def override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    def override_rag_service() -> RagService:
        return RagService(
            settings_provider=settings_provider,
            embedding_service=EmbeddingService(encoder=encoder),
            retrieval_service=RetrievalService(
                top_k=top_k, similarity_threshold=threshold
            ),
            gemini_service=GeminiService(
                settings_provider=settings_provider,
                client_factory=client_factory,
            ),
        )

    app = create_app(test_engine)
    app.dependency_overrides[get_db] = override_get_db
    app.dependency_overrides[get_rag_service] = override_rag_service
    return TestClient(app), TestingSessionLocal, encoder, models, created_clients


# ---------------------------------------------------------------------------
# Document extraction tests (PDF & TXT)
# ---------------------------------------------------------------------------


def test_pdf_text_extraction_preserves_pages() -> None:
    service = DocumentService()
    pdf_bytes = _build_pdf_bytes(
        [
            "Page one covers campus library timings.",
            "Students must maintain 75% attendance to write exams.",
        ]
    )

    extracted = service.extract_text("College_Handbook.pdf", pdf_bytes)

    assert extracted.filename == "College_Handbook.pdf"
    assert extracted.file_type == "pdf"
    assert extracted.page_count == 2
    assert len(extracted.pages) == 2
    assert extracted.pages[0].page_number == 1
    assert "campus library timings" in extracted.pages[0].text
    assert extracted.pages[1].page_number == 2
    assert "75% attendance" in extracted.pages[1].text


def test_pdf_empty_or_corrupted_raises_processing_error() -> None:
    service = DocumentService()
    empty_pdf = _build_pdf_bytes(["   "])

    with pytest.raises(DocumentProcessingError, match="no extractable text"):
        service.extract_text("blank.pdf", empty_pdf)

    with pytest.raises(DocumentProcessingError, match="not a valid PDF"):
        service.extract_text("corrupt.pdf", b"not-a-pdf-file")


def test_txt_text_extraction_bytes_and_file_handling(tmp_path: Path) -> None:
    service = DocumentService()
    txt_bytes = "Hostel curfew is 10:00 PM on weekdays.\n".encode("utf-8")

    extracted = service.extract_text("hostel_rules.txt", txt_bytes)
    assert extracted.filename == "hostel_rules.txt"
    assert extracted.file_type == "txt"
    assert extracted.page_count is None
    assert extracted.pages[0].page_number is None
    assert "10:00 PM" in extracted.pages[0].text

    file_path = tmp_path / "notes.txt"
    file_path.write_text("Library closes at 8 PM.", encoding="utf-8")
    from_disk = service.extract_txt_file(file_path)
    assert from_disk.pages[0].text == "Library closes at 8 PM."

    with pytest.raises(DocumentProcessingError, match="empty"):
        service.extract_text("empty.txt", b"")

    with pytest.raises(DocumentProcessingError, match="UTF-8"):
        service.extract_text("binary.txt", b"\xff\xfe\x00\x80")


# ---------------------------------------------------------------------------
# Chunking & overlap tests
# ---------------------------------------------------------------------------


def test_chunk_generation_preserves_metadata_unique_ids_and_no_lost_text() -> None:
    service = DocumentService()
    sentences = [
        f"Sentence {idx:02d} explains the student academic policy and credit requirements."
        for idx in range(1, 25)
    ]
    full_text = " ".join(sentences)
    extracted = service.extract_text("academic_policy.txt", full_text.encode("utf-8"))

    chunker = ChunkingService(chunk_size=500, chunk_overlap=100)
    chunks = chunker.chunk_document(extracted)

    assert len(chunks) >= 3
    assert len({c.chunk_uid for c in chunks}) == len(chunks)
    assert all(c.filename == "academic_policy.txt" for c in chunks)
    assert all(c.page_number is None for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert all(len(c.content) <= 500 for c in chunks)

    # Every sentence from the original text must appear in at least one chunk.
    combined_chunks_text = " ".join(c.content for c in chunks)
    for sentence in sentences:
        assert sentence in combined_chunks_text


def test_chunk_overlap_shares_approximately_100_characters() -> None:
    words = [f"word{i:03d}" for i in range(1, 160)]
    text = " ".join(words)

    chunker = ChunkingService(chunk_size=500, chunk_overlap=100)
    chunks = chunker.chunk_text(text, filename="Handbook.pdf", page_number=4)

    assert len(chunks) >= 2
    assert all(c.page_number == 4 for c in chunks)

    for prev, nxt in zip(chunks, chunks[1:]):
        # Find the longest suffix of prev that matches a prefix of nxt.
        max_possible = min(len(prev.content), len(nxt.content))
        overlap_len = 0
        for candidate in range(max_possible, 0, -1):
            if prev.content.endswith(nxt.content[:candidate]):
                overlap_len = candidate
                break
        assert overlap_len >= 90


# ---------------------------------------------------------------------------
# Embedding & cosine similarity tests
# ---------------------------------------------------------------------------


def test_embedding_generation_normalizes_and_reuses_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sentence_transformers

    from app.services import embedding_service

    load_count = 0

    class DummySentenceTransformer:
        def __init__(self, model_name: str) -> None:
            nonlocal load_count
            load_count += 1
            self.model_name = model_name

        def encode(
            self,
            sentences: str | list[str],
            *,
            normalize_embeddings: bool = True,
            show_progress_bar: bool = False,
        ) -> np.ndarray:
            return np.asarray([[3.0, 4.0] for _ in sentences], dtype=np.float32)

    monkeypatch.setattr(
        sentence_transformers, "SentenceTransformer", DummySentenceTransformer
    )
    monkeypatch.setattr(embedding_service, "_MODEL_CACHE", {})

    service = EmbeddingService(model_name="sentence-transformers/all-MiniLM-L6-v2")
    chunk_vecs = service.embed_texts(["Chunk A", "Chunk B"])
    query_vec = service.embed_query("Question?")

    assert load_count == 1
    assert len(chunk_vecs) == 2
    assert math.isclose(math.sqrt(sum(x * x for x in chunk_vecs[0])), 1.0, rel_tol=1e-5)
    assert math.isclose(math.sqrt(sum(x * x for x in query_vec)), 1.0, rel_tol=1e-5)


def test_cosine_similarity_calculations() -> None:
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0, rel_tol=1e-6)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-6)
    assert math.isclose(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0, rel_tol=1e-6)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


# ---------------------------------------------------------------------------
# Retrieval top-3 & threshold tests
# ---------------------------------------------------------------------------


def test_top_3_retrieval_and_similarity_threshold(tmp_path: Path) -> None:
    db_path = tmp_path / "retrieval.sqlite3"
    engine = create_engine(
        URL.create("sqlite", database=str(db_path)),
        connect_args={"check_same_thread": False},
    )
    TestingSession = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    ensure_schema(engine)

    with TestingSession() as db:
        doc = Document(
            filename="policies.txt",
            stored_filename="abc_policies.txt",
            file_path=str(tmp_path / "abc_policies.txt"),
            file_type="txt",
            file_size=100,
            file_hash="hash123",
            page_count=None,
            chunk_count=5,
        )
        db.add(doc)
        db.flush()

        vectors = [
            ([0.99, 0.14, 0.0], "Best attendance chunk"),
            ([0.90, 0.43, 0.0], "Second attendance chunk"),
            ([0.80, 0.60, 0.0], "Third attendance chunk"),
            ([0.65, 0.76, 0.0], "Fourth attendance chunk"),
            ([0.0, 0.0, 1.0], "Unrelated chunk"),
        ]
        for idx, (vec, text) in enumerate(vectors):
            chunk = DocumentChunk(
                chunk_uid=f"uid-{idx}",
                document_id=doc.id,
                filename="policies.txt",
                page_number=idx + 1,
                chunk_index=idx,
                content=text,
                char_count=len(text),
            )
            db.add(chunk)
            db.flush()
            db.add(
                ChunkEmbedding(
                    chunk_id=chunk.id,
                    model_name="test-model",
                    dimensions=3,
                    vector_json=str(vec),
                )
            )
        db.commit()

        retriever = RetrievalService(top_k=3, similarity_threshold=0.70)
        results = retriever.retrieve(db, [1.0, 0.0, 0.0])

        assert len(results) == 3
        assert [r.content for r in results] == [
            "Best attendance chunk",
            "Second attendance chunk",
            "Third attendance chunk",
        ]
        assert results[0].similarity >= results[1].similarity >= results[2].similarity

        strict_results = retriever.retrieve(db, [1.0, 0.0, 0.0], threshold=0.995)
        assert strict_results == []

    engine.dispose()


# ---------------------------------------------------------------------------
# API endpoints & end-to-end RAG integration tests
# ---------------------------------------------------------------------------


def test_document_upload_multi_and_duplicate_skip(tmp_path: Path) -> None:
    test_client, session_factory, encoder, _, _ = _create_rag_test_client(tmp_path)
    pdf_bytes = _build_pdf_bytes(
        ["Minimum attendance is 75% for all undergraduate students."]
    )

    with test_client:
        upload_files = [
            ("files", ("handbook.pdf", pdf_bytes, "application/pdf")),
            ("files", ("library.txt", b"Students may borrow 4 books.", "text/plain")),
            ("files", ("exams.txt", b"Grading uses a 10-point GPA scale.", "text/plain")),
            ("files", ("hostel.txt", b"Hostel curfew is 10 PM.", "text/plain")),
            ("files", ("scholarships.txt", b"Merit scholarships cover 50% tuition.", "text/plain")),
        ]
        response = test_client.post("/documents/upload", files=upload_files)

        assert response.status_code == 201
        body = response.json()
        assert body["status"] == "success"
        assert body["uploaded_count"] == 5
        assert body["skipped_duplicates"] == 0
        assert len(body["documents"]) == 5

        encode_calls_after_first = encoder.encode_calls

        # Re-uploading identical content should skip reprocessing and avoid calling encoder.
        dup_response = test_client.post(
            "/documents/upload",
            files={"file": ("handbook_copy.pdf", pdf_bytes, "application/pdf")},
        )
        assert dup_response.status_code == 200
        dup_body = dup_response.json()
        assert dup_body["status"] == "duplicate"
        assert dup_body["uploaded_count"] == 0
        assert dup_body["skipped_duplicates"] == 1
        assert dup_body["documents"][0]["status"] == "duplicate"
        assert encoder.encode_calls == encode_calls_after_first

        list_resp = test_client.get("/documents")
        assert list_resp.status_code == 200
        listed = list_resp.json()
        assert len(listed) == 5
        assert listed[0]["filename"] == "handbook.pdf"
        assert listed[0]["chunk_count"] >= 1

    with session_factory() as db:
        assert len(db.scalars(select(Document)).all()) == 5
        assert len(db.scalars(select(DocumentChunk)).all()) >= 5
        assert len(db.scalars(select(ChunkEmbedding)).all()) >= 5


def test_document_upload_rejects_unsupported_and_empty_files(tmp_path: Path) -> None:
    test_client, _, _, _, _ = _create_rag_test_client(tmp_path)

    with test_client:
        bad_ext = test_client.post(
            "/documents/upload",
            files={"file": ("malware.exe", b"binary", "application/octet-stream")},
        )
        assert bad_ext.status_code == 400
        assert "Only PDF and TXT" in bad_ext.json()["detail"]

        empty_txt = test_client.post(
            "/documents/upload",
            files={"file": ("blank.txt", b"   ", "text/plain")},
        )
        assert empty_txt.status_code == 400


def test_document_deletion_removes_chunks_embeddings_and_file(tmp_path: Path) -> None:
    test_client, session_factory, _, _, _ = _create_rag_test_client(tmp_path)

    with test_client:
        upload_resp = test_client.post(
            "/documents/upload",
            files={"file": ("rules.txt", b"Library books are due in 14 days.", "text/plain")},
        )
        doc_id = upload_resp.json()["documents"][0]["id"]

        with session_factory() as db:
            stored_doc = db.get(Document, doc_id)
            assert stored_doc is not None
            stored_path = Path(stored_doc.file_path)
            assert stored_path.is_file()

        del_resp = test_client.delete(f"/documents/{doc_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert del_resp.json()["deleted_chunks"] >= 1
        assert not stored_path.exists()

        assert test_client.get("/documents").json() == []
        assert test_client.delete(f"/documents/{doc_id}").status_code == 404

    with session_factory() as db:
        assert db.scalars(select(Document)).all() == []
        assert db.scalars(select(DocumentChunk)).all() == []
        assert db.scalars(select(ChunkEmbedding)).all() == []


def test_relevant_question_answering_returns_answer_and_sources(
    tmp_path: Path,
) -> None:
    fake_models = FakeRagAsyncModels(
        reply_text="Students must maintain 75% attendance."
    )
    test_client, _, _, models, created_clients = _create_rag_test_client(
        tmp_path, fake_models=fake_models
    )
    pdf_bytes = _build_pdf_bytes(
        [
            "General campus orientation details.",
            "Attendance policy: Students must maintain 75% attendance.",
        ]
    )

    with test_client:
        test_client.post(
            "/documents/upload",
            files={"file": ("College_Handbook.pdf", pdf_bytes, "application/pdf")},
        )
        resp = test_client.post(
            "/documents/chat",
            json={"question": "What is the minimum attendance percentage?"},
        )

    assert resp.status_code == 200
    assert resp.headers["X-Chat-Provider"] == "gemini"
    data = resp.json()
    assert data["answer"] == "Students must maintain 75% attendance."
    assert data["found"] is True
    assert len(data["sources"]) == 1
    assert data["sources"][0]["filename"] == "College_Handbook.pdf"
    assert data["sources"][0]["page"] == 2
    assert data["sources"][0]["similarity"] >= 0.30

    assert len(models.calls) == 1
    assert models.calls[0]["model"] == DEFAULT_GEMINI_MODEL
    assert models.calls[0]["config"].system_instruction == RAG_SYSTEM_INSTRUCTION
    sent_prompt = models.calls[0]["contents"][0].parts[0].text
    assert "College_Handbook.pdf" in sent_prompt
    assert "Page: 2" in sent_prompt
    assert "75% attendance" in sent_prompt
    assert created_clients[0].closed is True


def test_not_found_question_skips_gemini_and_returns_exact_message(
    tmp_path: Path,
) -> None:
    fake_models = FakeRagAsyncModels(reply_text="Should never be called.")
    test_client, _, _, models, _ = _create_rag_test_client(
        tmp_path, fake_models=fake_models, threshold=0.35
    )

    with test_client:
        test_client.post(
            "/documents/upload",
            files={
                "file": (
                    "handbook.txt",
                    b"Students must maintain 75% attendance.",
                    "text/plain",
                )
            },
        )
        resp = test_client.post(
            "/documents/chat",
            json={"question": "What is the recipe for chocolate cake?"},
        )

    assert resp.status_code == 200
    assert resp.json() == {
        "answer": RAG_NOT_FOUND_MESSAGE,
        "sources": [],
        "found": False,
    }
    assert models.calls == []


def test_rag_embeddings_persist_across_app_restarts(tmp_path: Path) -> None:
    db_file = "persistent_rag.sqlite3"
    client_one, _, _, _, _ = _create_rag_test_client(
        tmp_path,
        fake_models=FakeRagAsyncModels(reply_text="First run"),
        db_filename=db_file,
    )
    with client_one:
        up = client_one.post(
            "/documents/upload",
            files={
                "file": (
                    "attendance.txt",
                    b"Minimum attendance requirement is 75%.",
                    "text/plain",
                )
            },
        )
        assert up.status_code == 201

    client_two, _, _, models_two, _ = _create_rag_test_client(
        tmp_path,
        fake_models=FakeRagAsyncModels(reply_text="Minimum attendance is 75%."),
        db_filename=db_file,
    )
    with client_two:
        docs = client_two.get("/documents").json()
        assert len(docs) == 1
        assert docs[0]["filename"] == "attendance.txt"

        ans = client_two.post(
            "/documents/chat",
            json={"question": "What is the minimum attendance?"},
        )
        assert ans.status_code == 200
        assert ans.json()["found"] is True
        assert ans.json()["sources"][0]["filename"] == "attendance.txt"
        assert len(models_two.calls) == 1


@pytest.mark.parametrize(
    ("error", "api_key", "expected_reason"),
    [
        (None, None, "missing_api_key"),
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
            "secret-rag-key-123",
            "rate_limit",
        ),
        (
            httpx.ConnectError("Network unreachable"),
            "secret-rag-key-456",
            "network_error",
        ),
        (
            errors.APIError(
                500,
                {
                    "error": {
                        "code": 500,
                        "message": "Upstream error",
                        "status": "INTERNAL",
                    }
                },
            ),
            "secret-rag-key-789",
            "provider_error",
        ),
    ],
)
def test_rag_gemini_api_failure_falls_back_without_exposing_key(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    error: Exception | None,
    api_key: str | None,
    expected_reason: str,
) -> None:
    fake_models = FakeRagAsyncModels(error=error)
    test_client, _, _, _, _ = _create_rag_test_client(
        tmp_path,
        fake_models=fake_models,
        api_key=api_key,
    )

    with caplog.at_level("INFO"):
        with test_client:
            test_client.post(
                "/documents/upload",
                files={
                    "file": (
                        "policy.txt",
                        b"Students must maintain 75% attendance.",
                        "text/plain",
                    )
                },
            )
            resp = test_client.post(
                "/documents/chat",
                json={"question": "What is the attendance policy?"},
            )

    assert resp.status_code == 200
    assert resp.headers["X-Chat-Provider"] == "fallback"
    assert resp.headers["X-Fallback-Reason"] == expected_reason
    payload = resp.json()
    assert payload["found"] is True
    assert "75% attendance" in payload["answer"]
    assert payload["sources"][0]["filename"] == "policy.txt"
    if api_key:
        assert api_key not in resp.text
        assert api_key not in caplog.text
