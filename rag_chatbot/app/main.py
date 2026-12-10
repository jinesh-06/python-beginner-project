"""FastAPI application setup."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.engine import Engine

from app.database import engine, ensure_schema
from app.routers import chat, documents, messages, students

STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(database_engine: Engine = engine) -> FastAPI:
    """Create the API and initialize tables for the provided database."""

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        ensure_schema(database_engine)
        yield

    app = FastAPI(
        title="Student Management API",
        description="A beginner-friendly API for students, chat messages, and Gemini AI chat.",
        version="1.0.0",
        lifespan=lifespan,
    )
    app.include_router(students.router)
    app.include_router(messages.router)
    app.include_router(chat.router)
    app.include_router(documents.router)

    if STATIC_DIR.is_dir():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

        @app.get("/", include_in_schema=False)
        def serve_chat_ui() -> FileResponse:
            """Serve the browser-based chat interface."""
            return FileResponse(STATIC_DIR / "index.html")

    @app.get("/health", tags=["health"])
    def health_check() -> dict[str, str]:
        """Report that the API process is running."""
        return {"status": "healthy"}

    return app


app = create_app()
