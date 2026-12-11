"""FastAPI application entry point for AI Knowledge Assistant & Smart Text Classifier."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from backend.config import PROJECT_ROOT, settings
from backend.database import get_db, init_db
from backend.models.database_models import DocumentRecord
from backend.models.schemas import HealthResponse, ModelEvaluationSummary
from backend.routers import chat, documents, history, prediction
from backend.services.classification_service import classification_service
from backend.services.gemini_service import gemini_service


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize persistent SQLite tables on application startup."""
    init_db()
    settings.DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    settings.VECTOR_STORE_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Integrated AI Knowledge Assistant (Google Gemini + FAISS RAG) "
        "and ML Smart Text Classifier (TF-IDF + Scikit-learn) backed by SQLite."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS + ["null"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(prediction.router)
app.include_router(history.router)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify API, SQLite database, ML model artifact, and Gemini configuration."""
    db_status = "connected"
    doc_count = 0
    try:
        db.execute(text("SELECT 1"))
        doc_count = (
            db.execute(
                select(func.count()).select_from(DocumentRecord).where(DocumentRecord.status == "indexed")
            ).scalar()
            or 0
        )
    except Exception:
        db_status = "error"

    return HealthResponse(
        status="ok" if db_status == "connected" else "degraded",
        database=db_status,
        model_loaded=classification_service.is_model_available(),
        gemini_configured=gemini_service.is_configured(),
        indexed_documents=int(doc_count),
    )


@app.get("/model/evaluation", response_model=ModelEvaluationSummary, tags=["ML Text Classification"])
def get_model_evaluation() -> ModelEvaluationSummary:
    """Return real held-out test metrics and model comparison from evaluation_results.json."""
    summary = classification_service.get_evaluation_summary()
    return ModelEvaluationSummary(**summary)


@app.get("/", include_in_schema=False)
def root():
    """Redirect root to Swagger docs if frontend static dir is absent, or serve info."""
    frontend_dir = PROJECT_ROOT / "frontend"
    if frontend_dir.exists():
        return RedirectResponse(url="/ui/")
    return RedirectResponse(url="/docs")


frontend_path: Path = PROJECT_ROOT / "frontend"
if frontend_path.exists():
    app.mount("/ui", StaticFiles(directory=str(frontend_path), html=True), name="frontend")
