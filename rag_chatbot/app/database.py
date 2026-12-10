"""Database engine, session factory, and FastAPI session dependency."""

from collections.abc import Generator
from pathlib import Path

from sqlalchemy import URL, create_engine, event, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker


class Base(DeclarativeBase):
    """Base class for SQLAlchemy models."""


DATABASE_PATH = Path(__file__).resolve().parent.parent / "student_management.db"
DATABASE_URL = URL.create("sqlite", database=str(DATABASE_PATH))

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
)


@event.listens_for(Engine, "connect")
def _set_sqlite_pragma(dbapi_connection: object, _connection_record: object) -> None:
    """Enable SQLite foreign key enforcement so cascade deletes apply consistently."""
    cursor_fn = getattr(dbapi_connection, "cursor", None)
    if callable(cursor_fn):
        cursor = cursor_fn()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


def ensure_schema(database_engine: Engine) -> None:
    """Create missing tables and add new message columns to existing SQLite databases."""
    Base.metadata.create_all(bind=database_engine)

    inspector = inspect(database_engine)
    if not inspector.has_table("messages"):
        return

    existing_columns = {col["name"] for col in inspector.get_columns("messages")}
    with database_engine.begin() as connection:
        if "session_id" not in existing_columns:
            connection.execute(
                text("ALTER TABLE messages ADD COLUMN session_id VARCHAR(100)")
            )
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_messages_session_id ON messages (session_id)"
                )
            )
        if "role" not in existing_columns:
            connection.execute(text("ALTER TABLE messages ADD COLUMN role VARCHAR(20)"))


def get_db() -> Generator[Session, None, None]:
    """Provide one database session per request and always close it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
