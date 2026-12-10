"""Rule-based fallback chatbot service used when Gemini is unavailable."""

import asyncio
from collections.abc import AsyncIterator, Sequence
import re

from app.models import Message


class FallbackService:
    """Deterministic, beginner-friendly rule-based responder."""

    def generate_reply(
        self,
        user_message: str,
        history: Sequence[Message] | None = None,
    ) -> str:
        """Generate a helpful rule-based reply for common programming and API questions."""
        normalized = user_message.strip().lower()
        tokens = set(re.findall(r"[a-z0-9_]+", normalized))

        if not normalized:
            return "Please enter a message so I can help you."

        if tokens & {"hi", "hello", "hey"} or normalized.startswith("good "):
            return (
                "Hello! I am running in rule-based fallback mode right now. "
                "You can ask me about the Student Management API (`/students`, `/messages`), "
                "Python basics, FastAPI, Pydantic, or SQLite."
            )

        if "inheritance" in tokens or "oop" in tokens:
            return (
                "Inheritance is an object-oriented programming (OOP) concept where a child class "
                "reuses attributes and methods from a parent class.\n\n"
                "Example in Python:\n"
                "class Person:\n"
                "    def __init__(self, name: str) -> None:\n"
                "        self.name = name\n\n"
                "class Student(Person):\n"
                "    def __init__(self, name: str, department: str) -> None:\n"
                "        super().__init__(name)\n"
                "        self.department = department"
            )

        if "fastapi" in tokens or "swagger" in tokens or "docs" in tokens:
            return (
                "FastAPI is a modern Python web framework for building REST APIs. "
                "It uses Python type hints and Pydantic models to validate requests and responses "
                "automatically, and generates interactive Swagger docs at `/docs`."
            )

        if "pydantic" in tokens:
            return (
                "Pydantic validates and parses incoming JSON request bodies into Python objects. "
                "In this project, schemas like `StudentCreate` and `ChatRequest` live in `app/schemas.py`."
            )

        if "sqlite" in tokens or "sqlalchemy" in tokens or "database" in tokens or "db" in tokens:
            return (
                "This app uses SQLite with SQLAlchemy 2 ORM models in `app/models.py`. "
                "The `students` table stores student records, and the `messages` table stores "
                "conversation history per `session_id`."
            )

        if "student" in tokens or "students" in tokens or "crud" in tokens:
            return (
                "You can manage student records using the `/students` endpoints:\n"
                "- `POST /students` to create a student (`name`, `email`, `department`)\n"
                "- `GET /students` to list all students\n"
                "- `GET /students/{id}` to fetch one student\n"
                "- `PUT /students/{id}` to update a student\n"
                "- `DELETE /students/{id}` to delete a student"
            )

        if "memory" in tokens or "history" in tokens or "session" in tokens:
            history_count = len(history) if history else 0
            return (
                f"Conversation memory is saved in SQLite per `session_id` (this session currently "
                f"has {history_count} prior message(s) loaded in context, up to the latest 10)."
            )

        if "python" in tokens:
            return (
                "Python is a readable, beginner-friendly programming language widely used for web APIs, "
                "automation, and AI apps. Ask about a specific concept like inheritance, lists, "
                "functions, or FastAPI routes!"
            )

        if "help" in tokens or "what can you do" in normalized:
            return (
                "I am currently using the rule-based fallback assistant. I can answer basic questions about "
                "the `/students` CRUD API, `/messages`, FastAPI, Pydantic, SQLite/SQLAlchemy, and Python OOP. "
                "Configure `GEMINI_API_KEY` in `.env` to enable full Gemini AI responses."
            )

        if tokens & {"thanks", "thank", "bye", "goodbye"}:
            return "You're welcome! Let me know anytime if you have more questions about Python or this API."

        if history and tokens & {"more", "example", "explain", "elaborate"}:
            last_user = next(
                (msg.message for msg in reversed(history) if (msg.role or msg.sender) == "user"),
                None,
            )
            if last_user:
                return (
                    f"In fallback mode I have limited follow-up depth for your earlier question "
                    f"({last_user!r}). Try asking specifically about Python inheritance, FastAPI, "
                    "Pydantic, SQLite, or the `/students` endpoints."
                )

        return (
            "I am currently replying in rule-based fallback mode because Gemini is unavailable. "
            "I can still help with questions about `/students`, FastAPI, Pydantic, SQLite, and Python basics. "
            "To enable full AI answers, set a valid `GEMINI_API_KEY` in `.env`."
        )

    async def stream_reply(
        self,
        user_message: str,
        history: Sequence[Message] | None = None,
    ) -> AsyncIterator[str]:
        """Yield the rule-based fallback response in progressive chunks."""
        reply = self.generate_reply(user_message, history=history)
        chunk_size = 24
        for start in range(0, len(reply), chunk_size):
            yield reply[start : start + chunk_size]
            await asyncio.sleep(0)
