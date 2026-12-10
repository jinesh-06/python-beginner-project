"""Google Gemini LLM integration using the official google-genai SDK."""

from collections.abc import AsyncIterator, Callable, Sequence
import inspect
from typing import Any

from google import genai
from google.genai import errors, types
import httpx

try:
    import httpx2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional internal dependency of google-genai
    httpx2 = None

from app.config import (
    RAG_SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION,
    Settings,
    get_settings,
)
from app.models import Message
from app.services.retrieval_service import RetrievedChunk


class GeminiServiceError(Exception):
    """Base exception for Gemini provider failures."""

    reason_code = "provider_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)


class GeminiMissingApiKeyError(GeminiServiceError):
    """Raised when GEMINI_API_KEY is not configured."""

    reason_code = "missing_api_key"


class GeminiQuotaError(GeminiServiceError):
    """Raised when Gemini rejects a request due to quota or rate limits."""

    reason_code = "rate_limit"


class GeminiNetworkError(GeminiServiceError):
    """Raised when a network or transport error occurs calling Gemini."""

    reason_code = "network_error"


class GeminiProviderError(GeminiServiceError):
    """Raised for other upstream Gemini API errors."""

    reason_code = "provider_error"


ClientFactory = Callable[[str], Any]
SettingsProvider = Callable[[], Settings]


def _default_client_factory(api_key: str) -> genai.Client:
    """Create a Google Gen AI client using the configured API key."""
    return genai.Client(api_key=api_key)


def _is_network_error(exc: Exception) -> bool:
    """Return True if the exception represents a transport or connectivity error."""
    network_types: list[type[BaseException]] = [
        httpx.RequestError,
        ConnectionError,
        TimeoutError,
        OSError,
    ]
    if httpx2 is not None and hasattr(httpx2, "RequestError"):
        network_types.append(httpx2.RequestError)
    return isinstance(exc, tuple(network_types))


def _classify_gemini_error(exc: Exception) -> GeminiServiceError:
    """Map SDK and transport exceptions to explicit GeminiServiceError subclasses."""
    if isinstance(exc, GeminiServiceError):
        return exc

    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        status_text = str(getattr(exc, "status", "") or "").upper()
        detail = str(getattr(exc, "message", "") or "").lower()
        if (
            code == 429
            or status_text in {"RESOURCE_EXHAUSTED", "TOO_MANY_REQUESTS"}
            or "quota" in detail
            or "rate limit" in detail
        ):
            return GeminiQuotaError("Gemini API quota or rate limit exceeded.")
        return GeminiProviderError(
            f"Gemini API returned an error (status={code or 'unknown'})."
        )

    if _is_network_error(exc):
        return GeminiNetworkError("Network failure while connecting to Gemini.")

    return GeminiProviderError("Unexpected error while communicating with Gemini.")


async def _close_client(client: Any) -> None:
    """Close the Gen AI async or sync client safely without breaking mocks."""
    aio = getattr(client, "aio", None)
    aclose = getattr(aio, "aclose", None) if aio is not None else None
    if callable(aclose):
        result = aclose()
        if inspect.isawaitable(result):
            await result
        return

    close = getattr(client, "close", None)
    if callable(close):
        close()


class GeminiService:
    """Wrapper around google-genai for single-turn and streaming responses."""

    def __init__(
        self,
        settings_provider: SettingsProvider = get_settings,
        client_factory: ClientFactory = _default_client_factory,
        system_instruction: str = SYSTEM_INSTRUCTION,
    ) -> None:
        self.settings_provider = settings_provider
        self.client_factory = client_factory
        self.system_instruction = system_instruction

    def build_contents(
        self,
        history: Sequence[Message],
        user_message: str,
    ) -> list[types.Content]:
        """Convert chronological SQLite messages and the new prompt into Gemini Content items."""
        contents: list[types.Content] = []
        for item in history:
            stored_role = (item.role or item.sender or "").strip().lower()
            gemini_role = "model" if stored_role == "assistant" else "user"
            contents.append(
                types.Content(
                    role=gemini_role,
                    parts=[types.Part.from_text(text=item.message)],
                )
            )

        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_message)],
            )
        )
        return contents

    def _build_config(
        self, system_instruction: str | None = None
    ) -> types.GenerateContentConfig:
        """Build Gemini generation configuration with the selected system instruction."""
        return types.GenerateContentConfig(
            system_instruction=system_instruction or self.system_instruction,
        )

    def build_rag_contents(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> list[types.Content]:
        """Format retrieved document chunks, metadata, and question for Gemini RAG."""
        context_blocks: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            page_label = str(chunk.page_number) if chunk.page_number is not None else "N/A"
            context_blocks.append(
                f"[Source {idx} | Filename: {chunk.filename} | Page: {page_label} "
                f"| Similarity: {chunk.similarity:.4f}]\n{chunk.content}"
            )

        joined_context = "\n\n---\n\n".join(context_blocks)
        prompt = (
            "Use ONLY the document context below to answer the user's question.\n\n"
            f"Document Context:\n{joined_context}\n\n"
            f"User Question: {question}"
        )
        return [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=prompt)],
            )
        ]

    async def generate_rag_answer(
        self,
        question: str,
        chunks: Sequence[RetrievedChunk],
    ) -> str:
        """Generate a document-grounded answer from Gemini using retrieved chunks."""
        settings = self._require_settings()
        contents = self.build_rag_contents(question, chunks)
        config = self._build_config(system_instruction=RAG_SYSTEM_INSTRUCTION)
        client = self.client_factory(settings.gemini_api_key)

        try:
            response = await client.aio.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        finally:
            await _close_client(client)

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise GeminiProviderError("Gemini returned an empty response.")
        return text

    def _require_settings(self) -> Settings:
        """Load settings and ensure GEMINI_API_KEY is present before creating a client."""
        settings = self.settings_provider()
        if not settings.gemini_api_key:
            raise GeminiMissingApiKeyError("GEMINI_API_KEY is not configured.")
        return settings

    async def generate_reply(
        self,
        history: Sequence[Message],
        user_message: str,
    ) -> str:
        """Generate a complete assistant reply from Gemini."""
        settings = self._require_settings()
        contents = self.build_contents(history, user_message)
        config = self._build_config()
        client = self.client_factory(settings.gemini_api_key)

        try:
            response = await client.aio.models.generate_content(
                model=settings.gemini_model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        finally:
            await _close_client(client)

        text = (getattr(response, "text", None) or "").strip()
        if not text:
            raise GeminiProviderError("Gemini returned an empty response.")
        return text

    async def stream_reply(
        self,
        history: Sequence[Message],
        user_message: str,
    ) -> AsyncIterator[str]:
        """Yield text chunks directly from Gemini's async streaming API."""
        settings = self._require_settings()
        contents = self.build_contents(history, user_message)
        config = self._build_config()
        client = self.client_factory(settings.gemini_api_key)
        emitted_text = False

        try:
            stream = client.aio.models.generate_content_stream(
                model=settings.gemini_model,
                contents=contents,
                config=config,
            )
            if inspect.isawaitable(stream):
                stream = await stream

            async for chunk in stream:
                text = getattr(chunk, "text", None)
                if text:
                    emitted_text = True
                    yield text

            if not emitted_text:
                raise GeminiProviderError("Gemini stream produced no text.")
        except Exception as exc:
            raise _classify_gemini_error(exc) from exc
        finally:
            await _close_client(client)
