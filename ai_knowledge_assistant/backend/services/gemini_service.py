"""Google Gemini LLM service for grounded RAG question answering."""

from __future__ import annotations

from typing import Any
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from backend.config import settings


class GeminiConfigurationError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing or invalidly configured."""


class GeminiQuotaError(RuntimeError):
    """Raised when Gemini API rate limits or quota limits are exceeded."""


class GeminiAPIError(RuntimeError):
    """Raised when Gemini API fails to generate a response."""


INSUFFICIENT_CONTEXT_MESSAGE = (
    "I could not find sufficient relevant information in the uploaded knowledge base "
    "documents to answer that question. Please upload a relevant PDF or TXT document "
    "in Document Management and ask again."
)


class GeminiService:
    """Wraps google-genai SDK calls with grounded prompting and graceful error handling."""

    def __init__(self, api_key: str | None = None, model_name: str | None = None) -> None:
        self.api_key = (api_key if api_key is not None else settings.GEMINI_API_KEY).strip()
        self.model_name = (model_name or settings.GEMINI_MODEL).strip()

    def is_configured(self) -> bool:
        """Return True if a non-placeholder Gemini API key is configured."""
        return bool(self.api_key) and self.api_key != "your_gemini_api_key"

    def _build_prompt(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        conversation_history: list[dict[str, str]],
    ) -> str:
        context_blocks: list[str] = []
        for idx, chunk in enumerate(retrieved_chunks, start=1):
            doc = chunk.get("document", "unknown")
            page = chunk.get("page")
            page_str = f"Page {page}" if page is not None else "Page N/A"
            text = chunk.get("text", "")
            context_blocks.append(f"[{idx}] ({doc}, {page_str}):\n{text}")

        history_lines: list[str] = []
        for msg in conversation_history[-6:]:
            role_label = "User" if msg.get("role") == "user" else "Assistant"
            history_lines.append(f"{role_label}: {msg.get('content', '')}")

        history_section = "\n".join(history_lines) if history_lines else "None"
        context_section = "\n\n".join(context_blocks)

        return (
            f"Recent Conversation:\n{history_section}\n\n"
            f"Retrieved Knowledge Base Context:\n{context_section}\n\n"
            f"User Question:\n{question}"
        )

    def generate_grounded_answer(
        self,
        question: str,
        retrieved_chunks: list[dict[str, Any]],
        conversation_history: list[dict[str, str]] | None = None,
    ) -> tuple[str, bool]:
        """Generate a Gemini answer strictly grounded in retrieved chunks.

        Returns:
            (answer_text, grounded_flag)
        """
        if not retrieved_chunks:
            return INSUFFICIENT_CONTEXT_MESSAGE, False

        if not self.is_configured():
            raise GeminiConfigurationError(
                "GEMINI_API_KEY is not configured. Set a valid key in your .env file."
            )

        system_instruction = (
            "You are a helpful AI Knowledge Assistant. Answer the user's question using ONLY "
            "the provided Retrieved Knowledge Base Context. If the provided context does not "
            "contain enough information to answer the question, explicitly state that the "
            "knowledge base does not contain sufficient information. Do not invent facts or "
            "cite documents that are not present in the context."
        )

        prompt = self._build_prompt(
            question=question,
            retrieved_chunks=retrieved_chunks,
            conversation_history=conversation_history or [],
        )

        try:
            client = genai.Client(api_key=self.api_key)
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.2,
                ),
            )
            answer_text = (response.text or "").strip()
            if not answer_text:
                raise GeminiAPIError("Gemini returned an empty response.")
            return answer_text, True

        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            err_msg = str(exc)
            if status_code == 429 or "quota" in err_msg.lower() or "resource_exhausted" in err_msg.lower():
                raise GeminiQuotaError(
                    "Gemini API quota or rate limit exceeded. Please wait and try again."
                ) from exc
            if status_code in (401, 403) or "api key" in err_msg.lower():
                raise GeminiConfigurationError(
                    "Gemini API key was rejected. Verify GEMINI_API_KEY in your .env file."
                ) from exc
            raise GeminiAPIError(f"Gemini API request failed: {err_msg}") from exc

        except (GeminiConfigurationError, GeminiQuotaError, GeminiAPIError):
            raise
        except Exception as exc:
            raise GeminiAPIError(f"Unexpected error calling Gemini API: {exc}") from exc


gemini_service = GeminiService()
