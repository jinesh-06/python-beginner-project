"""Document ingestion, validation, storage, and text extraction service."""

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Literal

import pymupdf

SUPPORTED_EXTENSIONS: dict[str, Literal["pdf", "txt"]] = {
    ".pdf": "pdf",
    ".txt": "txt",
}


class DocumentProcessingError(Exception):
    """Raised when an uploaded file is unsupported, empty, or unreadable."""


@dataclass(frozen=True)
class ExtractedPage:
    """Text extracted from a single PDF page or a plain-text document."""

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    """Normalized text extraction result for an uploaded document."""

    filename: str
    file_type: Literal["pdf", "txt"]
    pages: list[ExtractedPage]
    page_count: int | None


def _sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters while keeping readability."""
    base_name = Path(filename or "document").name.strip()
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base_name)
    cleaned = cleaned.strip("._") or "document"
    return cleaned[:180]


def _normalize_text(raw_text: str) -> str:
    """Normalize line endings and collapse excessive blank lines without losing text."""
    normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


class DocumentService:
    """Handles PDF/TXT validation, text extraction, and file storage."""

    def validate_extension(self, filename: str) -> Literal["pdf", "txt"]:
        """Return 'pdf' or 'txt' for supported extensions, else raise DocumentProcessingError."""
        clean_name = Path(filename or "").name.strip()
        if not clean_name:
            raise DocumentProcessingError("Uploaded file must have a valid filename.")
        suffix = Path(clean_name).suffix.lower()
        file_type = SUPPORTED_EXTENSIONS.get(suffix)
        if file_type is None:
            raise DocumentProcessingError(
                f"Unsupported file format for '{clean_name}'. Only PDF and TXT files are supported."
            )
        return file_type

    def compute_hash(self, content: bytes) -> str:
        """Compute a deterministic SHA-256 hash of raw file bytes."""
        return hashlib.sha256(content).hexdigest()

    def extract_pdf_pages(self, filename: str, content: bytes) -> ExtractedDocument:
        """Extract non-empty text page by page from a PDF using PyMuPDF."""
        if not content:
            raise DocumentProcessingError(f"Document '{filename}' is empty.")

        try:
            pdf_doc = pymupdf.open(stream=content, filetype="pdf")
        except Exception as exc:
            raise DocumentProcessingError(
                f"Document '{filename}' is unreadable or not a valid PDF."
            ) from exc

        pages: list[ExtractedPage] = []
        try:
            total_pages = len(pdf_doc)
            if total_pages == 0:
                raise DocumentProcessingError(
                    f"PDF document '{filename}' contains no pages."
                )

            for page_idx in range(total_pages):
                page = pdf_doc.load_page(page_idx)
                raw_text = page.get_text("text") or ""
                cleaned = _normalize_text(raw_text)
                if cleaned:
                    pages.append(ExtractedPage(page_number=page_idx + 1, text=cleaned))
        except DocumentProcessingError:
            raise
        except Exception as exc:
            raise DocumentProcessingError(
                f"Failed to extract text from PDF '{filename}'."
            ) from exc
        finally:
            pdf_doc.close()

        if not pages:
            raise DocumentProcessingError(
                f"Document '{filename}' contains no extractable text."
            )

        return ExtractedDocument(
            filename=Path(filename).name,
            file_type="pdf",
            pages=pages,
            page_count=total_pages,
        )

    def extract_txt_content(self, filename: str, content: bytes) -> ExtractedDocument:
        """Decode and validate UTF-8 plain text content."""
        if not content:
            raise DocumentProcessingError(f"Document '{filename}' is empty.")

        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(
                f"Document '{filename}' is not valid UTF-8 text."
            ) from exc

        cleaned = _normalize_text(decoded)
        if not cleaned:
            raise DocumentProcessingError(
                f"Document '{filename}' contains no readable text."
            )

        return ExtractedDocument(
            filename=Path(filename).name,
            file_type="txt",
            pages=[ExtractedPage(page_number=None, text=cleaned)],
            page_count=None,
        )

    def extract_text(self, filename: str, content: bytes) -> ExtractedDocument:
        """Validate extension and extract text from PDF or TXT bytes."""
        file_type = self.validate_extension(filename)
        if file_type == "pdf":
            return self.extract_pdf_pages(filename, content)
        return self.extract_txt_content(filename, content)

    def extract_txt_file(self, file_path: Path) -> ExtractedDocument:
        """Read and extract text from a TXT file on disk using Python file handling."""
        try:
            with open(file_path, "r", encoding="utf-8-sig") as handle:
                raw_text = handle.read()
        except UnicodeDecodeError as exc:
            raise DocumentProcessingError(
                f"Document '{file_path.name}' is not valid UTF-8 text."
            ) from exc
        except OSError as exc:
            raise DocumentProcessingError(
                f"Could not read document '{file_path.name}'."
            ) from exc

        cleaned = _normalize_text(raw_text)
        if not cleaned:
            raise DocumentProcessingError(
                f"Document '{file_path.name}' contains no readable text."
            )

        return ExtractedDocument(
            filename=file_path.name,
            file_type="txt",
            pages=[ExtractedPage(page_number=None, text=cleaned)],
            page_count=None,
        )

    def save_uploaded_file(
        self,
        documents_dir: Path,
        filename: str,
        file_hash: str,
        content: bytes,
    ) -> tuple[str, Path]:
        """Persist uploaded bytes inside documents_dir without path traversal or collisions."""
        documents_dir.mkdir(parents=True, exist_ok=True)
        safe_name = _sanitize_filename(filename)
        stored_filename = f"{file_hash[:12]}_{safe_name}"
        target_path = documents_dir / stored_filename
        target_path.write_bytes(content)
        return stored_filename, target_path

    def delete_stored_file(self, file_path: str | Path) -> None:
        """Delete a stored document file from disk if it still exists."""
        path = Path(file_path)
        if path.is_file():
            path.unlink()
