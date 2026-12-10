# Student Management, AI Chat & Document Q&A (RAG) API

A FastAPI application combining SQLite-backed Student Management CRUD APIs, conversational Gemini AI chat with session memory and streaming, and a full Retrieval-Augmented Generation (RAG) Document Q&A system powered by PyMuPDF, Sentence Transformers, SQLite persistence, and Google Gemini.

## Project overview

The application preserves all existing Student Management and AI Chat features while extending the backend and web frontend with Document Question Answering:

- **Student CRUD endpoints** (`/students`)
- **Message persistence endpoints** (`/messages`)
- **Conversational AI chat** (`POST /chat` and `POST /chat/stream`) with SQLite session memory (latest 10 messages) and rule-based fallback
- **Document ingestion & indexing** (`POST /documents/upload`, `GET /documents`, `DELETE /documents/{document_id}`) for PDF and TXT files
- **Document Q&A using RAG** (`POST /documents/chat`) grounded strictly in uploaded document chunks with source filename, page number, and cosine similarity citations
- **Browser web interface** (`/`) supporting both Document Q&A mode and General Chat streaming mode

## RAG architecture

```text
PDF / TXT Upload
   │
   ▼
DocumentService (PyMuPDF / UTF-8 file handling + SHA-256 deduplication)
   │
   ▼
ChunkingService (~500 chars per chunk, ~100 chars overlap, unique chunk IDs)
   │
   ▼
EmbeddingService (sentence-transformers/all-MiniLM-L6-v2, L2-normalized vectors)
   │
   ▼
SQLite Persistence (documents, document_chunks, chunk_embeddings)

User Question ──► EmbeddingService ──► RetrievalService (Cosine Similarity, Top-3, Threshold)
                                              │
                     ┌────────────────────────┴────────────────────────┐
                     │ (no chunks >= threshold)                        │ (matched chunks)
                     ▼                                                 ▼
      "Not found in the uploaded documents."          GeminiService (gemini-2.5-flash + RAG prompt)
                                                                       │
                                                                       ▼
                                                        Grounded Answer + Source Citations
```

## Technology stack

- Python 3.11+
- FastAPI and Uvicorn
- SQLite and SQLAlchemy 2
- Pydantic v2
- PyMuPDF (`pymupdf`) for PDF text extraction
- Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) and NumPy for embeddings and cosine similarity
- Google Gen AI SDK (`google-genai`) with `gemini-2.5-flash`
- `python-dotenv` and `python-multipart`
- Vanilla HTML, CSS, and JavaScript
- Pytest and HTTPX

## Project structure

```text
rag_chatbot/
├── app/
│   ├── routers/
│   │   ├── chat.py
│   │   ├── documents.py
│   │   ├── messages.py
│   │   └── students.py
│   ├── services/
│   │   ├── chat_service.py
│   │   ├── chunking_service.py
│   │   ├── document_service.py
│   │   ├── embedding_service.py
│   │   ├── fallback_service.py
│   │   ├── gemini_service.py
│   │   ├── rag_service.py
│   │   └── retrieval_service.py
│   ├── static/
│   │   ├── index.html
│   │   ├── script.js
│   │   └── style.css
│   ├── __main__.py
│   ├── config.py
│   ├── database.py
│   ├── main.py
│   ├── models.py
│   └── schemas.py
├── documents/              # Created automatically on document upload (gitignored)
├── tests/
│   ├── conftest.py
│   ├── test_chat.py
│   ├── test_messages.py
│   ├── test_rag.py
│   └── test_students.py
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation instructions

Install Python 3.11 or newer and [uv](https://docs.astral.sh/uv/). From the `rag_chatbot` directory, install runtime and development dependencies:

```powershell
uv sync --all-groups
```

If you prefer `pip` with a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Environment variables

Copy `.env.example` to `.env` (never commit `.env` to version control):

```env
GEMINI_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
DOCUMENTS_DIR=documents
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
RAG_CHUNK_SIZE=500
RAG_CHUNK_OVERLAP=100
RAG_TOP_K=3
RAG_SIMILARITY_THRESHOLD=0.30
MAX_UPLOAD_FILES=10
```

- `GEMINI_API_KEY`: Google Gemini API key from [Google AI Studio](https://aistudio.google.com/). Leave empty to test fallback behavior.
- `GEMINI_MODEL`: Gemini model identifier (defaults to `gemini-2.5-flash`).
- `DOCUMENTS_DIR`: Directory where uploaded PDF and TXT files are stored (defaults to `documents`).
- `EMBEDDING_MODEL`: Sentence Transformers model name (defaults to `sentence-transformers/all-MiniLM-L6-v2`).
- `RAG_CHUNK_SIZE`: Target character length per text chunk (defaults to `500`).
- `RAG_CHUNK_OVERLAP`: Overlapping characters shared between consecutive chunks (defaults to `100`).
- `RAG_TOP_K`: Maximum number of matching chunks retrieved per question (defaults to `3`).
- `RAG_SIMILARITY_THRESHOLD`: Minimum cosine similarity score (`0.0` to `1.0`) required to consider a chunk relevant (defaults to `0.30`).
- `MAX_UPLOAD_FILES`: Maximum files accepted in a single upload request (defaults to `10`).

## How to run the application

Start the FastAPI development server with auto-reload:

```powershell
uv run uvicorn app.main:app --reload
```

Or run the package entry point directly:

```powershell
uv run python -m app
```

Then open:

- Web Chat & Document Q&A UI: <http://127.0.0.1:8000/>
- Swagger UI: <http://127.0.0.1:8000/docs>
- ReDoc: <http://127.0.0.1:8000/redoc>
- Health check: <http://127.0.0.1:8000/health>

## How to upload documents

### Using the web interface

1. Open <http://127.0.0.1:8000/>.
2. In the **Knowledge Base** panel on the left, click **Select PDF or TXT files** and choose up to 10 `.pdf` or `.txt` files.
3. Click **Upload & Index** to extract text, split into chunks, generate embeddings, and store them in SQLite.
4. Uploaded files appear in the **Indexed Documents** list with page/chunk counts and a **Delete** button.

### Using `curl`

```powershell
curl.exe -X POST "http://127.0.0.1:8000/documents/upload" -F "files=@College_Handbook.pdf" -F "files=@hostel_rules.txt"
```

Duplicate files (detected by SHA-256 content hash) are skipped automatically without reprocessing.

## API endpoint documentation

### Document & RAG endpoints

| Method | Path | Purpose | Success status |
| --- | --- | --- | --- |
| POST | `/documents/upload` | Upload PDF/TXT files (`files` or `file`), extract, chunk, embed, and index | 201 (or 200 if all duplicates) |
| GET | `/documents` | List uploaded documents with filename, type, page count, and chunk count | 200 |
| DELETE | `/documents/{document_id}` | Delete a document, its chunks, embeddings, and stored file | 200 |
| POST | `/documents/chat` | Ask a question over uploaded documents via RAG | 200 |

### Existing Student, Message & General Chat endpoints

| Method | Path | Purpose | Success status |
| --- | --- | --- | --- |
| GET | `/` | Serve the web chat & Document Q&A interface | 200 |
| POST | `/chat` | Send a general chat message and receive JSON | 200 |
| POST | `/chat/stream` | Stream a general assistant reply progressively | 200 |
| POST | `/students` | Create a student | 201 |
| GET | `/students` | List students | 200 |
| GET | `/students/{student_id}` | Get a student | 200 |
| PUT | `/students/{student_id}` | Replace a student's details | 200 |
| DELETE | `/students/{student_id}` | Delete a student | 204 |
| POST | `/messages` | Store a chat message manually | 201 |
| GET | `/messages` | List stored messages | 200 |
| GET | `/messages/{message_id}` | Get a message | 200 |
| DELETE | `/messages/{message_id}` | Delete a message | 204 |
| GET | `/health` | Check API health | 200 |

## Example questions and responses

### Relevant question answered from documents

Request:

```http
POST /documents/chat
Content-Type: application/json
```

```json
{
  "question": "What is the minimum attendance percentage?"
}
```

Response (`200 OK`):

```json
{
  "answer": "Students must maintain 75% attendance.",
  "sources": [
    {
      "filename": "College_Handbook.pdf",
      "page": 12,
      "similarity": 0.84
    }
  ],
  "found": true
}
```

### Question not found in uploaded documents

Request:

```http
POST /documents/chat
Content-Type: application/json
```

```json
{
  "question": "What is the recipe for chocolate cake?"
}
```

Response (`200 OK`):

```json
{
  "answer": "Not found in the uploaded documents.",
  "sources": [],
  "found": false
}
```

## How source citations work

1. Each extracted PDF page retains its 1-indexed `page_number` (`None` for plain `.txt` files), and every `DocumentChunk` stores its source `filename` and `page_number` in SQLite.
2. When `RetrievalService` selects up to the top 3 matching chunks above `RAG_SIMILARITY_THRESHOLD`, their filename, page number, and cosine similarity score are attached to the Gemini prompt and returned in `sources`.
3. Duplicate `(filename, page)` entries are merged by keeping the highest similarity score, and multiple sources are returned whenever multiple pages or documents contribute to an answer.
4. The frontend renders every source chip directly below the assistant's answer bubble.

## How the not-found mechanism works

1. **Threshold gate**: After embedding the user question with `sentence-transformers/all-MiniLM-L6-v2`, `RetrievalService` compares it against all persisted chunk embeddings. If no chunk achieves `similarity >= RAG_SIMILARITY_THRESHOLD`, Gemini is **not** called and the API immediately returns `"Not found in the uploaded documents."` with `sources: []` and `found: false`.
2. **LLM grounding gate**: Even when chunks exceed the threshold, Gemini receives a strict RAG system instruction forbidding external knowledge and instructing it to reply exactly with `"Not found in the uploaded documents."` if the context lacks the answer. When Gemini returns that sentinel response, `found` is set to `false` and `sources` is cleared to `[]`.
3. **Graceful API error fallback**: If Gemini is unavailable (missing API key, quota limit, or network error), the API logs the failure without exposing secrets, returns an extractive excerpt strictly from the retrieved document chunks, and sets `X-Chat-Provider: fallback` and `X-Fallback-Reason` headers.

## Running tests

All unit and integration tests use isolated temporary SQLite databases and mocked Gemini clients so no real API quota is consumed:

```powershell
uv run pytest -v
```
