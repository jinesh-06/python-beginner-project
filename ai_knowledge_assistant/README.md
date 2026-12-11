# AI Knowledge Assistant & Smart Text Classifier

An end-to-end, production-structured AI/ML web application built with **FastAPI**, **Google Gemini**, **FAISS + Sentence Transformers (RAG)**, **Scikit-learn (TF-IDF Text Classification)**, **SQLite + SQLAlchemy**, and a responsive **HTML/CSS/JavaScript** dashboard.

---

## Project Overview

This application combines two core AI/ML workflows behind one unified FastAPI backend and browser dashboard:

1. **AI Knowledge Assistant (RAG + Google Gemini)**:
   - Upload PDF or TXT documents to build a persistent FAISS vector knowledge base.
   - Ask questions in the browser chat UI.
   - Retrieve the most relevant document chunks via cosine similarity (`all-MiniLM-L6-v2` embeddings).
   - Generate grounded answers using Google Gemini (`google-genai` SDK) with explicit document and page citations.
   - If no relevant document context is found, the assistant clearly informs the user instead of fabricating answers or citations.
   - Persist all chat sessions and messages in SQLite across backend restarts.

2. **Smart Text Classifier (Scikit-learn Binary ML)**:
   - Classifies input text into **`Normal`** or **`Abuse / Offensive`**.
   - Trained on the public **Davidson et al. (2017) Hate Speech and Offensive Language Dataset** (24,781 samples).
   - Uses TF-IDF feature extraction (`TfidfVectorizer`) inside a leak-free Scikit-learn `Pipeline`.
   - Compares **Logistic Regression**, **Linear SVM (Calibrated)**, and **Multinomial Naive Bayes** using 5-fold stratified cross-validation, selects the best model by Macro-F1, and evaluates once on a held-out 20% test split.
   - Saves the trained pipeline (`trained_model.joblib`) and metrics (`evaluation_results.json`), exposes `POST /predict` and `GET /predictions`, and stores prediction history in SQLite.

---

## Architecture

```text
┌──────────────────────┐        HTTP / JSON         ┌───────────────────────────────────────┐
│   Browser Dashboard  │ ◄────────────────────────► │            FastAPI Backend            │
│  HTML5 / CSS3 / JS   │                            │  /docs  /health  /chat  /predict      │
└──────────────────────┘                            │  /documents/upload  /history          │
                                                    └─────────┬──────────────────┬──────────┘
                                                              │                  │
                              ┌───────────────────────────────┘                  └──────────────────────┐
                              ▼                                                                         ▼
         ┌─────────────────────────────────────────┐                               ┌─────────────────────────────────┐
         │       RAG + Gemini Service              │                               │   ML Classification Service     │
         │  PDF/TXT ─► Chunking ─► MiniLM-L6-v2    │                               │  TF-IDF + Calibrated LinearSVC  │
         │  FAISS IndexFlatIP (Cosine Similarity)  │                               │  trained_model.joblib           │
         │  Grounded Prompt ─► Google Gemini API   │                               │  Calibrated predict_proba       │
         └────────────────────┬────────────────────┘                               └────────────────┬────────────────┘
                              │                                                                     │
                              └──────────────────────────────┬──────────────────────────────────────┘
                                                             ▼
                                              ┌─────────────────────────────┐
                                              │     SQLite (app.db)         │
                                              │  chat_sessions              │
                                              │  chat_messages              │
                                              │  documents                  │
                                              │  predictions                │
                                              └─────────────────────────────┘
```

---

## Technology Stack

- **Frontend**: HTML5, CSS3, Vanilla JavaScript (Responsive AI SaaS Dashboard)
- **Backend**: Python, FastAPI, Uvicorn, Pydantic v2, SQLAlchemy 2.x
- **Generative AI**: Google Gemini API (`google-genai` SDK)
- **RAG & Embeddings**: `sentence-transformers` (`all-MiniLM-L6-v2`), `faiss-cpu`, `pypdf`
- **Machine Learning**: `scikit-learn`, `joblib`, `pandas`, `numpy`
- **Database**: SQLite (`app.db`)
- **Testing**: `pytest`, `httpx` / FastAPI `TestClient`

---

## Folder Structure

```text
ai_knowledge_assistant/
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── database.py
│   ├── models/
│   │   ├── database_models.py
│   │   └── schemas.py
│   ├── routers/
│   │   ├── chat.py
│   │   ├── documents.py
│   │   ├── history.py
│   │   └── prediction.py
│   ├── services/
│   │   ├── classification_service.py
│   │   ├── embedding_service.py
│   │   ├── gemini_service.py
│   │   └── rag_service.py
│   └── utils/
│       └── text_processing.py
├── ml/
│   ├── train.py
│   ├── evaluate.py
│   ├── dataset/
│   └── saved_models/
│       ├── trained_model.joblib
│       └── evaluation_results.json
├── rag/
│   ├── documents/
│   │   └── sample_ai_ml_guide.txt
│   └── vector_store/
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── tests/
│   ├── conftest.py
│   ├── test_health.py
│   ├── test_chat.py
│   ├── test_prediction.py
│   └── test_history.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Installation & Setup (Windows PowerShell)

### 1. Clone the Repository

```powershell
git clone https://github.com/jinesh-06/python-beginner-project.git
cd python-beginner-project
```

### 2. Create & Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or invoke Python directly via `.\.venv\Scripts\python.exe`.)*

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and set your Gemini API key:

```powershell
Copy-Item .env.example .env
```

Edit `.env`:

```ini
GEMINI_API_KEY=your_actual_gemini_api_key_here
DATABASE_URL=sqlite:///./app.db
MODEL_PATH=ml/saved_models/trained_model.joblib
```

> **Security Note:** Never commit `.env` or expose your API key in frontend files or source code.

---

## Dataset Setup & Model Training

The training script automatically downloads the public **Davidson et al. (2017)** dataset (`labeled_data.csv`, MIT License) into `ml/dataset/labeled_data.csv`, cleans text, handles missing values, splits 80/20 with stratification, compares Logistic Regression, Calibrated Linear SVM, and Multinomial Naive Bayes via 5-fold cross-validation, evaluates the selected model on the held-out test set, and saves:
- `ml/saved_models/trained_model.joblib`
- `ml/saved_models/evaluation_results.json`

Run training and inspect the saved evaluation metrics in PowerShell:

```powershell
.\.venv\Scripts\python.exe -m ml.train
.\.venv\Scripts\python.exe -m ml.evaluate
```

---

## Running the Application (Windows PowerShell)

### 1. Start the FastAPI Backend

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

- **Swagger UI Documentation**: http://127.0.0.1:8000/docs
- **Health Endpoint**: http://127.0.0.1:8000/health

### 2. Start the Frontend Server

In a second PowerShell terminal:

```powershell
.\.venv\Scripts\python.exe -m http.server 5500 --directory frontend
```

Open the dashboard in your browser:
- **Frontend UI (dev server)**: http://127.0.0.1:5500
- *(Alternatively, FastAPI also mounts the frontend at http://127.0.0.1:8000/ui/)*

---

## API Endpoints Overview

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Check API, SQLite DB, ML model, and Gemini configuration status |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation |
| `POST` | `/documents/upload` | Upload and index a `.pdf` or `.txt` document into FAISS |
| `GET` | `/documents` | List all uploaded documents and indexing status |
| `POST` | `/documents/reindex` | Rebuild the FAISS index from all stored documents |
| `POST` | `/chat` | Retrieve relevant chunks, call Gemini, save history, return grounded answer + sources |
| `POST` | `/predict` | Classify text (`Normal` vs `Abuse / Offensive`) and save to SQLite |
| `GET` | `/predictions` | List saved prediction history |
| `GET` | `/model/evaluation` | Return held-out test metrics and CV comparison |
| `GET` | `/history` | List all conversation sessions |
| `GET` | `/history/{session_id}` | Return chronological messages for a session |
| `DELETE` | `/history/{session_id}` | Delete a conversation session and its messages |

---

## Example API Requests & Responses

### `POST /chat`

Request:
```json
{
  "session_id": "demo-session-1",
  "message": "What is Retrieval-Augmented Generation?"
}
```

Response:
```json
{
  "session_id": "demo-session-1",
  "answer": "Retrieval-Augmented Generation (RAG) combines information retrieval with a Large Language Model by embedding document chunks in FAISS and passing retrieved context to Gemini.",
  "sources": [
    {
      "document": "sample_ai_ml_guide.txt",
      "page": 1,
      "chunk_id": "sample_ai_ml_guide.txt::p1::c1_a1b2c3",
      "score": 0.7842
    }
  ],
  "grounded": true
}
```

### `POST /predict`

Request:
```json
{
  "text": "Thank you for sharing this helpful machine learning tutorial!"
}
```

Response:
```json
{
  "input_text": "Thank you for sharing this helpful machine learning tutorial!",
  "prediction": "Normal",
  "confidence": 0.9641
}
```

---

## Running Automated Tests

All automated tests run offline with mocked Gemini and embedding calls and an isolated temporary SQLite database:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Screenshots

*(Add screenshots from your local demonstration here)*
- **Dashboard Overview & Model Metrics**: `docs/screenshots/dashboard.png`
- **AI Chat with Grounded Sources**: `docs/screenshots/ai_chat.png`
- **Smart Text Classifier**: `docs/screenshots/text_classifier.png`
- **Swagger `/docs`**: `docs/screenshots/swagger_docs.png`

---

## Limitations & Future Improvements

- **Dataset Scope**: The offensive language classifier is trained on English Twitter data (Davidson et al., 2017), so domain shift may occur on long-form formal documents or non-English text.
- **Embedding Model Cold Start**: The first RAG indexing or query loads `all-MiniLM-L6-v2` into memory, which can take a few seconds on CPU.
- **Future Enhancements**:
  - Add user authentication and per-user document isolation.
  - Add streaming responses (Server-Sent Events) for Gemini chat.
  - Support DOCX/Markdown ingestion and hybrid BM25 + dense vector retrieval.
