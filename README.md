# CodeMind AI — Repository Intelligence & Document RAG

CodeMind AI is a Python application with two related capabilities:

1. **Repository intelligence** scans a local source-code folder and creates a summary of its files, detected languages, selected code symbols, and basic dependency relationships.
2. **Document question answering (RAG)** accepts PDF files, extracts and indexes their text, and answers questions using retrieved document passages.

The repository-intelligence and PDF-RAG features currently have separate indexing and retrieval paths. The repository scanner does **not** yet embed source code into the RAG vector store, and asking `/v1/query` searches ingested PDF content rather than source-code repositories.

---

## 1. What the application does

### Repository intelligence

Give the API a folder that already exists on the machine running the backend. CodeMind AI:

- Walks through the folder and finds files with supported extensions.
- Skips common generated/dependency directories such as `.git`, `.venv`, `__pycache__`, and `node_modules`.
- Records each file's relative path, language, size, and SHA-256 content hash.
- Uses Python's built-in AST parser to extract Python class and function names.
- Uses regular expressions for basic C/C++ symbol, include, and inheritance extraction. It can try Clang's AST dump as a fallback when the regex scan finds no symbols and Clang is installed.
- Builds a lightweight graph containing file nodes and detected import/include/inheritance edges.
- Returns a repository summary and graph through the API.

**Language support is not equally deep.** Python has AST-based symbol extraction. C/C++ has heuristic regex parsing and an optional Clang fallback. JavaScript, TypeScript, Java, Go, Rust, Markdown, and configuration formats are recognised by extension, but do not currently have language-specific symbol extraction.

### PDF document RAG

The document workflow:

- Accepts PDF uploads through the FastAPI API.
- Validates the file extension, size, and PDF signature.
- Queues processing as a Celery background task.
- Extracts text with PyMuPDF; optionally attempts OCR on pages without extractable text when Tesseract and its Python dependencies are installed.
- Splits extracted text into overlapping chunks.
- Creates embeddings and stores the chunks in Qdrant.
- Retrieves relevant chunks for a question and sends that context to GPT-4o-mini through LangChain.
- Checks a semantic answer cache before running the full retrieval-and-generation path.

The default embedding model is OpenAI `text-embedding-3-small`. A deterministic local fallback exists for development, but it is **not a semantic embedding model** and should not be used to evaluate retrieval quality.

---

## 2. Architecture

### High-level view

```text
                         CODEMIND AI
                              |
                 +------------+------------+
                 |                         |
          REPOSITORY INTELLIGENCE       PDF DOCUMENT RAG
                 |                         |
       Local folder on API host          PDF upload
                 |                         |
       FastAPI repository endpoint       FastAPI /v1/ingest
                 |                         |
       Repository indexer               Celery task queue
                 |                         |
       +---------+----------+          Redis broker
       |         |          |               |
     Files    Symbols    Relationships   Celery worker
       |         |          |               |
       +---------+----------+         PyMuPDF / optional OCR
                 |                         |
       Summary + architecture graph   Text chunking
                 |                         |
       In-memory repository store     Embedding generation
                 |                         |
       Repository API endpoints       Qdrant vector collection
                                           |
User question ----------------------> /v1/query
                                           |
                                  Semantic cache lookup
                                     /           \
                                  hit             miss
                                   |                |
                              Cached answer    Qdrant retrieval
                                                    |
                                               Prompt + context
                                                    |
                                               GPT-4o-mini
                                                    |
                                                Answer
```

### Main components

| Component | Responsibility |
|---|---|
| FastAPI — `backend/main.py` | HTTP API, request validation, API-key authentication, rate limits, health checks, and endpoint orchestration |
| Repository indexer | Scans local files, extracts supported symbols, creates summaries and a lightweight graph |
| Repository service | Calls the indexer and keeps indexed repository objects in process memory |
| Celery — `backend/celery_app.py` | Runs slow PDF ingestion work outside the API request |
| Redis | Celery message broker and task-result backend |
| Ingestion task | Extracts PDF text, chunks it, creates embeddings, and writes chunks to Qdrant |
| Qdrant | Stores document vectors and semantic-cache entries |
| LangChain RAG chain | Retrieves document chunks, formats context, and calls the language model |
| Streamlit — `frontend/app.py` | PDF upload, ingestion progress, document chat, and cache controls |
| Pydantic Settings | Reads configuration and secrets from environment variables |
| GitHub Actions | Runs linting, tests, security scanning, and Docker image builds |

### Repository indexing workflow

1. A client sends a local folder path to `POST /v1/repositories/ingest`.
2. FastAPI checks the request and calls the repository service.
3. The indexer walks the folder and analyses supported files.
4. It builds a summary and a graph.
5. The service stores the resulting object in an in-memory Python dictionary.
6. The API returns a repository ID, summary, file count, and graph.
7. The client can request repository details or its architecture graph using that ID.

**Important:** the folder path is resolved on the backend machine, not on the computer making the HTTP request. The API does not currently clone a Git URL. Although the request accepts `source_type: "git"`, the supplied `path` must still be an existing local directory. Check out a Git repository locally first, then submit that directory as a folder.

Repository indexes are currently held in process memory. They are lost when the backend restarts and are not shared between multiple backend workers.

### PDF RAG workflow

1. The client uploads a PDF to `POST /v1/ingest`.
2. FastAPI validates the upload, writes it to a temporary file, and queues a Celery task.
3. Redis delivers the task to the worker.
4. The worker extracts text, optionally uses OCR, and splits the text into chunks.
5. The embedding provider converts chunks into vectors.
6. Qdrant stores the vectors and their metadata.
7. The client can poll `GET /v1/task/{task_id}` to see task progress.
8. A question sent to `POST /v1/query` first checks the semantic cache.
9. On a cache miss, the retriever searches Qdrant for the most relevant chunks.
10. LangChain passes the retrieved context and question to GPT-4o-mini.
11. The generated answer is returned and stored in the semantic cache.

The cache threshold, chunk size, overlap, and retrieval count are configurable. The cache's configured TTL is not currently enforced by the cache implementation, so do not assume cached entries automatically expire after that interval.

---

## 3. Project layout

```text
Enterprise_Rag/
├── backend/
│   ├── main.py                       # FastAPI application and API routes
│   ├── config.py                     # Environment-based application settings
│   ├── celery_app.py                 # Celery and Redis configuration
│   ├── code_intelligence/
│   │   └── repository_indexer.py     # File scanner, code analysis, graph builder
│   ├── services/
│   │   └── repository_service.py     # Repository indexing service and in-memory store
│   ├── tasks/
│   │   └── ingest.py                 # Asynchronous PDF ingestion task
│   └── rag/
│       ├── vectorstore.py            # Qdrant client and embedding provider
│       ├── chain.py                  # Retrieval + LLM answer generation
│       └── cache.py                  # Semantic answer cache
├── frontend/
│   └── app.py                        # Streamlit user interface
├── tests/
│   ├── test_main.py                  # API tests
│   ├── test_config.py                # Configuration tests
│   ├── test_cache.py                 # Semantic cache tests
│   ├── test_ingest.py                # PDF ingestion tests
│   └── test_codemind.py              # Repository intelligence tests
├── .github/workflows/
│   └── ci.yml                        # Lint, test, security, and image-build workflow
├── .env.example                      # Example environment configuration
├── docker-compose.yml                # Local Redis, Qdrant, API, worker, and UI services
├── Dockerfile.backend                # API container
├── Dockerfile.celery                 # Celery worker container
├── Dockerfile.frontend               # Streamlit container
├── Procfile                          # Process commands for compatible hosts
├── render.yaml                       # Render service definitions
├── pytest.ini                        # Pytest configuration
├── ruff.toml                         # Focused Ruff lint rules
└── requirements.txt                  # Python dependencies
```

---

## 4. Requirements

For the recommended Docker setup:

- Git
- Docker Desktop (or Docker Engine with the Compose plugin)
- An OpenAI API key for real embeddings and LLM-generated document answers

For running Python services directly:

- Python 3.11
- Redis
- Qdrant
- An OpenAI API key for the live PDF RAG workflow

Tesseract OCR is optional. Install the Tesseract system application as well as the Python packages if you need OCR for scanned PDFs.

---

## 5. Configure the project

Clone the repository and enter its directory:

```bash
git clone https://github.com/Shridipa/Enterprise_Rag.git
cd Enterprise_Rag
```

Create your local environment file:

**macOS / Linux / Git Bash**

```bash
cp .env.example .env
```

**Windows PowerShell**

```powershell
Copy-Item .env.example .env
```

Open `.env` and set your own values:

```dotenv
OPENAI_API_KEY=your-real-openai-api-key
API_KEY=replace-this-with-a-long-random-secret
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=enterprise_docs
SIMILARITY_THRESHOLD=0.90
CHUNK_SIZE=512
CHUNK_OVERLAP=64
TOP_K_CHUNKS=4
CACHE_TTL=3600
MAX_FILE_SIZE_MB=50
RATE_LIMIT_REQUESTS=100
```

Never commit `.env` or real API keys. The `.env.example` file is a template; replace its example values locally.

---

## 6. Run with Docker Compose (recommended)

From the repository root, run:

```bash
docker compose up --build
```

This starts:

| Service | Local address / port |
|---|---|
| Streamlit frontend | http://localhost:8502 |
| FastAPI backend | http://localhost:8001 |
| FastAPI Swagger docs | http://localhost:8001/docs |
| Redis | localhost:6380 |
| Qdrant dashboard/API | http://localhost:6333/dashboard |

The Compose file maps host port `6380` to Redis container port `6379`, and host port `8001` to the API's container port `8000`.

Check API health:

```bash
curl http://localhost:8001/v1/health
```

Stop the services:

```bash
docker compose down
```

Stop services and delete their persisted Docker volumes (this deletes local Redis and Qdrant data):

```bash
docker compose down -v
```

---

## 7. Run locally without Docker containers for the application

You can run the API and Streamlit directly with Python while using Docker only for Redis and Qdrant.

Start infrastructure:

```bash
docker compose up -d redis qdrant
```

Create a virtual environment and install dependencies:

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Open three terminals from the repository root (activate the virtual environment in each).

**Terminal 1 — API**

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

**Terminal 2 — Celery worker**

```bash
celery -A backend.celery_app.celery_app worker --loglevel=info --queues=ingestion
```

**Terminal 3 — Streamlit frontend**

The frontend defaults to the Docker Compose API port `8001`. When running the API locally on port `8000`, set `API_BASE` before starting Streamlit.

Windows PowerShell:

```powershell
$env:API_BASE = "http://localhost:8000"
streamlit run frontend/app.py --server.port 8501
```

macOS / Linux:

```bash
API_BASE=http://localhost:8000 streamlit run frontend/app.py --server.port 8501
```

Open http://localhost:8501 for the UI and http://localhost:8000/docs for the API documentation.

For Windows, Celery's default prefork pool may not work in every environment. If the worker fails to start, try:

```powershell
celery -A backend.celery_app.celery_app worker --loglevel=info --queues=ingestion --pool=solo
```

---

## 8. Using the API

All application endpoints use the `/v1` prefix. Protected endpoints require the `X-API-Key` header with the value configured in `API_KEY`.

### Health check

```bash
curl http://localhost:8000/v1/health
```

### Index a local source-code folder

The path must exist on the machine running FastAPI.

```bash
curl -X POST http://localhost:8000/v1/repositories/ingest \
  -H "X-API-Key: replace-this-with-a-long-random-secret" \
  -H "Content-Type: application/json" \
  -d '{"source_type":"folder","path":"/absolute/path/to/your/repository","name":"sample-project"}'
```

On Windows, use a path visible to the backend process, for example `C:\\Users\\you\\source\\sample-project`. When using Docker, the repository directory must also be mounted into the backend container; a host path alone is not automatically visible inside the container.

The response contains a `repo_id`, summary, file count, and graph.

### Get repository details

```bash
curl http://localhost:8000/v1/repositories/REPO_ID \
  -H "X-API-Key: replace-this-with-a-long-random-secret"
```

### Explore the architecture graph

```bash
curl http://localhost:8000/v1/architecture/explore/REPO_ID \
  -H "X-API-Key: replace-this-with-a-long-random-secret"
```

### Upload a PDF

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "X-API-Key: replace-this-with-a-long-random-secret" \
  -F "file=@./document.pdf"
```

The response includes a Celery `task_id`. Poll its progress:

```bash
curl http://localhost:8000/v1/task/TASK_ID \
  -H "X-API-Key: replace-this-with-a-long-random-secret"
```

### Ask a question about ingested PDFs

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "X-API-Key: replace-this-with-a-long-random-secret" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main points in the document?"}'
```

The API returns the answer, whether it came from the semantic cache or the LLM, and latency metadata.

---

## 9. Tests and code quality

Install the project dependencies, then run:

```bash
pytest
```

Run the test suite with coverage:

```bash
pytest tests/ -v --cov=backend --cov-report=term --cov-report=xml
```

Run Ruff lint checks (same scope as CI):

```bash
ruff check backend/ tests/
```

Build the Docker images locally:

```bash
docker build -f Dockerfile.backend -t codemind-api .
docker build -f Dockerfile.celery -t codemind-worker .
docker build -f Dockerfile.frontend -t codemind-frontend .
```

---

## 10. CI/CD workflow

GitHub Actions is configured in `.github/workflows/ci.yml`. It runs for pushes to `main` and `develop`, and for pull requests targeting `main`.

The workflow has four jobs:

1. **Test:** installs Python dependencies, runs Ruff, executes pytest with coverage, and uploads the coverage report.
2. **Security:** runs Safety against the dependency list and uploads a JSON report. The current workflow treats the Safety command as non-blocking, so a successful job does not mean that no vulnerabilities were found.
3. **Build:** builds the backend, Celery worker, and Streamlit Docker images.
4. **Deploy placeholder:** currently prints a reminder to add deployment logic. It does not deploy the application to a hosting provider.

A green workflow confirms that the configured checks completed. It does not by itself confirm that external services, secrets, or a production deployment are configured correctly.

---

## 11. Current scope and known limitations

These are important when evaluating or extending the project:

- Repository analysis is static and lightweight; it is not a trained machine-learning code-understanding model.
- Python symbol extraction uses the built-in AST module. C/C++ extraction is heuristic and can miss complex syntax. Other recognised languages currently have no dedicated symbol parser.
- The repository service accepts local directories. It does not clone remote Git URLs.
- Repository index results are held in memory and disappear when the API process restarts.
- Repository source files are not currently embedded or indexed in Qdrant. The RAG query endpoint is for ingested PDF documents.
- The local fallback embedding implementation is deterministic but not semantically meaningful.
- OCR requires the Tesseract executable to be installed on the host/container in addition to the Python OCR packages.
- The semantic cache stores a creation timestamp, but configured TTL expiry is not currently enforced.
- The API's CORS allowlist currently targets local development origins. Update it deliberately before serving a browser frontend from another domain.

---

## 12. Useful next improvements

A practical development roadmap:

1. Add secure remote Git repository cloning with URL validation and temporary-directory cleanup.
2. Persist repository indexes in a database rather than a process-local dictionary.
3. Add proper parsers for JavaScript, TypeScript, Java, Go, and Rust (for example, Tree-sitter).
4. Resolve import edges to actual repository files and improve graph accuracy.
5. Chunk and embed source code, then add code-aware retrieval and repository-grounded answers.
6. Add tests for large repositories, malformed source files, path traversal, and unsupported inputs.
7. Enforce cache expiry and return source-document references reliably.
8. Add a real deployment job only after selecting and configuring the hosting target and secrets.

---

## License

No license is currently specified. Add a `LICENSE` file before presenting the repository as open source for reuse.
