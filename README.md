# CodeMind AI — Repository Intelligence & Document RAG

CodeMind AI is a Python application with two capabilities:

1. **Repository intelligence** scans a source-code folder and builds a summary, file inventory, detected symbols, and a lightweight architecture graph.
2. **Document RAG** indexes PDF text in Qdrant and answers questions using relevant retrieved passages.

The hosted application uses **Groq for chat generation** and **local FastEmbed embeddings**. During local development, the chat model can instead run through **Ollama**. OpenAI API credits are not required.

---

## 1. AI provider design

| Task | Hosted on Render | Local development |
|---|---|---|
| Answer generation | Groq API | Ollama |
| Text embeddings | FastEmbed / BGE-small, on CPU | FastEmbed / BGE-small, on CPU |
| Vector search | Qdrant | Qdrant |
| Task metadata / cache infrastructure | Redis | Redis |

**Why two model providers?** Render cannot reach an Ollama server running on a personal computer. Therefore the deployed API uses Groq, while a developer can switch to Ollama locally. The provider is selected using `LLM_PROVIDER`.

**Embeddings are separate from chat generation.** Groq is used only to generate answers. FastEmbed creates 384-dimensional semantic vectors locally, so document ingestion and retrieval do not call a paid embeddings API. The model is downloaded the first time it is needed and then reused from the local model cache.

The default Groq model is `openai/gpt-oss-20b`. Groq availability and rate limits depend on the account's current developer-tier limits. The application does not configure a payment method or enable paid billing.

---

## 2. Architecture

```text
                         CODEMIND AI
                              |
                 +------------+------------+
                 |                         |
          REPOSITORY INTELLIGENCE       PDF DOCUMENT RAG
                 |                         |
       Local source-code folder           PDF upload
                 |                         |
       FastAPI repository API            FastAPI /v1/ingest
                 |                         |
       Repository indexer                PDF text extraction
                 |                         |
       Files, symbols, graph              Text chunking
                 |                         |
       Summary + graph                    FastEmbed (BGE-small)
                 |                         |
       In-memory repository store         384-d vectors
                 |                         |
       Repository API endpoints           Qdrant
                                           |
User question --------------------------> /v1/query
                                           |
                                  Semantic cache lookup
                                     /           \
                                  hit             miss
                                   |                |
                              Cached answer    Qdrant retrieval
                                                    |
                                             Context + question
                                                    |
                                       +------------+------------+
                                       |                         |
                                  Groq API                  Local Ollama
                                  (Render)              (local development)
                                       |                         |
                                       +------------+------------+
                                                    |
                                                  Answer
```

### Main components

| Component | Responsibility |
|---|---|
| FastAPI — `backend/main.py` | API routes, authentication, rate limits, health checks |
| Repository indexer | Scans source files and builds a lightweight architecture graph |
| PDF ingestion service | Extracts PDF text, chunks it, and stores vectors |
| FastEmbed | Creates local BGE-small semantic embeddings |
| Qdrant | Stores document vectors and semantic-cache entries |
| LangChain | Connects retrieval, prompts, and the selected chat model |
| Groq | Hosted LLM inference |
| Ollama | Optional local LLM inference |
| Redis | Stores PDF task status and supports cache/task infrastructure |
| Streamlit — `frontend/app.py` | PDF upload, ingestion progress, document chat |
| GitHub Actions | Runs lint, tests, security checks, and image builds |

### PDF RAG workflow

1. Upload a PDF using `POST /v1/ingest`.
2. FastAPI validates the file and schedules in-process background processing.
3. PyMuPDF extracts text and the splitter creates overlapping chunks.
4. FastEmbed converts each chunk into a 384-dimensional vector locally.
5. Qdrant stores the vectors and document metadata.
6. Ask a question using `POST /v1/query`.
7. The semantic cache checks for a similar previous question.
8. On a cache miss, Qdrant retrieves relevant chunks.
9. LangChain sends the context and question to Groq (hosted) or Ollama (local).
10. The answer is returned and cached.

The current Render free-tier ingestion path uses FastAPI background tasks rather than a separate paid worker. A free web service may sleep or restart, so this is intended for small demonstrations, not durable long-running production jobs.

### Repository intelligence workflow

1. Submit a local folder path to `POST /v1/repositories/ingest`.
2. The backend scans supported files and extracts available metadata and symbols.
3. It creates a summary and lightweight graph.
4. Repository details and the graph can be read through the repository endpoints.

Repository indexes are currently stored in process memory and disappear when the API restarts. The repository scanner and PDF RAG are separate workflows; repository source code is not yet embedded into the PDF vector collection.

---

## 3. Project layout

```text
Enterprise_Rag/
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── code_intelligence/
│   │   └── repository_indexer.py
│   ├── rag/
│   │   ├── chain.py
│   │   ├── vectorstore.py
│   │   └── cache.py
│   └── services/
│       ├── local_ingestion.py
│       └── repository_service.py
├── frontend/
│   └── app.py
├── tests/
├── .github/workflows/ci.yml
├── .env.example
├── docker-compose.yml
├── render.yaml
└── requirements.txt
```

---

## 4. Requirements

- Python 3.11
- Docker Desktop / Docker Engine with Compose (recommended)
- Qdrant and Redis (Docker Compose starts both)
- A Groq API key for hosted Groq inference, or Ollama for local inference

No OpenAI API key or paid embedding API is required.

---

## 5. Configure the project

Clone the repository:

```bash
git clone https://github.com/Shridipa/Enterprise_Rag.git
cd Enterprise_Rag
```

Create the environment file:

**Windows PowerShell**
```powershell
Copy-Item .env.example .env
```

**macOS / Linux / Git Bash**
```bash
cp .env.example .env
```

For local development with Groq, set:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
GROQ_MODEL=openai/gpt-oss-20b
```

For local development with Ollama, set:

```dotenv
LLM_PROVIDER=ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=qwen2.5:3b
```

Pull the Ollama model once:

```bash
ollama pull qwen2.5:3b
```

Keep the following infrastructure settings in `.env`:

```dotenv
API_KEY=replace-with-a-long-random-secret
REDIS_URL=redis://localhost:6379/0
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=enterprise_docs_bge_small_v1
SIMILARITY_THRESHOLD=0.90
CHUNK_SIZE=512
CHUNK_OVERLAP=64
TOP_K_CHUNKS=4
MAX_FILE_SIZE_MB=50
RATE_LIMIT_REQUESTS=100
```

Never commit `.env` or real API keys.

---

## 6. Run with Docker Compose

Start the local stack:

```bash
docker compose up --build
```

| Service | Address |
|---|---|
| Streamlit UI | http://localhost:8502 |
| FastAPI | http://localhost:8001 |
| Swagger docs | http://localhost:8001/docs |
| Qdrant dashboard | http://localhost:6333/dashboard |
| Redis | localhost:6380 |

Stop the stack:

```bash
docker compose down
```

To stop and delete local Redis and Qdrant volumes as well (this deletes local data):

```bash
docker compose down -v
```

---

## 7. Run locally with Python

Start only the infrastructure containers:

```bash
docker compose up -d redis qdrant
```

Create and activate a Python 3.11 virtual environment, then install dependencies:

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

Run the API:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

Run the Streamlit UI in another terminal:

**Windows PowerShell**
```powershell
$env:API_BASE = "http://localhost:8000"
streamlit run frontend/app.py --server.port 8501
```

**macOS / Linux**
```bash
API_BASE=http://localhost:8000 streamlit run frontend/app.py --server.port 8501
```

When using Ollama, make sure the Ollama application is running and the model configured in `OLLAMA_MODEL` has been pulled.

---

## 8. API examples

Protected endpoints require the `X-API-Key` header using the value in `API_KEY`.

Health check:

```bash
curl http://localhost:8000/v1/health
```

Upload a PDF:

```bash
curl -X POST http://localhost:8000/v1/ingest \
  -H "X-API-Key: your-api-key" \
  -F "file=@./document.pdf"
```

Check ingestion progress:

```bash
curl http://localhost:8000/v1/task/TASK_ID \
  -H "X-API-Key: your-api-key"
```

Ask a question:

```bash
curl -X POST http://localhost:8000/v1/query \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"question":"What are the main points in this document?"}'
```

Other endpoints include repository ingestion, repository details, architecture graph exploration, and semantic cache management. See Swagger at `/docs` for the complete API schema.

---

## 9. Render deployment

The API is designed to run on a Render free web service with:

- `LLM_PROVIDER=groq`
- `GROQ_MODEL=openai/gpt-oss-20b`
- `GROQ_API_KEY` stored as a secret environment variable
- Existing Redis and Qdrant connection variables
- `QDRANT_COLLECTION=enterprise_docs_bge_small_v1`

The first embedding request downloads the BGE-small model to the service. Render's filesystem is ephemeral, so a restart may require downloading the model again.

Groq's developer tier has account-specific rate limits. Check the current Groq console for the active model and limits. Do not add a payment method or enable paid billing if you intend to stay within free usage.

---

## 10. Tests and code quality

Run the test suite:

```bash
pytest
```

Run Ruff:

```bash
ruff check backend/ tests/
```

GitHub Actions runs the repository's configured lint, tests, security checks, and Docker builds on pushes and pull requests.

---

## 11. Important migration note

The previous OpenAI embedding model created 1536-dimensional vectors. BGE-small creates 384-dimensional vectors, and vectors from different embedding models cannot be mixed in the same Qdrant collection.

This implementation therefore uses new versioned collection names:

- Documents: `enterprise_docs_bge_small_v1`
- Semantic cache: `semantic_cache_bge_small_v1`

The old collections are not deleted. Existing PDFs must be uploaded again to populate the new document collection. This avoids destructive migration and prevents dimension-mismatch errors.

---

## 12. Current limitations

- Groq is a hosted service and requires an available API key and remaining account quota.
- Ollama is intended for local development; a Render service cannot access Ollama on your personal computer.
- FastEmbed runs locally, but its first model download needs network access and disk space.
- The Render free service may sleep or restart; in-process PDF tasks are not durable.
- Scanned PDFs without extractable text are not OCR-processed by the current free-tier ingestion path.
- Repository indexing is lightweight static analysis, not a trained code-understanding model.
- Repository index results are stored in memory and disappear when the API restarts.
- The repository scanner does not yet feed source code into the PDF RAG vector collection.
