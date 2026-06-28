# FinanceWatcher ![logo](./frontend/public/logo.png)

**Track the sentiment. Measure the impact. Understand the markets.**

FinanceWatcher is an AI-powered utility that analyzes financial news and social
media for sentiment and short-term market impact. By combining LLM-powered RAG
(Retrieval-Augmented Generation), sentiment scoring, and price trend tracking,
it helps users gain actionable insights into how the market reacts to news.

---

## Features

- **News Ingestion & Embedding** — Ingest financial news, generate vector
  embeddings using *BAAI/bge-m3*, and store metadata-rich entries in a ChromaDB
  vector store.
- **Sentiment Analysis** — Extract sentiment scoring provided by the MarketAux API.
- **Impact Measurement** — Quantify how a stock's price changed due to a news article.
- **Model Context Protocol (MCP) Tools** — Structured tools that let the LLM
  retrieve sentiment trends, calculate impact, price trends, and the current price.
- **RAG-Powered Q&A** — Use embeddings + metadata for context-aware LLM
  interactions, e.g. `'BLK earnings'`, `"Microsoft AI news"`.

---

## Tech Stack

| Layer      | Tools Used                          |
|------------|-------------------------------------|
| Backend    | Flask, Python 3.12                  |
| Embedding  | BAAI/bge-m3                         |
| Reranker   | BGEReranker                         |
| LLM        | Llama 3.1 8B + Qwen 2.5 7B (via Ollama) |
| Vector DB  | ChromaDB                            |
| MCP Tools  | FastMCP (MCP protocol over SSE)     |
| Data       | MarketAux API, yfinance             |
| Frontend   | React                               |

---

## Architecture at a glance

FinanceWatcher runs as **four** processes that you start in order:

```
┌────────────┐   :3000   ┌──────────────┐   :5000   ┌──────────────────┐   :8000   ┌──────────────┐
│  Frontend  │ ────────▶ │ Flask backend│ ────────▶ │  MCP server (SSE)│ ────────▶ │   Ollama     │
│  (React)   │   HTTP    │  app.py      │   tools   │  mcp_server      │   LLM     │ llama3 / qwen│
└────────────┘           └──────────────┘           └──────────────────┘           └──────────────┘
```

- **Ollama** serves the local LLMs (`llama3.1:8b`, `qwen2.5:7b`).
- **MCP server** (`backend/mcp_server/server.py`) exposes finance tools over SSE on **port 8000**.
- **Flask backend** (`backend/app.py`) hosts the chat + data-update API on **port 5000** and talks to the MCP server.
- **React frontend** (`frontend/`) is the dashboard on **port 3000** and calls the backend at `http://localhost:5000`.

---

## Prerequisites

Install these first:

| Tool       | Version          | Notes                                                        |
|------------|------------------|--------------------------------------------------------------|
| Python     | 3.12 (≥3.12,<3.13) | The backend pins `3.12.9`.                                  |
| Node.js    | 18+ (LTS)        | Ships with `npm`, used by the frontend.                      |
| Ollama     | latest           | https://ollama.com/download — serves the local LLMs.         |
| uv         | latest (recommended) | https://docs.astral.sh/uv/ — fast Python env/deps manager. `pip` works too. |
| Git        | any              | To clone the repo.                                           |

You also need a free **MarketAux API key** from https://www.marketaux.com/.

---

## Setup


### 1. Pull the LLM models (Ollama)

Make sure the Ollama service is running, then pull both models the app uses:

```bash
ollama pull llama3.1:8b
ollama pull qwen2.5:7b
```

Verify they are present:

```bash
ollama list
```

### 2. Backend — Python environment & dependencies

All backend commands are run **from the repository root** (`FinanceWatcher/`), because
the code uses package imports like `backend.mcp_server.server`.

**Option A — uv (recommended):**

```bash
cd backend
uv sync            # creates .venv and installs everything from uv.lock
cd ..
```

**Option B — pip + venv:**

```bash
python -m venv backend/.venv
# Windows (PowerShell):
backend\.venv\Scripts\Activate.ps1
# macOS / Linux:
source backend/.venv/bin/activate

pip install -r backend/requirements.txt
```

Install the Playwright browser used by the news scraper (one-time):

```bash
python -m playwright install chromium
```

### 3. Backend — environment variables

Create a file at **`backend/.env`** with your MarketAux credentials:

```dotenv
MARKETAUX_API_KEY=your_marketaux_api_key_here
MARKETAUX_BASE_URL=https://api.marketaux.com/v1/news/all
```

> The backend loads this file automatically on startup (`backend/app.py`).

### 4. Frontend — install dependencies

```bash
cd frontend
npm install
cd ..
```

---

## Running the app

Open **three terminals** at the repository root (plus Ollama running in the
background). Start them **in this order**:

### Terminal 1 — MCP server (port 8000)

```bash
# activate the backend env first if you used pip (Option B)
python -m backend.mcp_server.server
```

Wait until it reports that the SSE server is listening on `http://127.0.0.1:8000/sse`.

### Terminal 2 — Flask backend (port 5000)

```bash
python -m backend.app
```

You should be able to hit `http://localhost:5000/` and get `{"message": "Backend is running!"}`.

### Terminal 3 — Frontend (port 3000)

```bash
cd frontend
npm start
```

This opens the dashboard at **http://localhost:3000**.

---

## Loading data

The vector store starts empty. Populate it with one of:

- **From the UI** — click the update/refresh control, which calls `POST /api/update-data`.
- **From the API directly:**

  ```bash
  curl -X POST http://localhost:5000/api/update-data
  ```

- **From the command line** (full control over symbols / date range):

  ```bash
  python -m backend.data_pipeline --symbols AAPL GOOGL NVDA --days 1 --max-pages 5
  ```

Ingestion fetches news from MarketAux, scrapes article bodies, embeds them with
`BAAI/bge-m3`, and stores them in ChromaDB. The first run downloads the embedding
and reranker models from Hugging Face, so it may take a few minutes.

---

## Project structure

```
FinanceWatcher/
├── backend/
│   ├── app.py                 # Flask API (chat, data-update) — port 5000
│   ├── data_pipeline.py       # News ingestion → embed → store
│   ├── mcp_server/            # FastMCP server + LangGraph agent — port 8000
│   ├── data/                  # Gatherers (MarketAux, scraper), ChromaDB, SQLite
│   ├── rag/                   # Embedder + BGE reranker
│   ├── models/                # Ollama LLM wrappers
│   ├── eval/                  # Evaluation harness (see backend/eval/README.md)
│   ├── pyproject.toml         # Deps (uv) / requirements.txt for pip
│   └── .env                   # MarketAux credentials (you create this)
└── frontend/                  # React dashboard — port 3000
```

---

## Troubleshooting

- **`Agent not ready — is the MCP server running?`** → Start the MCP server
  (Terminal 1) *before* sending chat requests; the backend connects to it lazily.
- **Ollama connection errors** → Confirm `ollama list` shows both models and the
  Ollama service is running.
- **Empty / unhelpful answers** → The vector store is empty; run a data load (see above).
- **Import errors (`No module named backend`)** → Run backend commands from the
  **repository root**, not from inside `backend/`.
- **Playwright errors during ingestion** → Run `python -m playwright install chromium`.

---

## Author

FinanceWatcher by **Andrei Nanescu**
