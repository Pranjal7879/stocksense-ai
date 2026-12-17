# StockSense AI

[![CI](https://github.com/Pranjal7879/stocksense-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Pranjal7879/stocksense-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Claude](https://img.shields.io/badge/LLM-Claude-191919?logo=anthropic)

A FastAPI service that answers questions about stocks using retrieval-augmented generation (RAG) over market news, rates headline sentiment with structured LLM output, and computes basic price indicators.

> Research tool, not investment advice.

## Features

- **Grounded Q&A** (`POST /ask`): retrieves the most relevant news chunks and has Claude answer only from them, with numbered citations.
- **Headline sentiment** (`GET /tickers/{ticker}/sentiment`): bullish / bearish / neutral per headline plus an overall score, returned as schema-validated JSON (structured outputs).
- **Price indicators** (`GET /tickers/{ticker}/stats`): 1-day and 30-day change, annualised 30-day volatility, SMA-20 and RSI-14.
- **Ingestion** from Yahoo Finance news (`POST /tickers/{ticker}/ingest-news`) or your own documents (`POST /documents`), such as earnings call notes or filings.
- **Runs offline** with `STOCKSENSE_LLM_PROVIDER=fake`, a deterministic keyword model, for demos and tests without credentials.

## Architecture

```text
                    ┌──────────────────────────── FastAPI ────────────────────────────┐
 Yahoo Finance ──►  │ sources.py ──► chunking.py ──► vectorstore.py (hashing embeddings, │
 your documents ──► │                                cosine search, ticker filter)       │
                    │                                        │ top-k chunks              │
 client ── /ask ──► │ service.py ── prompt with numbered context ──► llm.py ──► Claude   │
                    │            ◄── answer + citations ◄──────────────────────────      │
                    └────────────────────────────────────────────────────────────────────┘
```

| Module | Responsibility |
|---|---|
| `app/chunking.py` | Sentence-aware chunking with overlap; stable chunk ids so re-ingesting is idempotent |
| `app/vectorstore.py` | Thread-safe in-memory index. The default embedder is feature hashing (no model download); any `embed(texts) -> ndarray` object can replace it |
| `app/llm.py` | `ClaudeLLM` (Anthropic SDK, adaptive effort, structured outputs, server-side refusal fallback, typed error handling) and `FakeLLM` |
| `app/service.py` | RAG prompt assembly, citation mapping, sentiment schema and score clamping |
| `app/sources.py` | yfinance news and price adapters; RSI, volatility and SMA maths |

### Design choices

- **Dependency injection** through FastAPI `Depends`, so tests swap in an offline LLM and a fresh index without patching globals.
- **Hashing embeddings by default** keep the container small and start-up instant. For production recall, plug in a sentence-transformers model or a hosted embedding API and a persistent vector DB (pgvector, Qdrant).
- **Upstream failures map to HTTP 502** with a clear message, separate from client errors (422).

## Quick start

```bash
git clone https://github.com/Pranjal7879/stocksense-ai.git
cd stocksense-ai
cp .env.example .env
```

Credentials for Claude: run `ant auth login` (browser sign-in to a Claude Console account), or set `ANTHROPIC_API_KEY` in `.env`. To try it with no credentials, set `STOCKSENSE_LLM_PROVIDER=fake`.

**Docker**

```bash
docker compose up --build
```

**Local**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Interactive API docs: http://localhost:8000/docs

## Usage

```bash
# Pull recent headlines for NVIDIA into the index
curl -X POST localhost:8000/tickers/NVDA/ingest-news

# Ask a grounded question
curl -X POST localhost:8000/ask -H 'content-type: application/json' \
  -d '{"question": "What is driving recent sentiment around Nvidia?", "ticker": "NVDA"}'

# Headline sentiment and price indicators
curl localhost:8000/tickers/NVDA/sentiment
curl localhost:8000/tickers/NVDA/stats
```

## Configuration

| Variable | Default | Meaning |
|---|---|---|
| `STOCKSENSE_LLM_PROVIDER` | `claude` | `claude` or `fake` |
| `STOCKSENSE_CLAUDE_MODEL` | `claude-opus-5-5` | Model id |
| `STOCKSENSE_ANSWER_EFFORT` | `medium` | Effort for Q&A answers |
| `STOCKSENSE_SENTIMENT_EFFORT` | `low` | Effort for sentiment classification |
| `STOCKSENSE_CHUNK_SIZE` / `_CHUNK_OVERLAP` | `800` / `120` | Chunking, in characters |
| `STOCKSENSE_TOP_K` | `5` | Chunks retrieved per question |

## Development

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

CI runs lint and tests on Python 3.10 and 3.12, then builds the Docker image.

## Roadmap

- Persistent vector store (pgvector) and background ingestion worker
- SEC filings (10-K / 10-Q) ingestion
- Streaming answers over Server-Sent Events
- Evaluation set for answer groundedness

## License

MIT
