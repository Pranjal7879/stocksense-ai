"""FastAPI entry point."""

import logging
from functools import lru_cache

from fastapi import Depends, FastAPI, HTTPException

from app import sources
from app.config import Settings, get_settings
from app.llm import LLMError, build_llm
from app.models import AskRequest, AskResponse, IngestRequest, IngestResponse, PriceStats, SentimentReport
from app.service import StockSenseService
from app.vectorstore import HashingEmbedder, VectorStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(
    title="StockSense AI",
    version="0.1.0",
    description="RAG over stock market news with Claude: grounded Q&A, headline sentiment and price indicators.",
)


@lru_cache
def get_service() -> StockSenseService:
    settings: Settings = get_settings()
    store = VectorStore(HashingEmbedder(settings.embedding_dim))
    return StockSenseService(settings, store, build_llm(settings))


@app.get("/health")
def health(svc: StockSenseService = Depends(get_service)) -> dict:
    return {"status": "ok", "chunks": len(svc.store), "tickers": svc.store.tickers()}


@app.post("/documents", response_model=IngestResponse)
def ingest_documents(req: IngestRequest, svc: StockSenseService = Depends(get_service)) -> IngestResponse:
    return svc.ingest(req.documents)


@app.post("/tickers/{ticker}/ingest-news", response_model=IngestResponse)
def ingest_news(ticker: str, svc: StockSenseService = Depends(get_service)) -> IngestResponse:
    try:
        docs = sources.fetch_news(ticker)
    except sources.DataSourceError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    return svc.ingest(docs)


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest, svc: StockSenseService = Depends(get_service)) -> AskResponse:
    try:
        return svc.ask(req.question, ticker=req.ticker, top_k=req.top_k)
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/tickers/{ticker}/sentiment", response_model=SentimentReport)
def sentiment(ticker: str, svc: StockSenseService = Depends(get_service)) -> SentimentReport:
    try:
        return svc.sentiment(ticker, sources.fetch_news(ticker))
    except sources.DataSourceError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e


@app.get("/tickers/{ticker}/stats", response_model=PriceStats)
def stats(ticker: str) -> PriceStats:
    try:
        return sources.price_stats(ticker, sources.fetch_closes(ticker))
    except sources.DataSourceError as e:
        raise HTTPException(status_code=502, detail=str(e)) from e
