"""Request/response schemas shared by the API and the services."""

from datetime import datetime
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class Document(BaseModel):
    ticker: str = Field(..., description="Stock symbol the document is about, e.g. AAPL")
    title: str
    text: str
    source: str = "manual"
    url: Optional[str] = None
    published_at: Optional[datetime] = None


class Chunk(BaseModel):
    id: str
    ticker: str
    title: str
    text: str
    source: str
    url: Optional[str] = None
    published_at: Optional[datetime] = None


class IngestRequest(BaseModel):
    documents: List[Document]


class IngestResponse(BaseModel):
    documents: int
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3)
    ticker: Optional[str] = Field(None, description="Restrict retrieval to one ticker")
    top_k: Optional[int] = Field(None, ge=1, le=20)


class Citation(BaseModel):
    chunk_id: str
    title: str
    source: str
    url: Optional[str] = None
    score: float


class AskResponse(BaseModel):
    answer: str
    citations: List[Citation]


Label = Literal["bullish", "bearish", "neutral"]


class HeadlineSentiment(BaseModel):
    title: str
    label: Label
    score: float = Field(..., ge=-1.0, le=1.0)


class SentimentReport(BaseModel):
    ticker: str
    overall_label: Label
    overall_score: float = Field(..., ge=-1.0, le=1.0)
    summary: str
    headlines: List[HeadlineSentiment]


class PriceStats(BaseModel):
    ticker: str
    last_close: float
    change_pct_1d: float
    change_pct_30d: float
    volatility_30d: float
    sma_20: float
    rsi_14: float
