"""RAG question answering and headline sentiment, built on the store and an LLM."""

from typing import List, Optional

from app.chunking import chunk_document
from app.config import Settings
from app.llm import LLM
from app.models import (
    AskResponse,
    Citation,
    Document,
    IngestResponse,
    SentimentReport,
)
from app.vectorstore import VectorStore

ANSWER_SYSTEM = (
    "You are a careful equity research assistant. Answer only from the numbered sources "
    "inside <context>. Cite sources inline as [1], [2]. If the sources do not contain the "
    "answer, say so plainly. Do not give personalised investment advice or price targets."
)

SENTIMENT_SYSTEM = (
    "You rate financial news headlines for their likely short-term effect on the named "
    "stock. score is from -1 (very bearish) to 1 (very bullish); label is bullish above "
    "0.15, bearish below -0.15, otherwise neutral. Keep the summary to two sentences."
)

SENTIMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "overall_label": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
        "overall_score": {"type": "number"},
        "summary": {"type": "string"},
        "headlines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "label": {"type": "string", "enum": ["bullish", "bearish", "neutral"]},
                    "score": {"type": "number"},
                },
                "required": ["title", "label", "score"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["overall_label", "overall_score", "summary", "headlines"],
    "additionalProperties": False,
}


def _clamp(x: float) -> float:
    return max(-1.0, min(1.0, float(x)))


class StockSenseService:
    def __init__(self, settings: Settings, store: VectorStore, llm: LLM):
        self.settings = settings
        self.store = store
        self.llm = llm

    def ingest(self, docs: List[Document]) -> IngestResponse:
        chunks = [
            c for d in docs for c in chunk_document(d, self.settings.chunk_size, self.settings.chunk_overlap)
        ]
        self.store.add(chunks)
        return IngestResponse(documents=len(docs), chunks=len(chunks))

    @staticmethod
    def _header(c) -> str:
        date = f", {c.published_at.date().isoformat()}" if c.published_at else ""
        return f"{c.title} ({c.source}{date})"

    def ask(self, question: str, ticker: Optional[str] = None, top_k: Optional[int] = None) -> AskResponse:
        hits = self.store.search(question, k=top_k or self.settings.top_k, ticker=ticker)
        if not hits:
            return AskResponse(
                answer="No indexed sources match this question yet. Ingest some news first.", citations=[]
            )

        context = "\n\n".join(f"[{i}] {self._header(c)}\n{c.text}" for i, (c, _) in enumerate(hits, 1))
        prompt = f"<context>\n{context}\n</context>\n\nQuestion: {question}"
        answer = self.llm.complete(ANSWER_SYSTEM, prompt)
        citations = [
            Citation(chunk_id=c.id, title=c.title, source=c.source, url=c.url, score=round(s, 4)) for c, s in hits
        ]
        return AskResponse(answer=answer, citations=citations)

    def sentiment(self, ticker: str, docs: List[Document]) -> SentimentReport:
        ticker = ticker.upper()
        titles = list(dict.fromkeys(d.title for d in docs))
        if not titles:
            return SentimentReport(
                ticker=ticker, overall_label="neutral", overall_score=0.0, summary="No headlines found.", headlines=[]
            )
        prompt = f"Stock: {ticker}\nHeadlines:\n" + "\n".join(f"- {t}" for t in titles)
        data = self.llm.complete_json(SENTIMENT_SYSTEM, prompt, SENTIMENT_SCHEMA)
        data["overall_score"] = _clamp(data["overall_score"])
        for h in data["headlines"]:
            h["score"] = _clamp(h["score"])
        return SentimentReport(ticker=ticker, **data)
