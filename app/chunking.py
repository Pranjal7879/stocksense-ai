"""Split documents into overlapping chunks for retrieval."""

import hashlib
import re
from typing import List

from app.models import Chunk, Document

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Pack sentences into chunks of about ``chunk_size`` characters.

    Consecutive chunks share roughly ``overlap`` characters so an answer that
    spans a boundary is still retrievable. A single sentence longer than
    ``chunk_size`` is hard-split.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be in [0, chunk_size)")

    text = " ".join(text.split())
    if not text:
        return []

    pieces: List[str] = []
    for sentence in _SENTENCE_END.split(text):
        while len(sentence) > chunk_size:
            pieces.append(sentence[:chunk_size])
            sentence = sentence[chunk_size - overlap :]
        if sentence:
            pieces.append(sentence)

    chunks: List[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current} {piece}".strip()
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        chunks.append(current)
        tail = current[-overlap:] if overlap else ""
        current = f"{tail} {piece}".strip() if len(tail) + len(piece) < chunk_size else piece
    if current:
        chunks.append(current)
    return chunks


def chunk_document(doc: Document, chunk_size: int, overlap: int) -> List[Chunk]:
    ticker = doc.ticker.upper()
    out = []
    for i, text in enumerate(split_text(doc.text, chunk_size, overlap)):
        digest = hashlib.sha1(f"{ticker}|{doc.title}|{i}|{text}".encode()).hexdigest()[:16]
        out.append(
            Chunk(
                id=digest,
                ticker=ticker,
                title=doc.title,
                text=text,
                source=doc.source,
                url=doc.url,
                published_at=doc.published_at,
            )
        )
    return out
