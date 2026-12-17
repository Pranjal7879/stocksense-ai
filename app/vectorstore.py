"""Embeddings and an in-memory vector index.

The default embedder uses feature hashing over word unigrams and bigrams, so the
service runs with no model download and no external embedding API. Swap in any
object with an ``embed(texts) -> np.ndarray`` method (for example a
sentence-transformers model) for better semantic recall.
"""

import hashlib
import re
import threading
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np

from app.models import Chunk

_TOKEN = re.compile(r"[a-z0-9$%.]+")
_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the to was were will with".split()
)


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _features(self, text: str) -> List[str]:
        tokens = [t.strip(".") for t in _TOKEN.findall(text.lower())]
        tokens = [t for t in tokens if t and t not in _STOPWORDS]
        return tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:])]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feat in self._features(text):
                h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
                sign = 1.0 if h & 1 else -1.0
                out[row, (h >> 1) % self.dim] += sign
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return out / norms


class VectorStore:
    """Thread-safe cosine-similarity index. Re-adding a chunk id replaces it."""

    def __init__(self, embedder: Embedder):
        self._embedder = embedder
        self._lock = threading.Lock()
        self._chunks: List[Chunk] = []
        self._index: dict = {}
        self._matrix: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return len(self._chunks)

    def add(self, chunks: Sequence[Chunk]) -> int:
        if not chunks:
            return 0
        vectors = self._embedder.embed([f"{c.title}. {c.text}" for c in chunks])
        with self._lock:
            rows = [] if self._matrix is None else list(self._matrix)
            for chunk, vec in zip(chunks, vectors):
                pos = self._index.get(chunk.id)
                if pos is None:
                    self._index[chunk.id] = len(self._chunks)
                    self._chunks.append(chunk)
                    rows.append(vec)
                else:
                    self._chunks[pos] = chunk
                    rows[pos] = vec
            self._matrix = np.vstack(rows)
        return len(chunks)

    def search(self, query: str, k: int = 5, ticker: Optional[str] = None) -> List[Tuple[Chunk, float]]:
        with self._lock:
            if self._matrix is None:
                return []
            chunks, matrix = list(self._chunks), self._matrix
        scores = matrix @ self._embedder.embed([query])[0]
        if ticker:
            mask = np.array([c.ticker == ticker.upper() for c in chunks])
            scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(chunks[i], float(scores[i])) for i in order if np.isfinite(scores[i]) and scores[i] > 0]

    def tickers(self) -> List[str]:
        with self._lock:
            return sorted({c.ticker for c in self._chunks})
