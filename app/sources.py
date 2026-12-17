"""Market data: news headlines and price history via yfinance, plus indicators.

yfinance is an optional dependency, imported lazily. The indicator maths works
on any price series, so it is tested without network access.
"""

from datetime import datetime, timezone
from typing import List, Sequence

import numpy as np

from app.models import Document, PriceStats


class DataSourceError(RuntimeError):
    pass


def _yf():
    try:
        import yfinance
    except ImportError as e:  # pragma: no cover - depends on environment
        raise DataSourceError("yfinance is not installed: pip install yfinance") from e
    return yfinance


def fetch_news(ticker: str, limit: int = 20) -> List[Document]:
    """Recent headlines for ``ticker``. Handles both old and new yfinance news shapes."""
    try:
        raw = _yf().Ticker(ticker).news or []
    except Exception as e:  # yfinance raises many unrelated exception types
        raise DataSourceError(f"could not fetch news for {ticker}: {e}") from e

    docs = []
    for item in raw[:limit]:
        content = item.get("content", item)
        title = content.get("title")
        if not title:
            continue
        summary = content.get("summary") or content.get("description") or ""
        url = (content.get("canonicalUrl") or {}).get("url") or content.get("link")
        published = None
        if content.get("pubDate"):
            published = datetime.fromisoformat(content["pubDate"].replace("Z", "+00:00"))
        elif item.get("providerPublishTime"):
            published = datetime.fromtimestamp(item["providerPublishTime"], tz=timezone.utc)
        provider = (content.get("provider") or {}).get("displayName") or item.get("publisher") or "yahoo"
        docs.append(
            Document(
                ticker=ticker.upper(),
                title=title,
                text=f"{title}. {summary}".strip(),
                source=provider,
                url=url,
                published_at=published,
            )
        )
    return docs


def fetch_closes(ticker: str, period: str = "3mo") -> List[float]:
    try:
        hist = _yf().Ticker(ticker).history(period=period)
    except Exception as e:
        raise DataSourceError(f"could not fetch prices for {ticker}: {e}") from e
    closes = [float(x) for x in hist["Close"].dropna().tolist()] if len(hist) else []
    if len(closes) < 31:
        raise DataSourceError(f"not enough price history for {ticker}")
    return closes


def rsi(closes: Sequence[float], period: int = 14) -> float:
    """Wilder's relative strength index of the last value in ``closes``."""
    prices = np.asarray(closes, dtype=float)
    if len(prices) <= period:
        raise ValueError("need more prices than the RSI period")
    deltas = np.diff(prices)
    gains, losses = np.clip(deltas, 0, None), np.clip(-deltas, 0, None)
    avg_gain, avg_loss = gains[:period].mean(), losses[:period].mean()
    for g, l in zip(gains[period:], losses[period:]):
        avg_gain = (avg_gain * (period - 1) + g) / period
        avg_loss = (avg_loss * (period - 1) + l) / period
    if avg_loss == 0:
        return 100.0
    return float(100 - 100 / (1 + avg_gain / avg_loss))


def price_stats(ticker: str, closes: Sequence[float]) -> PriceStats:
    prices = np.asarray(closes, dtype=float)
    if len(prices) < 31:
        raise ValueError("need at least 31 closes")
    returns = np.diff(prices[-31:]) / prices[-31:-1]
    return PriceStats(
        ticker=ticker.upper(),
        last_close=round(float(prices[-1]), 4),
        change_pct_1d=round(float((prices[-1] / prices[-2] - 1) * 100), 2),
        change_pct_30d=round(float((prices[-1] / prices[-31] - 1) * 100), 2),
        volatility_30d=round(float(returns.std(ddof=1) * np.sqrt(252) * 100), 2),
        sma_20=round(float(prices[-20:].mean()), 4),
        rsi_14=round(rsi(prices), 2),
    )
