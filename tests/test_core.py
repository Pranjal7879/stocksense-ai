import math

import pytest

from app.chunking import chunk_document, split_text
from app.models import Chunk, Document
from app.sources import price_stats, rsi
from app.vectorstore import HashingEmbedder, VectorStore


def test_split_text_respects_size_and_keeps_all_words():
    text = " ".join(f"Sentence number {i} talks about revenue." for i in range(40))
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    joined = " ".join(chunks)
    for i in range(40):
        assert f"number {i} " in joined


def test_split_text_hard_splits_long_sentence():
    chunks = split_text("x" * 1000, chunk_size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)
    assert sum(len(c) for c in chunks) >= 1000


@pytest.mark.parametrize("size,overlap", [(0, 0), (100, 100), (100, -1)])
def test_split_text_rejects_bad_params(size, overlap):
    with pytest.raises(ValueError):
        split_text("hello", size, overlap)


def test_chunk_ids_are_stable_and_ticker_uppercased():
    doc = Document(ticker="aapl", title="t", text="One. Two. Three.")
    a, b = chunk_document(doc, 100, 10), chunk_document(doc, 100, 10)
    assert [c.id for c in a] == [c.id for c in b]
    assert a[0].ticker == "AAPL"


def _chunk(i, ticker, text):
    return Chunk(id=str(i), ticker=ticker, title=f"doc {i}", text=text, source="test")


def test_vector_search_ranks_relevant_chunk_first_and_filters_ticker():
    store = VectorStore(HashingEmbedder(512))
    store.add(
        [
            _chunk(1, "AAPL", "Apple iPhone sales grew strongly in China this quarter"),
            _chunk(2, "AAPL", "Apple faces an antitrust lawsuit over the App Store"),
            _chunk(3, "TSLA", "Tesla deliveries fell as EV demand cooled"),
        ]
    )
    hits = store.search("iPhone sales in China", k=2)
    assert hits[0][0].id == "1"
    tsla = store.search("deliveries demand", ticker="tsla")
    assert [c.id for c, _ in tsla] == ["3"]
    assert store.tickers() == ["AAPL", "TSLA"]


def test_vector_store_replaces_duplicate_ids():
    store = VectorStore(HashingEmbedder(64))
    store.add([_chunk(1, "A", "old text")])
    store.add([_chunk(1, "A", "new text")])
    assert len(store) == 1
    assert store.search("new text")[0][0].text == "new text"


def test_rsi_extremes():
    assert rsi(list(range(1, 40))) == 100.0
    assert rsi(list(range(40, 1, -1))) == pytest.approx(0.0, abs=1e-9)


def test_price_stats():
    closes = [100 + i for i in range(40)]
    s = price_stats("msft", closes)
    assert s.ticker == "MSFT"
    assert s.last_close == 139
    assert s.change_pct_1d == round((139 / 138 - 1) * 100, 2)
    assert s.change_pct_30d == round((139 / 109 - 1) * 100, 2)
    assert s.sma_20 == sum(closes[-20:]) / 20
    assert s.volatility_30d > 0 and not math.isnan(s.volatility_30d)
