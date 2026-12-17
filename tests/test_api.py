from app import sources
from app.models import Document

DOCS = [
    {
        "ticker": "NVDA",
        "title": "Nvidia beats estimates on data center demand",
        "text": "Nvidia reported record data center revenue driven by AI accelerator demand. "
        "Gross margin expanded and guidance was raised for next quarter.",
        "source": "test-wire",
    },
    {
        "ticker": "NVDA",
        "title": "Export rules weigh on Nvidia China sales",
        "text": "New export restrictions could cut Nvidia's China revenue, analysts said.",
        "source": "test-wire",
    },
]


def test_health_and_ingest(client):
    assert client.get("/health").json()["chunks"] == 0
    r = client.post("/documents", json={"documents": DOCS})
    assert r.status_code == 200
    assert r.json()["documents"] == 2
    health = client.get("/health").json()
    assert health["chunks"] >= 2 and health["tickers"] == ["NVDA"]


def test_ask_returns_grounded_answer_with_citations(client):
    client.post("/documents", json={"documents": DOCS})
    r = client.post("/ask", json={"question": "What drove data center revenue?", "ticker": "NVDA"})
    assert r.status_code == 200
    body = r.json()
    assert body["citations"]
    assert body["citations"][0]["title"] == DOCS[0]["title"]
    assert "data center" in body["answer"].lower()


def test_ask_with_empty_index(client):
    r = client.post("/ask", json={"question": "anything new?"})
    assert r.status_code == 200
    assert r.json()["citations"] == []


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "x"}).status_code == 422


def test_sentiment_endpoint(client, monkeypatch):
    monkeypatch.setattr(sources, "fetch_news", lambda t: [Document(**d) for d in DOCS])
    r = client.get("/tickers/nvda/sentiment")
    assert r.status_code == 200
    body = r.json()
    assert body["ticker"] == "NVDA"
    labels = {h["title"]: h["label"] for h in body["headlines"]}
    assert labels[DOCS[0]["title"]] == "bullish"
    assert -1 <= body["overall_score"] <= 1


def test_data_source_errors_become_502(client, monkeypatch):
    def boom(*_):
        raise sources.DataSourceError("upstream down")

    monkeypatch.setattr(sources, "fetch_closes", boom)
    r = client.get("/tickers/AAPL/stats")
    assert r.status_code == 502
    assert r.json()["detail"] == "upstream down"
