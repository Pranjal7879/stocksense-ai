import pytest
from fastapi.testclient import TestClient

from app import main
from app.config import Settings
from app.llm import FakeLLM
from app.service import StockSenseService
from app.vectorstore import HashingEmbedder, VectorStore


@pytest.fixture
def service() -> StockSenseService:
    settings = Settings(llm_provider="fake", chunk_size=300, chunk_overlap=50)
    return StockSenseService(settings, VectorStore(HashingEmbedder(512)), FakeLLM())


@pytest.fixture
def client(service):
    main.app.dependency_overrides[main.get_service] = lambda: service
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()
