"""Application settings, read from environment variables (and an optional .env file)."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="STOCKSENSE_", extra="ignore")

    # "claude" calls the Anthropic API; "fake" is a deterministic offline provider for tests/demos.
    llm_provider: str = "claude"
    claude_model: str = "claude-opus-5-5"
    answer_effort: str = "medium"
    sentiment_effort: str = "low"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    embedding_dim: int = 1024


@lru_cache
def get_settings() -> Settings:
    return Settings()
