"""Application settings, loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=BACKEND_DIR.parent / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Qdrant
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "scifact"

    # Data
    data_dir: Path = BACKEND_DIR / "data"
    dataset: str = "scifact"
    results_dir: Path = BACKEND_DIR.parent / "eval" / "results"

    # Retrieval defaults
    dense_model: str = "BAAI/bge-small-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    # Reranking did not beat plain hybrid on SciFact (see eval/results), so it is opt-in.
    # These defaults are the fastest of the configs evaluated.
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    rerank_depth: int = 20
    retrieve_k: int = 50
    rrf_k: int = 60
    final_k: int = 5

    # LLM
    anthropic_api_key: SecretStr | None = None
    transform_model: str = "claude-haiku-5-5"
    answer_model: str = "claude-sonnet-5-5"
    judge_model: str = "claude-opus-5-5"  # evals only; not the model that wrote the answers

    # API
    cors_origins: list[str] = ["http://localhost:5173"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
