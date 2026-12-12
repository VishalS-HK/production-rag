"""Shared fastembed models, cached in the project (not the OS temp dir)."""

from functools import lru_cache

from fastembed import SparseTextEmbedding, TextEmbedding
from langchain_core.embeddings import Embeddings
from langchain_qdrant import FastEmbedSparse

from app.config import get_settings


def model_cache_dir() -> str:
    path = get_settings().data_dir / "models"
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


@lru_cache
def dense_model(name: str) -> TextEmbedding:
    return TextEmbedding(name, cache_dir=model_cache_dir())


@lru_cache
def sparse_model(name: str) -> SparseTextEmbedding:
    return SparseTextEmbedding(name, cache_dir=model_cache_dir())


class FastEmbedDense(Embeddings):
    """LangChain `Embeddings` adapter over a fastembed dense model."""

    def __init__(self, name: str):
        self.model = dense_model(name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self.model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(text))).tolist()


@lru_cache
def langchain_dense(name: str) -> FastEmbedDense:
    return FastEmbedDense(name)


@lru_cache
def langchain_sparse(name: str) -> FastEmbedSparse:
    return FastEmbedSparse(model_name=name, cache_dir=model_cache_dir())
