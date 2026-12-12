"""Cross-encoder reranking on top of any retriever."""

from collections.abc import Iterable
from functools import lru_cache
from typing import Any, Protocol

from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.config import get_settings
from app.retrieval.embeddings import model_cache_dir
from app.retrieval.hybrid import Mode, build_retriever


class CrossEncoder(Protocol):
    def rerank(
        self, query: str, documents: Iterable[str], batch_size: int = ...
    ) -> Iterable[float]: ...


@lru_cache
def cross_encoder(name: str) -> TextCrossEncoder:
    return TextCrossEncoder(name, cache_dir=model_cache_dir())


def passage_text(doc: Document) -> str:
    """Same title + text layout that was embedded at index time."""
    title = doc.metadata.get("title")
    return f"{title}\n{doc.page_content}" if title else doc.page_content


def rerank(
    model: CrossEncoder, query: str, docs: list[Document], depth: int, batch_size: int = 16
) -> list[Document]:
    """Reorder the first `depth` docs by cross-encoder score; the rest keep their order below.

    Every doc records its `retrieval_rank` (1-based rank before reranking). Docs past
    `depth` have a `rerank_score` of None.
    """
    head = docs[:depth]
    scores: list[float | None] = []
    if head:
        texts = [passage_text(d) for d in head]
        scores = [float(s) for s in model.rerank(query, texts, batch_size=batch_size)]
    order = sorted(range(len(head)), key=lambda i: scores[i], reverse=True)
    order += range(len(head), len(docs))
    scores += [None] * (len(docs) - len(head))
    return [
        Document(
            page_content=docs[i].page_content,
            metadata={**docs[i].metadata, "retrieval_rank": i + 1, "rerank_score": scores[i]},
        )
        for i in order
    ]


class RerankRetriever(BaseRetriever):
    """Runs `base`, then reranks its top `depth` results."""

    base: BaseRetriever
    model: Any  # CrossEncoder; pydantic can't validate a plain Protocol
    depth: int = 50

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        docs = self.base.invoke(query, config={"callbacks": run_manager.get_child()})
        return rerank(self.model, query, docs, self.depth)


def build_rerank_retriever(
    mode: Mode = Mode.HYBRID, depth: int | None = None, model: str | None = None
) -> RerankRetriever:
    s = get_settings()
    return RerankRetriever(
        base=build_retriever(mode),
        model=cross_encoder(model or s.rerank_model),
        depth=depth or s.rerank_depth,
    )
