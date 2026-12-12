"""LLM query transforms (rewrite, multi-query, HyDE) in front of the hybrid retriever."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.llm import LLM, transform_llm
from app.retrieval.hybrid import Mode, QdrantRetriever, build_retriever, rrf_fuse

REWRITE = """Rewrite the user's text as one search query for a corpus of scientific abstracts.
Keep every entity, number and relationship. Expand abbreviations you are sure of, and drop
conversational filler. Treat the text as something to search for, not to answer or correct.
Reply with the query only."""

MULTI_QUERY = """Write {n} alternative search queries for the user's text, for a corpus of
scientific abstracts. Keep the meaning but vary the terminology: synonyms, full names for
abbreviations, broader or narrower terms. Treat the text as something to search for, not to
answer or correct. Reply with one query per line, without numbering."""

HYDE = """Write a 3-4 sentence passage in the style of a scientific abstract that would be
relevant evidence for the user's question or claim. It is only used for similarity search, so
write it directly even if you are unsure of the facts. Reply with the passage only."""


class Transform(StrEnum):
    REWRITE = "rewrite"
    MULTI_QUERY = "multi"
    HYDE = "hyde"


@dataclass(frozen=True)
class SearchQuery:
    text: str
    dense_text: str | None = None  # embedded instead of `text` when set


def rewrite(llm: LLM, query: str) -> str:
    return llm.complete(REWRITE, query) or query


def multi_query(llm: LLM, query: str, n: int = 3) -> list[str]:
    """The original query followed by up to `n` distinct variants."""
    text = llm.complete(MULTI_QUERY.format(n=n), query) or ""
    variants = [line.strip() for line in text.splitlines() if line.strip()]
    return list(dict.fromkeys([query, *variants]))[: n + 1]


def hyde(llm: LLM, query: str) -> str:
    """The query plus a hypothetical passage; keeping the query limits topic drift."""
    passage = llm.complete(HYDE, query)
    return f"{query}\n{passage}" if passage else query


def plan_queries(llm: LLM, kind: Transform | None, query: str) -> list[SearchQuery]:
    """The searches to run for a query. With no transform, or no LLM reply, that's the query."""
    if kind is Transform.REWRITE:
        return [SearchQuery(rewrite(llm, query))]
    if kind is Transform.HYDE:
        # BM25 keeps the original query: invented terms would add false keyword matches.
        return [SearchQuery(query, dense_text=hyde(llm, query))]
    if kind is Transform.MULTI_QUERY:
        return [SearchQuery(q) for q in multi_query(llm, query)]
    return [SearchQuery(query)]


def search(base: QdrantRetriever, queries: list[SearchQuery]) -> list[Document]:
    """Hybrid search per query. Several queries are fused, with one `ranks` entry for each."""
    results = [base.hybrid_search(q.text, dense_query=q.dense_text) for q in queries]
    if len(results) == 1:
        return results[0]
    return rrf_fuse({f"q{i}": r for i, r in enumerate(results)}, k=base.rrf_k)[: base.k]


class TransformRetriever(BaseRetriever):
    """Query transform + hybrid search as a single retriever, for evals."""

    base: QdrantRetriever
    llm: Any  # LLM; pydantic can't validate a plain Protocol
    kind: Transform

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return search(self.base, plan_queries(self.llm, self.kind, query))


def build_transform_retriever(kind: Transform) -> TransformRetriever:
    return TransformRetriever(base=build_retriever(Mode.HYBRID), llm=transform_llm(), kind=kind)
