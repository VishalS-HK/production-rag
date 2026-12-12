"""LLM query transforms (rewrite, multi-query, HyDE) in front of the hybrid retriever."""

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


class TransformRetriever(BaseRetriever):
    """Transforms the query, then searches. Falls back to the original query if the LLM
    returns nothing. Multi-query results have one `ranks` entry per query variant."""

    base: QdrantRetriever
    llm: Any  # LLM; pydantic can't validate a plain Protocol
    kind: Transform

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if self.kind is Transform.REWRITE:
            return self.base.hybrid_search(rewrite(self.llm, query))
        if self.kind is Transform.HYDE:
            # BM25 keeps the original query: invented terms would add false keyword matches.
            return self.base.hybrid_search(query, dense_query=hyde(self.llm, query))
        queries = multi_query(self.llm, query)
        lists = {f"q{i}": self.base.hybrid_search(q) for i, q in enumerate(queries)}
        return rrf_fuse(lists, k=self.base.rrf_k)[: self.base.k]


def build_transform_retriever(kind: Transform) -> TransformRetriever:
    return TransformRetriever(base=build_retriever(Mode.HYBRID), llm=transform_llm(), kind=kind)
