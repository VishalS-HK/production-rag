"""Dense, BM25 and hybrid (RRF) retrievers over the same Qdrant collection."""

from enum import StrEnum

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from qdrant_client import QdrantClient

from app.config import get_settings
from app.indexing import DENSE, SPARSE
from app.retrieval.embeddings import langchain_dense, langchain_sparse


class Mode(StrEnum):
    DENSE = "dense"
    BM25 = "bm25"
    HYBRID = "hybrid"


def rrf_fuse(ranked_lists: dict[str, list[Document]], k: int = 60) -> list[Document]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank).
    Each fused doc records its rank in every source list (None if absent)."""
    scores: dict[str, float] = {}
    docs: dict[str, Document] = {}
    ranks: dict[str, dict[str, int | None]] = {}
    for source, ranked in ranked_lists.items():
        for rank, doc in enumerate(ranked, start=1):
            cid = doc.metadata["chunk_id"]
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            docs.setdefault(cid, doc)
            ranks.setdefault(cid, dict.fromkeys(ranked_lists))[source] = rank
    fused = sorted(scores, key=scores.get, reverse=True)
    return [
        Document(
            page_content=docs[cid].page_content,
            metadata={**docs[cid].metadata, "score": scores[cid], "ranks": ranks[cid]},
        )
        for cid in fused
    ]


class QdrantRetriever(BaseRetriever):
    """Retrieves top-k chunks. Hybrid pulls `candidates` from each method, then fuses."""

    dense_store: QdrantVectorStore
    sparse_store: QdrantVectorStore
    mode: Mode = Mode.HYBRID
    k: int = 50
    candidates: int = 100
    rrf_k: int = 60

    def _search(self, store: QdrantVectorStore, query: str, k: int, source: str) -> list[Document]:
        hits = store.similarity_search_with_score(query, k=k)
        return [
            Document(
                page_content=d.page_content,
                metadata={**d.metadata, "score": s, "ranks": {source: i}},
            )
            for i, (d, s) in enumerate(hits, start=1)
        ]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        if self.mode is Mode.DENSE:
            return self._search(self.dense_store, query, self.k, "dense")
        if self.mode is Mode.BM25:
            return self._search(self.sparse_store, query, self.k, "bm25")
        return self.hybrid_search(query)

    def hybrid_search(self, query: str, dense_query: str | None = None) -> list[Document]:
        """Fuse dense and BM25 results; `dense_query` overrides the text that gets embedded."""
        lists = {
            "dense": self._search(self.dense_store, dense_query or query, self.candidates, "dense"),
            "bm25": self._search(self.sparse_store, query, self.candidates, "bm25"),
        }
        return rrf_fuse(lists, k=self.rrf_k)[: self.k]


def build_retriever(mode: Mode = Mode.HYBRID, k: int | None = None) -> QdrantRetriever:
    s = get_settings()
    client = QdrantClient(url=s.qdrant_url, timeout=30)
    common = dict(
        client=client,
        collection_name=s.qdrant_collection,
        vector_name=DENSE,
        sparse_vector_name=SPARSE,
    )
    dense = QdrantVectorStore(
        embedding=langchain_dense(s.dense_model), retrieval_mode=RetrievalMode.DENSE, **common
    )
    sparse = QdrantVectorStore(
        sparse_embedding=langchain_sparse(s.sparse_model),
        retrieval_mode=RetrievalMode.SPARSE,
        **common,
    )
    return QdrantRetriever(
        dense_store=dense, sparse_store=sparse, mode=mode, k=k or s.retrieve_k, rrf_k=s.rrf_k
    )
