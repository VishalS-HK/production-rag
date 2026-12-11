import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, SparseEmbeddings, SparseVector
from qdrant_client import QdrantClient, models

from app.indexing import DENSE, SPARSE, ensure_collection, point_id
from app.retrieval.hybrid import Mode, QdrantRetriever, rrf_fuse

VOCAB = ["aspirin", "fever", "statin", "cholesterol", "heart"]


class BowDense(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [float(w in text.lower()) + 0.01 for w in VOCAB]


class BowSparse(SparseEmbeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        idx = [i for i, w in enumerate(VOCAB) if w in text.lower()]
        return SparseVector(indices=idx, values=[1.0] * len(idx))


def _doc(cid):
    return Document(page_content=cid, metadata={"chunk_id": cid})


def test_rrf_rewards_docs_ranked_by_both_lists():
    fused = rrf_fuse({"dense": [_doc("a"), _doc("b")], "bm25": [_doc("b"), _doc("c")]}, k=60)
    assert [d.metadata["chunk_id"] for d in fused] == ["b", "a", "c"]
    assert fused[0].metadata["score"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].metadata["ranks"] == {"dense": 2, "bm25": 1}
    assert fused[2].metadata["ranks"] == {"dense": None, "bm25": 2}


@pytest.fixture
def retriever():
    client = QdrantClient(":memory:")
    ensure_collection(client, "t", dim=len(VOCAB))
    texts = {"d1": "Aspirin reduces fever", "d2": "Statin lowers cholesterol", "d3": "Heart"}
    dense, sparse = BowDense(), BowSparse()
    client.upsert(
        "t",
        points=[
            models.PointStruct(
                id=point_id(f"{d}-0"),
                vector={
                    DENSE: dense.embed_query(t),
                    SPARSE: models.SparseVector(**sparse.embed_query(t).model_dump()),
                },
                payload={"page_content": t, "metadata": {"chunk_id": f"{d}-0", "doc_id": d}},
            )
            for d, t in texts.items()
        ],
    )
    common = dict(client=client, collection_name="t", vector_name=DENSE, sparse_vector_name=SPARSE)
    return QdrantRetriever(
        dense_store=QdrantVectorStore(
            embedding=dense, retrieval_mode=RetrievalMode.DENSE, **common
        ),
        sparse_store=QdrantVectorStore(
            sparse_embedding=sparse, retrieval_mode=RetrievalMode.SPARSE, **common
        ),
        k=2,
    )


@pytest.mark.parametrize("mode", list(Mode))
def test_every_mode_ranks_the_matching_doc_first(retriever, mode):
    retriever.mode = mode
    docs = retriever.invoke("does a statin help cholesterol?")
    assert docs[0].metadata["doc_id"] == "d2"
    assert len(docs) <= 2


def test_hybrid_reports_rank_from_each_method(retriever):
    retriever.mode = Mode.HYBRID
    top = retriever.invoke("aspirin for fever")[0]
    assert top.metadata["doc_id"] == "d1"
    assert top.metadata["ranks"] == {"dense": 1, "bm25": 1}
