from types import SimpleNamespace

import numpy as np
from qdrant_client import QdrantClient

from app.data.chunking import Chunk
from app.indexing import DENSE, SPARSE, ensure_collection, index_chunks, point_id


class FakeDense:
    def embed(self, documents, batch_size=256):
        return [np.array([1.0, float(len(d)), 0.5]) for d in documents]


class FakeSparse:
    def embed(self, documents, batch_size=256):
        return [SimpleNamespace(indices=np.array([1, 7]), values=np.array([0.3, 0.9]))] * len(
            list(documents)
        )


def _chunks(n):
    return [Chunk(f"d{i}-0", f"d{i}", f"Title {i}", f"text {i}", 0) for i in range(n)]


def test_index_chunks_writes_both_vectors_and_langchain_payload():
    client = QdrantClient(":memory:")
    ensure_collection(client, "t", dim=3)
    assert index_chunks(client, "t", _chunks(5), FakeDense(), FakeSparse(), batch_size=2) == 5
    assert client.count("t").count == 5

    [point] = client.retrieve("t", [point_id("d3-0")], with_vectors=True)
    assert point.payload["page_content"] == "text 3"
    assert point.payload["metadata"]["doc_id"] == "d3"
    assert set(point.vector) == {DENSE, SPARSE}


def test_reindex_is_idempotent_and_recreate_clears():
    client = QdrantClient(":memory:")
    ensure_collection(client, "t", dim=3)
    index_chunks(client, "t", _chunks(3), FakeDense(), FakeSparse())
    index_chunks(client, "t", _chunks(3), FakeDense(), FakeSparse())
    assert client.count("t").count == 3  # deterministic ids -> upsert, no duplicates

    ensure_collection(client, "t", dim=3, recreate=True)
    assert client.count("t").count == 0
