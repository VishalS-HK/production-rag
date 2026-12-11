"""Index chunks into Qdrant with a dense (bge) and a sparse (BM25) named vector.

Payload uses LangChain's `page_content` / `metadata` layout so `QdrantVectorStore`
can read the collection directly. Run: `uv run python -m app.indexing --recreate`.
"""

import argparse
import time
import uuid
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Protocol

from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from app.config import get_settings
from app.data.beir import load_dataset
from app.data.chunking import Chunk, chunk_documents

DENSE = "dense"
SPARSE = "sparse"


class Embedder(Protocol):
    def embed(self, documents: Iterable[str], batch_size: int = ...) -> Iterable: ...


@lru_cache
def dense_embedder(model: str) -> TextEmbedding:
    return TextEmbedding(model)


@lru_cache
def sparse_embedder(model: str) -> SparseTextEmbedding:
    return SparseTextEmbedding(model)


def point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def chunk_text(chunk: Chunk) -> str:
    """Text that gets embedded: the title gives each chunk its document context."""
    return f"{chunk.title}\n{chunk.text}" if chunk.title else chunk.text


def ensure_collection(client: QdrantClient, name: str, dim: int, recreate: bool = False) -> None:
    if client.collection_exists(name):
        if not recreate:
            return
        client.delete_collection(name)
    client.create_collection(
        name,
        vectors_config={DENSE: models.VectorParams(size=dim, distance=models.Distance.COSINE)},
        # BM25 needs Qdrant to apply IDF at query time.
        sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )


def index_chunks(
    client: QdrantClient,
    collection: str,
    chunks: Sequence[Chunk],
    dense: Embedder,
    sparse: Embedder,
    batch_size: int = 256,
) -> int:
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        texts = [chunk_text(c) for c in batch]
        dense_vecs = list(dense.embed(texts, batch_size=batch_size))
        sparse_vecs = list(sparse.embed(texts, batch_size=batch_size))
        points = [
            models.PointStruct(
                id=point_id(c.chunk_id),
                vector={
                    DENSE: list(map(float, d)),
                    SPARSE: models.SparseVector(
                        indices=s.indices.tolist(), values=s.values.tolist()
                    ),
                },
                payload={
                    "page_content": c.text,
                    "metadata": {
                        "chunk_id": c.chunk_id,
                        "doc_id": c.doc_id,
                        "title": c.title,
                        "position": c.position,
                    },
                },
            )
            for c, d, s in zip(batch, dense_vecs, sparse_vecs, strict=True)
        ]
        client.upsert(collection, points=points, wait=True)
        print(f"  indexed {min(start + batch_size, len(chunks))}/{len(chunks)}", flush=True)
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk and index a BEIR corpus into Qdrant.")
    parser.add_argument("--recreate", action="store_true", help="drop and rebuild the collection")
    parser.add_argument("--limit", type=int, default=None, help="index only the first N docs")
    args = parser.parse_args()

    s = get_settings()
    ds = load_dataset(s.dataset, s.data_dir)
    docs = list(ds.corpus.values())[: args.limit]
    chunks = chunk_documents(docs)

    dense = dense_embedder(s.dense_model)
    dim = len(next(iter(dense.embed(["probe"]))))
    client = QdrantClient(url=s.qdrant_url, timeout=60)
    ensure_collection(client, s.qdrant_collection, dim, recreate=args.recreate)

    t0 = time.perf_counter()
    print(f"Indexing {len(chunks)} chunks from {len(docs)} docs into '{s.qdrant_collection}'")
    index_chunks(client, s.qdrant_collection, chunks, dense, sparse_embedder(s.sparse_model))
    count = client.count(s.qdrant_collection).count
    print(f"Done in {time.perf_counter() - t0:.1f}s, collection has {count} points")


if __name__ == "__main__":
    main()
