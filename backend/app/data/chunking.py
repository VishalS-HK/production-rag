"""Split documents into overlapping chunks that keep a pointer to their source doc."""

from collections.abc import Iterable
from dataclasses import dataclass

from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.data.beir import Document


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    position: int


def chunk_documents(
    docs: Iterable[Document], chunk_size: int = 1000, chunk_overlap: int = 150
) -> list[Chunk]:
    """Chunk each document. The title is kept separately so every chunk can be
    embedded with it as context, while `doc_id` lets eval map chunks back to qrels."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for doc in docs:
        pieces = splitter.split_text(doc.text) if doc.text.strip() else [doc.title]
        for i, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-{i}",
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=piece,
                    position=i,
                )
            )
    return chunks
