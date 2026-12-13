"""Numbered sources for the prompt, and validation of the [n] markers in the answer."""

import re

from langchain_core.documents import Document

MARKER = re.compile(r"\s?\[(\d+(?:\s*,\s*\d+)*)\]")


def merge_chunks(chunks: list[Document]) -> str:
    """Join a paper's chunks in reading order, without repeating the text neighbours share."""
    ordered = sorted(chunks, key=lambda c: c.metadata["position"])
    text = ordered[0].page_content
    for prev, chunk in zip(ordered, ordered[1:], strict=False):
        new = chunk.page_content
        if chunk.metadata["position"] != prev.metadata["position"] + 1:
            text += f" […] {new.lstrip('. ')}"  # a chunk in between was not retrieved
            continue
        shared = next((n for n in range(len(new), 0, -1) if text.endswith(new[:n])), 0)
        glue = "" if shared or new.startswith(".") else " "
        text += glue + new[shared:]
    return text.lstrip(". ")


def top_sources(chunks: list[Document], k: int) -> list[Document]:
    """The `k` best papers, each ranked by its best chunk and holding all its retrieved text."""
    by_doc: dict[str, list[Document]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.metadata["doc_id"], []).append(chunk)
    return [
        Document(page_content=merge_chunks(group), metadata=group[0].metadata)
        for group in list(by_doc.values())[:k]
    ]


def format_sources(sources: list[Document]) -> str:
    return "\n\n".join(
        f'<source id="{i}">\n{d.metadata["title"]}\n{d.page_content}\n</source>'
        for i, d in enumerate(sources, start=1)
    )


def check_citations(answer: str, n_sources: int) -> tuple[str, list[int]]:
    """Drop markers that point to no source. Returns the answer and the source numbers cited."""
    cited: set[int] = set()

    def fix(match: re.Match) -> str:
        valid = [n for n in map(int, match[1].split(",")) if 1 <= n <= n_sources]
        cited.update(valid)
        space = " " if match[0][0].isspace() and valid else ""
        return space + "".join(f"[{n}]" for n in valid)

    return MARKER.sub(fix, answer), sorted(cited)
