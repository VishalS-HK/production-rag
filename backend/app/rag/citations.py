"""Numbered sources for the prompt, and validation of the [n] markers in the answer."""

import re

from langchain_core.documents import Document

MARKER = re.compile(r"\s?\[(\d+(?:\s*,\s*\d+)*)\]")


def top_sources(chunks: list[Document], k: int) -> list[Document]:
    """The `k` best papers, each ranked by its best chunk and holding all its retrieved text."""
    by_doc: dict[str, list[Document]] = {}
    for chunk in chunks:
        by_doc.setdefault(chunk.metadata["doc_id"], []).append(chunk)
    sources = []
    for group in list(by_doc.values())[:k]:
        ordered = sorted(group, key=lambda c: c.metadata["position"])
        text = "\n".join(c.page_content for c in ordered)
        sources.append(Document(page_content=text, metadata=group[0].metadata))
    return sources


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
