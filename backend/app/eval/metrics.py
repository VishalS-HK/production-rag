"""Retrieval metrics (via ranx) at document level: chunk hits are collapsed to doc ids."""

from collections.abc import Sequence

from langchain_core.documents import Document
from ranx import Qrels, Run, evaluate

METRICS = ["ndcg@10", "mrr@10", "recall@5", "recall@10", "recall@50"]


def doc_ranking(chunks: Sequence[Document]) -> list[str]:
    """Ordered, de-duplicated doc ids: a doc ranks where its best chunk ranks."""
    seen: dict[str, None] = {}
    for chunk in chunks:
        seen.setdefault(chunk.metadata["doc_id"], None)
    return list(seen)


def evaluate_rankings(
    qrels: dict[str, dict[str, int]], rankings: dict[str, list[str]]
) -> tuple[dict[str, float], dict[str, float]]:
    """Return (mean metrics, per-query nDCG@10). Rank r gets score 1/r, so order is kept."""
    run = {
        qid: {doc: 1.0 / r for r, doc in enumerate(docs, start=1)} or {"__none__": 0.0}
        for qid, docs in rankings.items()
    }
    qrels = {qid: rel for qid, rel in qrels.items() if qid in rankings}
    ranx_run = Run(run)
    means = evaluate(Qrels(qrels), ranx_run, METRICS)
    per_query = {qid: float(s) for qid, s in ranx_run.scores["ndcg@10"].items()}
    return {m: round(float(v), 4) for m, v in means.items()}, per_query
