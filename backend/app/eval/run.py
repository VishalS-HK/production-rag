"""Run retrieval configs over a BEIR test split and save metrics + latency as JSON.

Usage: `uv run python -m app.eval.run [--configs dense bm25 hybrid] [--limit N]`
"""

import argparse
import json
import statistics
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.runnables import Runnable

from app.config import get_settings
from app.data.beir import BeirDataset, load_dataset
from app.eval.metrics import METRICS, doc_ranking, evaluate_rankings
from app.llm import transform_llm
from app.retrieval.hybrid import Mode, build_retriever
from app.retrieval.rerank import build_rerank_retriever
from app.retrieval.transforms import Transform, build_transform_retriever

MINILM = "Xenova/ms-marco-MiniLM-L-6-v2"
BGE = "BAAI/bge-reranker-base"

# name -> factory for a Runnable that maps a query string to ranked chunks.
CONFIGS: dict[str, Callable[[], Runnable]] = {
    "dense": lambda: build_retriever(Mode.DENSE),
    "bm25": lambda: build_retriever(Mode.BM25),
    "hybrid": lambda: build_retriever(Mode.HYBRID),
    "hybrid+minilm@20": lambda: build_rerank_retriever(depth=20, model=MINILM),
    "hybrid+minilm@50": lambda: build_rerank_retriever(depth=50, model=MINILM),
    "hybrid+bge@20": lambda: build_rerank_retriever(depth=20, model=BGE),
    "hybrid+bge@50": lambda: build_rerank_retriever(depth=50, model=BGE),
    "rewrite+hybrid": lambda: build_transform_retriever(Transform.REWRITE),
    "multi+hybrid": lambda: build_transform_retriever(Transform.MULTI_QUERY),
    "hyde+hybrid": lambda: build_transform_retriever(Transform.HYDE),
}
# Reranking is slow on CPU and transforms call a paid API, so those only run when named.
DEFAULT_CONFIGS = ["dense", "bm25", "hybrid"]


def run_config(name: str, pipeline: Runnable, ds: BeirDataset, limit: int | None = None) -> dict:
    queries = list(ds.eval_queries.items())[:limit]
    pipeline.invoke(queries[0][1])  # warm up models so latency isn't skewed
    rankings: dict[str, list[str]] = {}
    latencies: list[float] = []
    for qid, query in queries:
        t0 = time.perf_counter()
        chunks = pipeline.invoke(query)
        latencies.append((time.perf_counter() - t0) * 1000)
        rankings[qid] = doc_ranking(chunks)

    metrics, per_query = evaluate_rankings(ds.qrels, rankings)
    latencies.sort()
    return {
        "config": name,
        "n_queries": len(queries),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "metrics": metrics,
        "latency_ms": {
            "p50": round(statistics.median(latencies), 1),
            "p95": round(latencies[int(0.95 * (len(latencies) - 1))], 1),
            "mean": round(statistics.fmean(latencies), 1),
        },
        "per_query": {
            qid: {
                "query": ds.queries[qid],
                "ndcg@10": round(per_query[qid], 4),
                "relevant": sorted(ds.qrels[qid]),
                "top10": rankings[qid][:10],
            }
            for qid in rankings
        },
    }


def save(result: dict, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['config']}.json"
    path.write_text(json.dumps(result, indent=2))
    return path


def print_table(results: list[dict]) -> None:
    cols = METRICS + ["p50 ms"]
    print(f"\n{'config':<12}" + "".join(f"{c:>11}" for c in cols))
    for r in results:
        values = [r["metrics"][m] for m in METRICS] + [r["latency_ms"]["p50"]]
        print(f"{r['config']:<12}" + "".join(f"{v:>11}" for v in values))


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval configs.")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=DEFAULT_CONFIGS)
    parser.add_argument("--limit", type=int, default=None, help="evaluate first N queries only")
    args = parser.parse_args()

    s = get_settings()
    ds = load_dataset(s.dataset, s.data_dir)
    results = []
    for name in args.configs:
        print(f"Evaluating {name} ...", flush=True)
        transform_llm().calls.clear()
        result = run_config(name, CONFIGS[name](), ds, args.limit)
        if calls := transform_llm().calls:
            # Latency only includes the LLM for live calls, so record how many were cached.
            result["llm_calls"] = dict(calls)
        print(f"  saved {save(result, s.results_dir / s.dataset)}")
        results.append(result)
        if "llm_calls" in result:
            print(f"  llm calls: {result['llm_calls']}")
    print_table(results)


if __name__ == "__main__":
    main()
