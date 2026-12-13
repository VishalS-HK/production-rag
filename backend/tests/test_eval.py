import json

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.data.beir import BeirDataset
from app.data.beir import Document as BeirDoc
from app.eval.metrics import doc_ranking, evaluate_rankings
from app.eval.run import run_config, save
from app.eval.significance import paired_p_value


def _chunk(doc_id, i=0):
    return Document(page_content="x", metadata={"doc_id": doc_id, "chunk_id": f"{doc_id}-{i}"})


def test_doc_ranking_keeps_best_chunk_position():
    chunks = [_chunk("a"), _chunk("b"), _chunk("a", 1), _chunk("c")]
    assert doc_ranking(chunks) == ["a", "b", "c"]


def test_evaluate_rankings_matches_hand_computed_values():
    qrels = {"q1": {"a": 1}, "q2": {"c": 1}, "q3": {"z": 1}}
    rankings = {"q1": ["a", "b"], "q2": ["b", "c"], "q3": []}
    means, per_query = evaluate_rankings(qrels, rankings)
    assert per_query["q1"] == 1.0 and per_query["q3"] == 0.0
    assert means["mrr@10"] == pytest.approx((1 + 0.5 + 0) / 3, abs=1e-4)
    assert means["recall@10"] == pytest.approx(2 / 3, abs=1e-4)


def test_run_config_reports_metrics_latency_and_per_query(tmp_path):
    ds = BeirDataset(
        corpus={d: BeirDoc(d, "", "") for d in "abc"},
        queries={"q1": "find a", "q2": "find c", "q3": "unjudged"},
        qrels={"q1": {"a": 1}, "q2": {"c": 1}},
    )
    fake = RunnableLambda(lambda q: [_chunk(q[-1]), _chunk("b")])
    result = run_config("fake", fake, ds)

    assert result["n_queries"] == 2  # unjudged query excluded
    assert result["metrics"]["ndcg@10"] == 1.0
    assert set(result["latency_ms"]) == {"p50", "p95", "mean"}
    assert result["per_query"]["q2"]["top10"] == ["c", "b"]

    path = save(result, tmp_path)
    assert json.loads(path.read_text())["config"] == "fake"


def test_paired_p_value_separates_consistent_gaps_from_noise():
    base = [0.5] * 20
    assert paired_p_value([0.6] * 20, base) < 0.01
    assert paired_p_value([0.6, 0.4] * 10, base) == 1.0
    assert paired_p_value(base, base) == 1.0
