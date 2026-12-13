import json

import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.eval.citations import evaluate_query, judge_answer, split_sentences, summarize
from app.rag.graph import DECLINED
from tests.test_transforms import FakeLLM

SOURCES = [Document(page_content=f"text {d}", metadata={"doc_id": d, "title": d}) for d in "abc"]
ANSWER = "Aspirin helps [1][3]. It is cheap."


def _verdict(i, citations, claim=True, full=True):
    cites = [{"source": n, "supports": ok} for n, ok in citations.items()]
    return {"sentence": i, "is_claim": claim, "citations": cites, "fully_supported": full}


def _judge(*verdicts):
    return FakeLLM(json.dumps({"sentences": verdicts}))


GOOD = (_verdict(1, {1: True, 3: False}), _verdict(2, {}, full=False))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("One [1]. Two. [2] Three [3].", ["One [1].", "Two. [2]", "Three [3]."]),
        ("TNF vs. IL-6 in E. Coli (Li et al. 2019) fell 0.5 fold.", None),
    ],
)
def test_split_sentences_keeps_markers_and_abbreviations(text, expected):
    assert split_sentences(text) == (expected or [text])


def test_judge_answer_pairs_verdicts_with_sentences():
    out = judge_answer(_judge(*GOOD), ANSWER, SOURCES)
    assert [s["text"] for s in out] == ["Aspirin helps [1][3].", "It is cheap."]


@pytest.mark.parametrize(
    "judge",
    [FakeLLM(None), _judge(GOOD[0]), _judge(_verdict(1, {1: True}), GOOD[1])],
    ids=["refused", "missing sentence", "missing citation"],
)
def test_incomplete_judgements_are_rejected(judge):
    assert judge_answer(judge, ANSWER, SOURCES) is None


def test_statements_about_coverage_are_not_scored():
    judge = _judge(_verdict(1, {1: False}, claim=False), GOOD[1])  # no verdict on [3]
    row = {"sentences": judge_answer(judge, ANSWER, SOURCES), "gold_cited": None}
    assert summarize([row])["citation_precision"] == {"rate": None, "hits": 0, "total": 0}


def _row(answer, citations, gold):
    out = {"answer": answer, "citations": citations, "sources": SOURCES}
    return evaluate_query(RunnableLambda(lambda _: out), _judge(*GOOD), {"question": "q"}, gold)


def test_summary_counts_only_judged_answers():
    rows = [_row(ANSWER, [1, 3], {"b"}), _row(ANSWER, [1, 3], {"a"}), _row(DECLINED, [], {"z"})]
    assert rows[2]["declined"] and rows[2]["sentences"] is None
    metrics = summarize(rows)
    assert {k: (m["hits"], m["total"]) for k, m in metrics.items()} == {
        "citation_precision": (2, 4),
        "citation_coverage": (2, 4),
        "claims_fully_supported": (2, 4),
        "gold_cited": (1, 2),  # "z" was never retrieved, so that query doesn't count
    }
