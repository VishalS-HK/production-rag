import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.rag.citations import check_citations, merge_chunks, top_sources
from app.rag.graph import DECLINED, build_graph
from app.retrieval.transforms import Transform
from tests.test_rerank import OverlapModel
from tests.test_retrieval import retriever  # noqa: F401  (fixture)
from tests.test_transforms import FakeLLM


def _chunk(doc, pos):
    meta = {"doc_id": doc, "position": pos, "title": doc, "chunk_id": f"{doc}-{pos}"}
    return Document(page_content=f"{doc}{pos}", metadata=meta)


def test_top_sources_groups_chunks_by_paper_in_reading_order():
    out = top_sources([_chunk("b", 1), _chunk("a", 0), _chunk("b", 0), _chunk("c", 0)], k=2)
    assert [d.page_content for d in out] == ["b0 b1", "a0"]


def test_merge_chunks_removes_overlap_and_marks_gaps():
    texts = {0: "One. Two", 1: ". Two. Three", 2: ". Four", 4: ". Six"}
    chunks = [_chunk("a", pos) for pos in texts]
    for chunk, text in zip(chunks, texts.values(), strict=True):
        chunk.page_content = text
    assert merge_chunks(chunks[::-1]) == "One. Two. Three. Four […] Six"


@pytest.mark.parametrize(
    ("raw", "clean", "cited"),
    [
        ("Yes [2][1].", "Yes [2][1].", [1, 2]),
        ("Yes [1, 9].", "Yes [1].", [1]),
        ("Made up [7]. Zero [0].", "Made up. Zero.", []),
    ],
)
def test_check_citations(raw, clean, cited):
    assert check_citations(raw, 3) == (clean, cited)


def _graph(retriever, text="Statins do [1][8].", stop="end_turn"):  # noqa: F811
    for p in retriever.dense_store.client.scroll("t")[0]:
        meta = {**p.payload["metadata"], "title": "T", "position": 0}
        retriever.dense_store.client.set_payload("t", {"metadata": meta}, points=[p.id])
    prompts = []

    def reply(messages):
        prompts.append(messages[1][1])
        return AIMessage(text, response_metadata={"stop_reason": stop})

    llm = FakeLLM("statin cholesterol")
    return build_graph(retriever, llm, RunnableLambda(reply), OverlapModel()), prompts


def test_graph_answers_from_transformed_search(retriever):  # noqa: F811
    graph, prompts = _graph(retriever)
    out = graph.invoke({"question": "lipid drugs?", "transform": Transform.MULTI_QUERY})
    assert [q.text for q in out["queries"]] == ["lipid drugs?", "statin cholesterol"]
    assert (out["answer"], out["citations"]) == ("Statins do [1].", [1])
    assert '<source id="1">\nT\nStatin lowers cholesterol' in prompts[0]


def test_rerank_only_runs_when_requested(retriever):  # noqa: F811
    graph, _ = _graph(retriever)
    plain = graph.invoke({"question": "aspirin"})
    ranked = graph.invoke({"question": "aspirin", "rerank": True})
    assert "rerank_score" not in plain["sources"][0].metadata
    assert ranked["sources"][0].metadata["rerank_score"] == 1.0


def test_refusal_is_reported(retriever):  # noqa: F811
    out = _graph(retriever, text="", stop="refusal")[0].invoke({"question": "aspirin"})
    assert (out["answer"], out["citations"]) == (DECLINED, [])
