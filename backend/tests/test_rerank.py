from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.retrieval.rerank import RerankRetriever, passage_text, rerank


class OverlapModel:
    """Fake cross-encoder: score = number of words shared with the query."""

    def __init__(self):
        self.seen = []

    def rerank(self, query, documents, batch_size=16):
        self.seen = list(documents)
        words = set(query.lower().split())
        return (float(len(words & set(d.lower().split()))) for d in self.seen)


class StaticRetriever(BaseRetriever):
    docs: list[Document]

    def _get_relevant_documents(self, query, *, run_manager):
        return self.docs


def _doc(cid, text, title="", **meta):
    return Document(page_content=text, metadata={"chunk_id": cid, "title": title, **meta})


DOCS = [
    _doc("a", "heart disease", ranks={"dense": 1, "bm25": None}),
    _doc("b", "aspirin dose"),
    _doc("c", "aspirin reduces fever"),
    _doc("d", "aspirin reduces fever in adults"),
]


def _ids(docs):
    return [d.metadata["chunk_id"] for d in docs]


def test_rerank_orders_by_score_and_records_previous_rank():
    out = rerank(OverlapModel(), "aspirin reduces fever", DOCS[:3], depth=10)
    assert _ids(out) == ["c", "b", "a"]
    assert [d.metadata["retrieval_rank"] for d in out] == [3, 2, 1]
    assert [d.metadata["rerank_score"] for d in out] == [3.0, 1.0, 0.0]
    assert out[2].metadata["ranks"] == {"dense": 1, "bm25": None}
    assert "rerank_score" not in DOCS[0].metadata  # inputs are not mutated


def test_docs_past_depth_are_not_scored_and_stay_below():
    model = OverlapModel()
    out = rerank(model, "aspirin reduces fever", DOCS, depth=2)
    assert len(model.seen) == 2
    assert _ids(out) == ["b", "a", "c", "d"]
    assert [d.metadata["rerank_score"] for d in out[2:]] == [None, None]


def test_ties_keep_retrieval_order_and_empty_input_is_safe():
    assert _ids(rerank(OverlapModel(), "unrelated", DOCS, depth=4)) == ["a", "b", "c", "d"]
    assert rerank(OverlapModel(), "q", [], depth=4) == []


def test_passage_text_includes_title_when_present():
    assert passage_text(_doc("a", "body", title="Title")) == "Title\nbody"
    assert passage_text(_doc("a", "body")) == "body"


def test_retriever_reranks_base_results():
    retriever = RerankRetriever(base=StaticRetriever(docs=DOCS), model=OverlapModel(), depth=3)
    assert _ids(retriever.invoke("aspirin reduces fever")) == ["c", "b", "a", "d"]
