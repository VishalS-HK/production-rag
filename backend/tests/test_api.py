import json

import pytest
from fastapi.testclient import TestClient

from app import api
from app.main import app
from tests.test_rag import _graph
from tests.test_retrieval import retriever  # noqa: F401  (fixture)

client = TestClient(app)


def _ask(**body):
    res = client.post("/api/chat", json=body)
    assert res.headers["content-type"].startswith("text/event-stream")
    blocks = [dict(x.split(": ", 1) for x in b.splitlines()) for b in res.text.split("\n\n") if b]
    return [(b["event"], json.loads(b["data"])) for b in blocks if "event" in b]


def _names(events):
    return [data["name"] if event == "step" else event for event, data in events]


def test_chat_streams_steps_sources_and_answer(retriever, monkeypatch):  # noqa: F811
    monkeypatch.setattr(api, "get_graph", lambda: _graph(retriever)[0])
    events = _ask(question=" lipid drugs? ")
    assert _names(events) == ["transform", "queries", "retrieve", "sources", "generate", "done"]
    data = dict(events)
    assert [q["text"] for q in data["queries"]["queries"]] == ["lipid drugs?", "statin cholesterol"]
    top = data["sources"]["sources"][0]
    assert (top["number"], top["doc_id"], top["rerank_score"]) == (1, "d2", None)
    assert (data["done"]["answer"], data["done"]["citations"]) == ("Statins do [1].", [1])


def test_rerank_sends_updated_sources(retriever, monkeypatch):  # noqa: F811
    monkeypatch.setattr(api, "get_graph", lambda: _graph(retriever)[0])
    events = _ask(question="aspirin", transform="none", rerank=True)
    assert _names(events)[2:6] == ["retrieve", "sources", "rerank", "sources"]
    sources = [data["sources"] for event, data in events if event == "sources"]
    assert [s[0]["rerank_score"] for s in sources] == [None, 1.0]


def test_failures_become_an_error_event_without_details(monkeypatch):
    def broken():
        raise RuntimeError("secret detail")

    monkeypatch.setattr(api, "get_graph", broken)
    [(event, data)] = _ask(question="q")
    assert event == "error" and "secret" not in data["message"]


@pytest.mark.parametrize("body", [{"question": "  "}, {"question": "q", "transform": "nope"}])
def test_invalid_requests_are_rejected(body):
    assert client.post("/api/chat", json=body).status_code == 422


def test_eval_results_are_sorted_without_per_query_data():
    rows = client.get("/api/eval").json()
    scores = [r["metrics"]["ndcg@10"] for r in rows]
    assert scores == sorted(scores, reverse=True) and len(scores) >= 3
    assert "per_query" not in rows[0]
