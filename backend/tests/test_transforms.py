import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.llm import CachedLLM
from app.retrieval.transforms import Transform, TransformRetriever, hyde, multi_query, rewrite
from tests.test_retrieval import retriever  # noqa: F401  (fixture)


class FakeLLM:
    def __init__(self, text):
        self.text = text

    def complete(self, system, user):
        return self.text


def _cached(tmp_path, text="out", stop="end_turn"):
    reply = AIMessage(text, response_metadata={"stop_reason": stop})
    return CachedLLM(RunnableLambda(lambda _: reply), "model-a", tmp_path)


def test_cache_serves_repeats_and_separates_prompts_and_models(tmp_path):
    llm = _cached(tmp_path)
    assert [llm.complete("s", "u"), llm.complete("s", "u")] == ["out", "out"]
    llm.complete("other", "u")
    llm.cache_tag = "model-b"
    llm.complete("s", "u")
    assert llm.calls == {"live": 3, "cached": 1}


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_incomplete_replies_return_none_and_are_not_cached(tmp_path, stop):
    llm = _cached(tmp_path, stop=stop)
    assert llm.complete("s", "u") is None
    assert llm.calls[stop] == 1 and not list(tmp_path.iterdir())


def test_multi_query_keeps_original_first_and_drops_duplicates():
    assert multi_query(FakeLLM("a\n\n q \nb\nc\nd"), "q", n=3) == ["q", "a", "b", "c"]


def test_transforms_fall_back_to_the_original_query():
    llm = FakeLLM(None)
    assert (rewrite(llm, "q"), hyde(llm, "q"), multi_query(llm, "q")) == ("q", "q", ["q"])


@pytest.mark.parametrize("transform", list(Transform))
def test_transform_lets_the_llm_bridge_a_vocabulary_gap(retriever, transform):  # noqa: F811
    r = TransformRetriever(base=retriever, llm=FakeLLM("statin cholesterol"), kind=transform)
    assert r.invoke("lipid drugs")[0].metadata["doc_id"] == "d2"


def test_hyde_text_is_not_used_for_bm25(retriever):  # noqa: F811
    r = TransformRetriever(base=retriever, llm=FakeLLM("statin"), kind=Transform.HYDE)
    ranks = {d.metadata["doc_id"]: d.metadata["ranks"] for d in r.invoke("aspirin")}
    assert ranks["d1"]["bm25"] == 1
    assert ranks["d2"]["bm25"] is None
