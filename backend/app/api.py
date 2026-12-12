"""Chat endpoint (server-sent events) and saved eval results for the UI."""

import json
import logging
import time
from collections.abc import Iterator
from functools import lru_cache
from typing import Annotated, Literal

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse, ServerSentEvent
from langchain_core.documents import Document
from langchain_core.messages import AIMessageChunk
from langgraph.graph.state import CompiledStateGraph
from pydantic import BaseModel, StringConstraints

from app.config import get_settings
from app.rag.graph import build_graph
from app.retrieval.transforms import Transform

log = logging.getLogger(__name__)
router = APIRouter(prefix="/api")

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class ChatRequest(BaseModel):
    question: Question
    transform: Transform | Literal["none"] = Transform.MULTI_QUERY
    rerank: bool = False


@lru_cache
def get_graph() -> CompiledStateGraph:
    return build_graph()


def source_payload(number: int, doc: Document) -> dict:
    """What the UI needs for a source card and for explaining why it was retrieved."""
    m = doc.metadata
    return {
        "number": number,
        "doc_id": m["doc_id"],
        "title": m["title"],
        "text": doc.page_content,
        "score": m["score"],
        "ranks": m["ranks"],
        "retrieval_rank": m.get("retrieval_rank"),
        "rerank_score": m.get("rerank_score"),
    }


def _event(event: str, /, **data) -> ServerSentEvent:
    return ServerSentEvent(event=event, data=data)


def chat_events(req: ChatRequest) -> Iterator[ServerSentEvent]:
    start = last = time.perf_counter()
    inputs = {
        "question": req.question,
        "transform": None if req.transform == "none" else req.transform,
        "rerank": req.rerank,
    }
    for mode, data in get_graph().stream(inputs, stream_mode=["updates", "messages"]):
        if mode == "messages":
            message, meta = data
            is_answer = meta["langgraph_node"] == "generate"
            if is_answer and isinstance(message, AIMessageChunk) and message.text:
                yield _event("token", text=message.text)
            continue
        for step, update in data.items():
            now = time.perf_counter()
            yield _event("step", name=step, ms=round((now - last) * 1000))
            last = now
            if "queries" in update:
                queries = [{"text": q.text, "dense_text": q.dense_text} for q in update["queries"]]
                yield _event("queries", queries=queries)
            if "sources" in update:
                sources = [source_payload(i, d) for i, d in enumerate(update["sources"], start=1)]
                yield _event("sources", sources=sources)
            if "answer" in update:
                yield _event(
                    "done",
                    answer=update["answer"],
                    citations=update["citations"],
                    ms=round((now - start) * 1000),
                )


@router.post("/chat", response_class=EventSourceResponse)
def chat(req: ChatRequest) -> Iterator[ServerSentEvent]:
    """Events: `step`, `queries`, `sources` (sent again if reranked), `token`, then `done` or
    `error`. `done.answer` replaces the streamed text: its citations have been validated."""
    try:
        yield from chat_events(req)
    except Exception:  # the 200 status is already sent, so failures must be an event
        log.exception("chat failed")
        yield _event("error", message="Something went wrong while answering. Please try again.")


@router.get("/eval")
def eval_results() -> list[dict]:
    """Metrics and latency per config, best nDCG@10 first."""
    s = get_settings()
    results = [json.loads(p.read_text()) for p in (s.results_dir / s.dataset).glob("*.json")]
    keys = ("config", "n_queries", "metrics", "latency_ms")
    rows = [{k: r[k] for k in keys} for r in results]
    return sorted(rows, key=lambda r: r["metrics"]["ndcg@10"], reverse=True)
