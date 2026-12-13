"""Claude client for short text completions, with an on-disk cache for repeatable evals."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Protocol

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel

from app.config import get_settings


class LLM(Protocol):
    def complete(self, system: str, user: str) -> str | None: ...


class CachedLLM:
    """Caches completions by (cache_tag, system, user). `calls` counts how each was served."""

    def __init__(self, model: BaseChatModel, cache_tag: str, cache_dir: Path):
        self.model = model
        self.cache_tag = cache_tag
        self.cache_dir = cache_dir
        self.calls: Counter[str] = Counter()

    def _path(self, system: str, user: str) -> Path:
        key = json.dumps([self.cache_tag, system, user])
        return self.cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()}.json"

    def complete(self, system: str, user: str) -> str | None:
        """Return the model's text, or None if it refused or ran out of tokens."""
        path = self._path(system, user)
        if path.exists():
            self.calls["cached"] += 1
            return json.loads(path.read_text())["text"]
        reply = self.model.invoke([("system", system), ("human", user)])
        self.calls["live"] += 1
        stop = reply.response_metadata.get("stop_reason")
        if stop in ("refusal", "max_tokens"):
            self.calls[stop] += 1
            return None
        text = reply.text.strip()
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"user": user, "text": text}))
        return text


def _chat_model(name: str, effort: str = "low", **kwargs) -> ChatAnthropic:
    key = get_settings().anthropic_api_key
    # Without a key here, the SDK falls back to its own credential lookup.
    auth = {"api_key": key} if key else {}
    return ChatAnthropic(model=name, effort=effort, **auth, **kwargs)


@lru_cache
def transform_llm() -> CachedLLM:
    s = get_settings()
    model = _chat_model(s.transform_model, max_tokens=2048, timeout=30)
    return CachedLLM(model, f"{s.transform_model}:low", s.data_dir / "llm_cache")


# Safety classifiers can decline biomedical questions; the API then retries the request on
# another Claude model.
FALLBACK = {"betas": ["server-side-fallback-2026-07-01"], "model_kwargs": {"fallbacks": "default"}}


@lru_cache
def answer_llm() -> ChatAnthropic:
    return _chat_model(
        get_settings().answer_model,
        max_tokens=8000,
        timeout=120,
        **FALLBACK,
    )


def judge_llm(schema: dict) -> CachedLLM:
    """Grades answers in evals. Replies are JSON matching `schema`."""
    s = get_settings()
    output_config = {"format": {"type": "json_schema", "schema": schema}}
    kwargs = {"max_tokens": 16000, "timeout": 300, "output_config": output_config, **FALLBACK}
    model = _chat_model(s.judge_model, effort="medium", **kwargs)
    tag = f"{s.judge_model}:medium:{json.dumps(schema, sort_keys=True)}"
    return CachedLLM(model, tag, s.data_dir / "llm_cache")
