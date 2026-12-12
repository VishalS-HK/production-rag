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


@lru_cache
def transform_llm() -> CachedLLM:
    s = get_settings()
    # Without a key here, the SDK falls back to its own credential lookup.
    auth = {"api_key": s.anthropic_api_key} if s.anthropic_api_key else {}
    model = ChatAnthropic(
        model=s.transform_model, max_tokens=2048, effort="low", timeout=30, **auth
    )
    return CachedLLM(model, f"{s.transform_model}:low", s.data_dir / "llm_cache")
