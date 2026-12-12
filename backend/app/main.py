"""FastAPI entrypoint."""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from qdrant_client import QdrantClient

from app.api import router
from app.config import get_settings

settings = get_settings()

app = FastAPI(title="Production RAG", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(router)


def qdrant_status() -> str:
    try:
        QdrantClient(url=settings.qdrant_url, timeout=2).get_collections()
        return "ok"
    except Exception:
        return "unreachable"


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "qdrant": qdrant_status()}
