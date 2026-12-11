# Production RAG

Hybrid search (BM25 + dense, RRF) · cross-encoder reranking · query transforms · retrieval evaluation.
Built with LangChain / LangGraph, FastAPI and Vite + React.

## Quickstart (backend)

```bash
cp .env.example .env
docker compose up -d qdrant
cd backend
uv sync
uv run uvicorn app.main:app --reload
curl localhost:8000/health
```

## Tests

```bash
cd backend && uv run pytest && uv run ruff check .
```
