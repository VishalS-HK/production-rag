# Production RAG

[![CI](https://github.com/VishalS-HK/production-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/VishalS-HK/production-rag/actions/workflows/ci.yml)

Ask a research question and get a short answer with citations you can check. Every retrieval
step is measured, and the defaults come from those measurements.

![A cited answer, its sources, and how each search ranked them](docs/chat.png)

- **Hybrid search:** dense vectors and BM25 in Qdrant, merged with reciprocal rank fusion (RRF)
- **Query transforms:** multi-query, HyDE or rewrite, using Claude Haiku 5.5
- **Optional reranking** with a local cross-encoder
- **Cited answers** from Claude Sonnet 5.5, streamed, with invalid citation markers removed
- **Retrieval inspector** showing where each search ranked each paper
- **Evaluation** of retrieval quality, latency, statistical significance and citation accuracy

Built with LangGraph, LangChain, FastAPI, Qdrant, React, TypeScript and Tailwind.

## How it works

```mermaid
flowchart LR
    Q[Question] --> T[Transform query]
    T --> D[Dense search<br/>bge-small]
    T --> B[BM25 search]
    D --> F[RRF fusion]
    B --> F
    F -. optional .-> R[Cross-encoder rerank]
    F --> S[Top 5 papers]
    R -.-> S
    S --> G[Answer with citations]
    G --> C[Check citation markers]
```

The corpus is [SciFact](https://github.com/allenai/scifact): 5,183 scientific abstracts, split
into 10,304 overlapping chunks. Chunks from the same paper are merged before the model sees them,
so each citation points to one paper.

## Results

### Retrieval

All 300 SciFact test claims, with times measured on an Apple M1. The p-values compare nDCG@10
with plain hybrid search, using a paired randomization test.

| Method | nDCG@10 | MRR@10 | Recall@10 | Median time | p vs hybrid |
|---|---:|---:|---:|---:|---:|
| HyDE + hybrid | **0.757** | **0.722** | 0.884 | 2.0 s | 0.036 |
| Multi-query + hybrid (chat default) | 0.755 | 0.717 | **0.894** | 1.3 s | 0.160 |
| Hybrid | 0.737 | 0.703 | 0.865 | 18 ms | – |
| Hybrid + BGE rerank, top 20 | 0.729 | 0.693 | 0.861 | 6.1 s | 0.507 |
| Hybrid + MiniLM rerank, top 20 | 0.728 | 0.693 | 0.860 | 0.9 s | 0.461 |
| Dense | 0.720 | 0.683 | 0.849 | 12 ms | 0.142 |
| Rewrite + hybrid | 0.718 | 0.679 | 0.851 | 0.9 s | 0.087 |
| Hybrid + MiniLM rerank, top 50 | 0.716 | 0.683 | 0.839 | 2.2 s | 0.128 |
| BM25 | 0.680 | 0.647 | 0.799 | 3 ms | < 0.001 |

- **Hybrid clearly beats BM25.** Its lead over dense search alone is too small to be sure of.
- **Reranking didn't help here.** Both cross-encoders scored slightly below plain hybrid and were
  much slower, so reranking is off by default.
- **Multi-query is the chat default.** It had the highest recall and was faster than HyDE. Its gain
  over plain hybrid isn't significant, but its gain over dense search is (p = 0.014).
- **HyDE's gain is tentative.** With eight methods compared to hybrid, p = 0.036 doesn't survive a
  correction for multiple comparisons.

### Citations

Answers to 50 randomly chosen test claims, using the chat defaults. Claude Opus 5.5 checked each
sentence against the papers it cites.

| Measure | Result | Count |
|---|---:|---:|
| Citations that support their claim | 100% | 172 / 172 |
| Claims that have a citation | 77% | 153 / 198 |
| Claims fully backed by the papers they cite | 75% | 149 / 198 |
| Answers citing the labelled relevant paper, when it was retrieved | 95% | 40 / 42 |

Citations are reliable when present, but about a quarter of claims lack one. Often that's an
opening summary, or a follow-up sentence that doesn't repeat its citation.

As a check on the judge, 12 answers were re-judged with the wrong papers swapped in, and it rejected
36 of 38 citations. The sample is small and no person graded it, so treat these as estimates. One
of the 50 questions was declined by the answer model and isn't scored.

## Run it

You need Docker, [uv](https://docs.astral.sh/uv/), Node.js and an
[Anthropic API key](https://platform.claude.com/).

```bash
cp .env.example .env              # then add your ANTHROPIC_API_KEY
docker compose up -d qdrant

cd backend
uv sync
uv run python -m app.indexing     # downloads SciFact and the models, then builds the index
uv run uvicorn app.main:app --reload
```

In a second terminal:

```bash
cd frontend
npm install
npm run dev                       # http://localhost:5173
```

## Reproduce the results

Run these from `backend/`. Results are saved in `eval/results/`, with scores for every query.

```bash
uv run python -m app.eval.run                          # dense, BM25 and hybrid; no API key needed
uv run python -m app.eval.run --configs hyde+hybrid    # any other config by name; transforms call the API
uv run python -m app.eval.significance                 # p-values from the saved results
uv run python -m app.eval.citations --limit 50         # calls the API to write and judge answers
```

## Tests

```bash
cd backend && uv run pytest && uv run ruff check .
cd frontend && npm run lint && npm run build
```

## Project layout

```
backend/app/
  data/         SciFact download and chunking
  retrieval/    hybrid search, query transforms, reranking
  rag/          LangGraph pipeline and citation checks
  eval/         retrieval, significance and citation evals
  api.py        streaming chat and results endpoints
frontend/src/   chat, retrieval inspector and benchmark page
eval/results/   saved results behind the tables above
```
