# DepthAPI

DepthAPI is a local-first retrieval-augmented generation (RAG) engine built on **FastAPI**, **PostgreSQL (`pgvector` + full-text search + concept graph)**, and **Redis**. Instead of running the same fixed `embed -> top-k -> prompt` pipeline on every request, it routes each query through an adaptive retrieval pipeline controlled by a **cognitive depth dial (`1–5`)**, intent-gated graph traversal, and confidence gating — all backed by a single PostgreSQL database.

---

## Why DepthAPI

- **One datastore, no separate vector or graph DB:** `pgvector` HNSW vector search (`vector(768)`, plus optional `halfvec` schema in `006_halfvec_hnsw.sql`), BM25/FTS lexical search, concept-graph edges, ingestion queues, and API key auth all live in PostgreSQL (`db/migrations/`).
- **Dense-first with weighted RRF fallback:** Strong semantic matches (`dense_search_v5`) are served directly without paying lexical/rerank overhead; weaker or ambiguous queries fall back to weighted Reciprocal Rank Fusion (`1.5` dense / `0.5` lexical via `hybrid_search*_v7`).
- **Intent-gated graph traversal:** Concept-graph hops are off by default to prevent topic drift on factual lookups, and engage automatically when relational, dependency, or lineage intent is detected (`api/services/rag/graph/router.py`).
- **Similarity-gated ModernBERT reranking:** At depths 3–4, `cross-encoder/ettin-reranker-150m-v1` (top-`10` candidates) is skipped when dense cosine similarity is already at or above `rerank_skip_similarity` (`0.8`), avoiding unnecessary latency where vector search is already confident.
- **Confidence gating & prompt-budget decoupling:** Supports configurable CRAG refusal gating (`crag_insufficient_threshold`), caps generation input at `prompt_max_context_chunks` (`5`) while preserving full `contexts` metadata, and orders prompt chunks into a U-shape (`[0, 2, 4, 3, 1]`).

---

## Query Pipeline

```mermaid
flowchart TD
    Q["POST /api/query (depth 1-5)"] --> N["Parse Negations (NOT, -term, without)"]
    N --> C{"Redis Cache Hit?"}
    C -- Yes --> OUT["Return Cached Response"]
    C -- No --> D{"Depth 1-2?"}
    D -- Yes --> K["Lookup knowledge_concepts (2-4 concepts)"]
    K -- Found --> CRAG["CRAG Confidence Gate"]
    K -- Empty --> DF
    D -- No --> DF{"Depth 3-5: Dense Search (graph_hops == 0)"}
    DF -- "Strong dense hit" --> NEG["Apply Negative Term Penalty"]
    DF -- "Weak / Graph Intent" --> HYB["Weighted RRF v7 (+ 1-hop/2-hop Graph)"]
    HYB --> NEG
    NEG --> RR{"Depth 5 OR (rerank & score < 0.8)?"}
    RR -- Yes --> CE["CrossEncoder Rerank (ettin-reranker-150m-v1, top-10)"]
    RR -- No --> CRAG
    CE --> CRAG
    CRAG -- "insufficient" --> REFUSE["Return Insufficient-Context Refusal"]
    CRAG -- "low / medium / high" --> LITM["Cap Top-5 + U-Shaped Reordering + LLM Synthesis [N]"]
```

---

## Cognitive Depth Levels (`depth`)

| Depth | Retrieval Behavior | Reranking | Graph Traversal |
|---|---|---|---|
| **1–2** | Direct lookup on `knowledge_concepts` (2 or 4 concepts), falling back to hybrid search if empty | Skipped | Off |
| **3–4** | Dense-first (`dense_search_v5`), falling back to weighted RRF (`v7`) when dense hits are weak (`< 5` results or `< 0.5` similarity) | Runs only if top dense similarity `< 0.8` | Auto-detected from relational/lineage intent (or manual `graph_hops`) |
| **5** | Dense-first with weighted RRF (`v7`) fallback | Forced (`top_n=7`, prompt capped at `5`) | Auto-detected or manual `graph_hops` |

---

## Retrieval Benchmarks

Measured on Google Colab T4 GPU (`google/embeddinggemma-2` 768d in `fp32` / `perplexity-ai/pplx-embed-v2-context-0.6b` 768d, weighted RRF `1.5` dense / `0.5` lexical, and `cross-encoder/ettin-reranker-150m-v1` top-10). Full tables, hardware details, and caveats are in [docs/benchmarks/beir_hotpotqa_e2e_2026_12.md](docs/benchmarks/beir_hotpotqa_e2e_2026_12.md).

### Track A Held-Out Val (`depthapi_d3`, 768d average across `embeddinggemma-2` & `pplx-0.6b`)

| Dataset | Baseline `nDCG@10` | Final (`19d6d6c`) `nDCG@10` | Delta |
|---|---:|---:|---:|
| NFCorpus | 0.3478 | **0.3605** | `+0.0127` |
| SciFact | 0.7886 | **0.8031** | `+0.0145` |
| ArguAna | 0.4810 | **0.5837** | **`+0.1027`** |
| HotpotQA (`val`, 200q) | **0.9151** | 0.9045 | `-0.0106` |
| **Composite `J_val`** | 0.8662 | **0.8948** | **`+0.0286`** |

### Live PostgreSQL Fidelity & Track B E2E (`HotpotQA` 200q + Unanswerable `50q`, `muse-ember-1.0` + `cap=5`)

- **Postgres Fidelity Gate (`hotpotqa_val`, 200q / 10k docs, `embeddinggemma-2` 768d, live SQL `_retrieve(depth=3)`):** `nDCG@10 = 0.9110`, `Recall@10 = 0.9325`, `MRR@10 = 0.9643`, `p50 = 123.91 ms`, `p95 = 202.68 ms`.

| Arm | Doc R@5 | EM | Token F1 | Judge Acc | Refusal (50q) | Cite Valid | Gold Cited |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bm25_rag` | 0.8825 | 0.5550 | 0.6810 | 0.7700 | **0.9400** | **1.0000** | 0.8050 |
| `vanilla_dense_gemma` | 0.9325 | 0.6250 | 0.7650 | **0.8550** | 0.9200 | **1.0000** | 0.8800 |
| `depthapi_d5_gemma` | **0.9500** | **0.6300** | **0.7661** | **0.8550** | **0.9400** | **1.0000** | **0.8850** |
| `vanilla_dense_pplx` | 0.8725 | 0.5650 | 0.6879 | 0.7650 | **0.9400** | **1.0000** | 0.8000 |
| `depthapi_d5_pplx` | 0.9075 | 0.6100 | 0.7269 | 0.8000 | **0.9400** | **1.0000** | 0.8400 |

- See [beir_hotpotqa_e2e_2026_12.md](docs/benchmarks/beir_hotpotqa_e2e_2026_12.md) for the full 8-arm matrices (`Qwen/Qwen3.5-4B` NF4 & `muse-ember-1.0`), `p50`/`p95` latencies, and run caveats.
- See [beir_small_embeddinggemma2_256d_baseline.md](docs/benchmarks/beir_small_embeddinggemma2_256d_baseline.md) and [beir_ablation_and_rerankers.md](docs/benchmarks/beir_ablation_and_rerankers.md) for earlier Nov-2026 256d/768d BEIR and `bge-reranker-base` ablations.

---

## Capabilities

- **Document Ingestion (`POST /api/ingest`, `POST /api/ingest/file`):** Raw text/Markdown ingestion plus multipart file uploads (PDF, DOCX, XLSX, PPTX, CSV, HTML, Markdown) converted via `markitdown`, with a 75 MB payload limit, content-hash idempotency, and prose keyphrase concept-graph extraction.
- **Negative Query Algebra:** Parses `NOT term`, `-term`, `without term`, `except`, and `sans`, downweighting matching candidates while preserving native score scales for confidence gating.
- **Explainability & Streaming:** `explain: true` returns retrieval mode, graph hops, rerank status, confidence band, and chunk provenance; `POST /api/query/stream` streams Server-Sent Events (SSE).
- **LLM & Embedding Flexibility:** Works with OpenAI-compatible APIs or local inference servers (Ollama, vLLM, llama.cpp), plus local `sentence-transformers` embeddings with deterministic hash fallback.

---

## Quick Start

### 1. Start Infrastructure (PostgreSQL + pgvector & Redis)

```bash
docker compose up -d
```

`docker-compose.yml` mounts migrations `001`–`008` and the dev API key seed (`db/seed/001_dev_api_key.sql`) automatically.

### 2. Install & Start the API

```bash
pip install -e ".[dev]"
python -m uvicorn api.main:app --reload --port 8000
```

---

## API Endpoints

All endpoints except `/api/health` require `Authorization: Bearer <api-key>`. Default local dev key: `sk-depth-dev-local-0000000000000000`.

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | `GET` | Service liveness probe |
| `/api/ingest` | `POST` | Store raw markdown or text document and compute embeddings |
| `/api/ingest/file` | `POST` | Multipart file upload converted via `markitdown` |
| `/api/query` | `POST` | Adaptive retrieval with cognitive depth (1–5), negative algebra, and explainability |
| `/api/query/stream` | `POST` | Server-Sent Events (SSE) streaming completion |

### Usage Examples

#### Ingest Raw Text
```bash
curl -X POST http://localhost:8000/api/ingest \
  -H 'Authorization: Bearer sk-depth-dev-local-0000000000000000' \
  -H 'Content-Type: application/json' \
  -d '{
    "collection_name": "docs",
    "filename": "intro.md",
    "raw_text": "DepthAPI stores searchable knowledge locally."
  }'
```

#### Ingest Document Files (PDF, Office, Spreadsheets)
```bash
curl -X POST http://localhost:8000/api/ingest/file \
  -H 'Authorization: Bearer sk-depth-dev-local-0000000000000000' \
  -F 'file=@handbook.pdf' \
  -F 'collection_name=docs'
```

#### Query with Negative Algebra & Explainability
```bash
curl -X POST http://localhost:8000/api/query \
  -H 'Authorization: Bearer sk-depth-dev-local-0000000000000000' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "FastAPI authentication NOT oauth2",
    "depth": 3,
    "explain": true
  }'
```

---

## Development Checks

```bash
pytest -q
python -m compileall -q api tests evaluation scripts
```
