# DepthAPI Track A Autoresearch Program

Autonomous retrieval hill-climbing program modeled on `karpathy/autoresearch`.

## Frozen Files (DO NOT MODIFY)
- `bench/prepare.py` — deterministic dev/val splits, HotpotQA hard-negative corpus (disjoint from Track B), cached embeddings.
- `bench/evaluate.py` — frozen BEIR + DepthAPI `depth=3`/`depth=5` evaluator (`ArguAna` self-hit excluded, end-to-end query latency with CUDA sync).
- `tests/` — unit and integration regression suite.

## Mutable Surface
- `api/config.py` retrieval, rerank, gating, and graph defaults
- `api/services/rag/graph/router.py`, `api/services/rag/graph/concept_extractor.py`
- `api/routers/query.py` (`_retrieve` / rerank gating)
- `db/migrations/008_hybrid_search_fixes.sql`

## Objective & Keep Criteria
- Dev objective: `J = mean_ds(NDCG@10(depthapi_d3)) + 0.25 * Recall@10(depthapi_d3, hotpotqa)` averaged over `google/embeddinggemma-2 (768d)` and `perplexity-ai/pplx-embed-v2-context-0.6b (768d)`.
- Keep commit iff:
  1. `delta_J >= 0.003` with paired bootstrap `P(delta > 0) >= 0.90`
  2. No single dataset drops by more than `0.01`
  3. HotpotQA `depth=3` `p95 <= 300 ms` on Colab T4
  4. `pytest -q` passes
- Validation gate runs every 10 kept commits and at the end; roll back if held-out `val J` regresses.
- Untracked log: `results.tsv`.
