# DepthAPI Benchmarks: Track A Autoresearch, Postgres Fidelity Gate & Track B E2E

Recorded on **2026-12-01 / 2026-12-02** on Google Colab Tesla T4 (`16 GB` VRAM) on branch `exp/beir-e2e-hillclimb` against real PostgreSQL (`pgvector` `001`–`008` + HNSW `ef_search=64`) and `Qwen/Qwen3.5-4B` (4-bit NF4 via `bench/local_openai_server.py`).

---

## Executive Summary

1. **Track A (`karpathy/autoresearch`-style retrieval hill-climb, 31 dev trials -> commit `19d6d6c`):**
   - Composite objective `J` (`mean(nDCG@10)` across NFCorpus, SciFact, ArguAna, HotpotQA + `0.25 × Recall@10_hotpot`, averaged across 768d `google/embeddinggemma-2` & `perplexity-ai/pplx-embed-v2-context-0.6b`):
     - **Dev split:** **`0.886187` -> `0.935450`** (`+0.0493`, paired bootstrap `p = 1.00`).
     - **Held-out Val split:** **`0.866225` -> `0.894837`** (`+0.028612`, `hotpotqa` `p95 = 196.53 ms`).
   - Winning defaults written to `api/config.py` (`19d6d6c`):
     `reranker_model = "cross-encoder/ettin-reranker-150m-v1"`, `rerank_top_k = 10`, `rerank_blend_alpha = 0.0`, `graph_weight = 0.25`, `rerank_skip_similarity = 0.8`, `dense_hit_min_similarity = 0.5`.
2. **Postgres Fidelity Gate (`hotpotqa_val`, 200q over 10k docs, `embeddinggemma-2` 768d, real SQL `_retrieve(depth=3)`):**
   - **`nDCG@10 = 0.911`**, **`Recall@10 = 0.9325`**, **`MRR@10 = 0.9643`**, **`p50 = 123.91 ms`**, **`p95 = 202.68 ms`** (closely matching Track A frozen in-memory Python evaluator: `nDCG@10 = 0.9203`, `Recall@10 = 0.9550`, `MRR@10 = 0.9643`, `p95 = 196.5 ms`).
3. **Track B Comparative E2E (`HotpotQA` 200q + Unanswerable `50q`, `Qwen/Qwen3.5-4B`):**
   - **`depthapi_d3_gemma`** achieved the highest **Judge Accuracy (`0.6750`)** across all 8 arms (vs. `0.6600` `vanilla_dense_gemma`, `0.6050` `bm25_rag`, `0.2150` `closed_book`) and `0.9975` Doc MRR@10.
   - **`depthapi_d5_gemma`** achieved the highest retrieval coverage (**`0.9500` Doc R@5**, **`0.9575` Doc R@10**, **`0.9542` nDCG@10**, `0.9950` Cite Valid).
   - **Both DepthAPI embedders beat their respective Vanilla Dense baselines on Judge Accuracy:** `gemma` `0.6600 -> 0.6750` (`d3`), `pplx` `0.5850 -> 0.6150` (`d5`), with `Doc MRR@10` reaching `0.9975` (`gemma`) and `1.0000` (`pplx`).
4. **Live HTTP `/api/query` Smoke (`20q`, `depth=3`, `depthapi_gemma` + `Qwen/Qwen3.5-4B`):**
   - **`20/20` HTTP `200` OK** (`all_200 = true`), `p50 = 10,261.84 ms`, `p95 = 16,795.27 ms` (end-to-end with unbatched 4-bit LLM generation), `mean_f1 = 0.1316` (prose endpoint answers rather than `Final answer:` span formatting).

---

## 1. Track A: Autoresearch Retrieval Hill-Climb

### 1.1 Key Dev Trials (`results.tsv`, 31 Trials Total)

| Commit / State | Change | `J_dev` | `HotpotQA p95 (ms)` | Outcome | Note |
|---|---|---:|---:|---|---|
| `f8a5754` | Baseline default settings | `0.886187` | `237.63` | **keep** | `bge-reranker-base`, `rerank_top_k=25` |
| `8adf54e` | `rerank_blend=0.2` | `0.895200` | `209.13` | **keep** | `dJ=+0.0090, p=1.00` |
| `63f43c3` | `rerank_blend=0.35` | `0.903475` | `213.11` | **keep** | `dJ=+0.0083, p=1.00` |
| `6de07b6` | `rerank_blend=0.5` | `0.909338` | `216.15` | **keep** | `dJ=+0.0059, p=1.00` (`0.65` failed `pytest`) |
| `a3c4a6c` | `rerank_top_k=10` | `0.918500` | `233.30` | **keep** | `dJ=+0.0092, p=1.00` (`15`/`20` dropped quality) |
| Ablation (`a3c4a6c`) | `graph_weight=0.0` | `0.915675` | `83.73` | **discard** | Proves graph helps: `dJ=-0.0028, p=0.00` |
| `19d6d6c` | `cross-encoder/ettin-reranker-150m-v1` (`blend=0.0`) | **`0.935450`** | `242.48` | **keep** | `dJ=+0.0170, p=1.00` (largest gain) |
| Candidate (`19d6d6c`) | `cross-encoder/ettin-reranker-400m-v1` | `0.937638` | `270.68` | **discard** | `dJ=+0.0022, p=0.73 < 0.90` threshold |

### 1.2 Held-Out Val Confirmation (`J_val`: `0.866225` -> `0.894837`, `+0.028612`)

#### Average `depthapi_d3` nDCG@10 Across 768d Models (`embeddinggemma-2_768d` + `pplx-embed-v2-context-0.6b_768d`)

| Dataset | Baseline `nDCG@10` | Final `19d6d6c` `nDCG@10` | Delta |
|---|---:|---:|---:|
| **NFCorpus** | `0.3478` | `0.3605` | `+0.0127` |
| **SciFact** | `0.7886` | `0.8031` | `+0.0145` |
| **ArguAna** | `0.4810` | `0.5837` | **`+0.1027`** |
| **HotpotQA** | `0.9151` | `0.9045` | `-0.0106` |
| **Composite `J_val`** | `0.866225` | **`0.894837`** | **`+0.028612`** |

#### Full Held-Out Val Matrix (`google/embeddinggemma-2` 768d & `pplx-embed-v2-context-0.6b` 768d)

| Model | Dataset | Strategy | `nDCG@10` (Base -> Final) | `Recall@10` (Final) | `MRR@10` (Final) | `p50 / p95 (ms)` |
|---|---|---|---:|---:|---:|---:|
| `embeddinggemma-2_768d` | `nfcorpus` | `lexical` | `0.3086` -> `0.3086` | `0.1307` | `0.5245` | `0.4 / 0.6` |
| `embeddinggemma-2_768d` | `nfcorpus` | `dense` | `0.3484` -> `0.3484` | `0.1649` | `0.5514` | `66.3 / 106.9` |
| `embeddinggemma-2_768d` | `nfcorpus` | `hybrid_rrf` | `0.3626` -> `0.3626` | `0.1684` | `0.5819` | `66.8 / 107.5` |
| `embeddinggemma-2_768d` | `nfcorpus` | `depthapi_d3` | `0.3474` -> `0.3580` | `0.1649` | `0.6068` | `188.2 / 233.1` |
| `embeddinggemma-2_768d` | `nfcorpus` | `depthapi_d5` | `0.3427` -> `0.3565` | `0.1649` | `0.6130` | `189.9 / 237.7` |
| `embeddinggemma-2_768d` | `scifact` | `dense` | `0.8741` -> `0.8741` | `0.9398` | `0.8571` | `66.8 / 103.2` |
| `embeddinggemma-2_768d` | `scifact` | `hybrid_rrf` | `0.8227` -> `0.8227` | `0.9320` | `0.7931` | `67.5 / 104.0` |
| `embeddinggemma-2_768d` | `scifact` | `depthapi_d3` | `0.8626` -> `0.8621` | `0.9398` | `0.8410` | `81.1 / 211.0` |
| `embeddinggemma-2_768d` | `scifact` | `depthapi_d5` | `0.7634` -> `0.7803` | `0.9398` | `0.7325` | `192.0 / 233.4` |
| `embeddinggemma-2_768d` | `arguana` | `dense` | `0.6394` -> `0.6394` | `0.9175` | `0.5519` | `74.2 / 119.0` |
| `embeddinggemma-2_768d` | `arguana` | `hybrid_graph_1hop` | `0.6590` -> `0.6590` | `0.9250` | `0.5754` | `84.9 / 137.6` |
| `embeddinggemma-2_768d` | `arguana` | `depthapi_d3` | `0.5291` -> **`0.6394`** | `0.8950` | `0.5578` | `94.1 / 273.5` |
| `embeddinggemma-2_768d` | `arguana` | `depthapi_d5` | `0.4231` -> **`0.6540`** | `0.8950` | `0.5762` | `205.1 / 273.9` |
| `embeddinggemma-2_768d` | `hotpotqa` | `dense` | `0.9171` -> `0.9171` | `0.9550` | `0.9601` | `67.5 / 113.3` |
| `embeddinggemma-2_768d` | `hotpotqa` | `depthapi_d3` | `0.9280` -> `0.9203` | `0.9550` | `0.9643` | `131.6 / 196.5` |
| `embeddinggemma-2_768d` | `hotpotqa` | `depthapi_d5` | `0.9280` -> `0.9176` | `0.9550` | `0.9679` | `153.6 / 203.0` |
| `pplx-0.6b_768d` | `nfcorpus` | `dense` | `0.3594` -> `0.3594` | `0.1652` | `0.5950` | `30.7 / 46.3` |
| `pplx-0.6b_768d` | `nfcorpus` | `depthapi_d3` | `0.3481` -> **`0.3631`** | `0.1656` | `0.6052` | `155.3 / 176.9` |
| `pplx-0.6b_768d` | `scifact` | `dense` | `0.7687` -> `0.7687` | `0.8761` | `0.7369` | `31.0 / 49.5` |
| `pplx-0.6b_768d` | `scifact` | `depthapi_d3` | `0.7146` -> **`0.7440`** | `0.8761` | `0.7042` | `155.4 / 181.4` |
| `pplx-0.6b_768d` | `arguana` | `dense` | `0.4966` -> `0.4966` | `0.7525` | `0.4168` | `40.1 / 66.2` |
| `pplx-0.6b_768d` | `arguana` | `depthapi_d3` | `0.4329` -> **`0.5281`** | `0.7600` | `0.4548` | `51.1 / 223.6` |
| `pplx-0.6b_768d` | `arguana` | `depthapi_d5` | `0.3791` -> **`0.5727`** | `0.7600` | `0.5119` | `171.7 / 224.7` |
| `pplx-0.6b_768d` | `hotpotqa` | `dense` | `0.8530` -> `0.8530` | `0.9025` | `0.9522` | `32.4 / 51.6` |
| `pplx-0.6b_768d` | `hotpotqa` | `depthapi_d3` | `0.9021` -> `0.8887` | `0.9000` | `0.9762` | `125.4 / 158.7` |

256d Gemma and 1024d native pplx followed the same pattern (ArguAna `depthapi_d3` `0.5113 -> 0.6224` on `embeddinggemma-2_256d`, `0.4410 -> 0.5429` on `pplx-embed-v2-context-0.6b_natived`; HotpotQA `depthapi_d3` `0.9177` / `R@10=0.9500` on Gemma 256d, `0.8913` / `R@10=0.9025` on pplx native).

---

## 2. Postgres Fidelity Gate (`hotpotqa_val`, 200q / 10k docs)

Executed directly against live PostgreSQL 16 + `pgvector` (`001`–`008` migrations, `HNSW` index) through production `_retrieve(depth=3)` (`google/embeddinggemma-2`, 768d):

| Metric | Live Postgres `_retrieve(d=3)` | Track A In-Memory Mirror (`d=3`) |
|---|---:|---:|
| `nDCG@10` | **`0.9110`** | `0.9203` |
| `Recall@10` | **`0.9325`** | `0.9550` |
| `MRR@10` | **`0.9643`** | `0.9643` |
| `p50_ms` | `123.91 ms` | `131.60 ms` |
| `p95_ms` | `202.68 ms` | `196.50 ms` |

---

## 3. Track B: Full Postgres + `Qwen/Qwen3.5-4B` E2E Comparison (`250q`)

Evaluated across `200` HotpotQA validation multi-hop queries + `50` unanswerable negative queries (`2,000` total generations across 8 arms) using PostgreSQL `pgvector` HNSW, `cross-encoder/ettin-reranker-150m-v1`, and 4-bit NF4 `Qwen/Qwen3.5-4B` (`enable_thinking=False`, micro-batched concurrency `8`).

| Arm | Doc R@5 | Doc R@10 | Doc MRR@10 | nDCG@10 | EM | Token F1 | Judge Acc | Refusal (50q) | Cite Valid | Rerank Rate | p50 / p95 (ms) | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `closed_book` | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.1750` | `0.2300` | `0.2150` | `0.0000` | `0.0000` | `0.000` | `0.0 / 0.0` | `112.3` |
| `bm25_rag` | `0.8825` | `0.8825` | `0.9706` | `0.8766` | `0.4100` | `0.5117` | `0.6050` | `0.9000` | **`0.9950`** | `0.000` | `0.53 / 0.79` | `854.5` |
| `vanilla_dense_gemma` | `0.9325` | `0.9325` | `0.9912` | `0.9317` | **`0.4900`** | **`0.6020`** | `0.6600` | `0.8600` | `0.9900` | `0.000` | `70.22 / 107.22` | `863.7` |
| `depthapi_d3_gemma` | `0.9400` | `0.9500` | `0.9975` | `0.9478` | `0.4850` | `0.5860` | **`0.6750`** | `0.8800` | `0.9850` | `0.624` | `128.94 / 207.35` | `1152.8` |
| `depthapi_d5_gemma` | **`0.9500`** | **`0.9575`** | `0.9975` | **`0.9542`** | `0.4550` | `0.5741` | `0.6600` | `0.8400` | **`0.9950`** | `1.000` | `151.24 / 210.59` | `1164.6` |
| `vanilla_dense_pplx` | `0.8725` | `0.8725` | `0.9829` | `0.8802` | `0.4050` | `0.5075` | `0.5850` | **`0.9200`** | `0.9900` | `0.000` | `35.28 / 43.75` | `917.7` |
| `depthapi_d3_pplx` | `0.9075` | `0.9075` | **`1.0000`** | `0.9228` | `0.4200` | `0.5212` | `0.6050` | `0.9000` | `0.9850` | `1.000` | `146.06 / 921.99` | `926.9` |
| `depthapi_d5_pplx` | `0.9075` | `0.9150` | **`1.0000`** | `0.9260` | `0.4200` | `0.5281` | `0.6150` | `0.8600` | `0.9900` | `1.000` | `146.58 / 833.66` | `1227.5` |

### Key Analytical Findings

- **Judge Accuracy & Grounding:** `depthapi_d3_gemma` is the highest-accuracy arm overall (**`0.6750`**, `+46.0 pp` over `closed_book`, `+7.0 pp` over `bm25_rag`, `+1.5 pp` over `vanilla_dense_gemma`).
- **Retrieval vs. 4B Generator Dilution Tradeoff:** Moving from `vanilla_dense_gemma` (`5` chunks / `864` avg tokens) -> `depthapi_d3_gemma` (`1153` avg tokens) -> `depthapi_d5_gemma` (`1165` avg tokens) monotonically improves retrieval (`Doc R@5` `0.9325 -> 0.9400 -> 0.9500`, `Doc R@10` `0.9325 -> 0.9500 -> 0.9575`), while extra distractor chunks slightly lower EM/F1 on the small `4B` quantized generator (`0.4900 -> 0.4850 -> 0.4550` EM). `depth=3` hits the optimal balance for `4B` models.
- **`google/embeddinggemma-2` vs. `pplx-embed-v2-context-0.6b`:** `gemma` outperformed `pplx` on HotpotQA by `+0.06` Vanilla R@5 and `+0.06` to `+0.07` Judge Acc (`0.6750` vs `0.6050`–`0.6150`), and had lower tail retrieval latency (`p95 = 207–211 ms` vs `834–922 ms` due to `100%` rerank trigger on `pplx` when cosine scores fall under `rerank_skip_similarity = 0.8`).

---

## 3b. Stronger Hosted Reader + `cap=5` Prompt Fix (`muse-ember-1.0`, `250q`)

Re-evaluated against the cached `track_b_retrieval_cache.json` after landing `prompt_max_context_chunks = 5` (`25fa8ba` via `--apply-prompt-cap`), using Meta AI's `/v1/responses` endpoint with `muse-ember-1.0` (`reasoning.effort = "low"`, `max_output_tokens = 4096`, `1,364,363` generation prompt tokens, `820,227` completion tokens incl. reasoning).

*(Note: `2` out of `250` `closed_book` queries tripped the upstream `content_policy_violation` filter and were scored `0`; **`0`** RAG queries triggered content filtering.)*

| Arm | Doc R@5 | Doc MRR@10 | EM | Token F1 | Judge Acc | Refusal (50q) | Cite Valid | Gold Cited | Avg Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `closed_book` | `0.0000` | `0.0000` | `0.4300` | `0.5397` | `0.5950` | `0.0000` | `0.0000` | `0.0000` | `919.8` |
| `bm25_rag` | `0.8825` | `0.9706` | `0.5550` | `0.6810` | `0.7700` | **`0.9400`** | **`1.0000`** | `0.8050` | `1076.0` |
| `vanilla_dense_gemma` | `0.9325` | `0.9912` | `0.6250` | `0.7650` | **`0.8550`** | `0.9200` | **`1.0000`** | `0.8800` | `1088.8` |
| `depthapi_d3_gemma` | `0.9400` | `0.9975` | `0.6100` | `0.7532` | `0.8400` | `0.9200` | **`1.0000`** | `0.8700` | `1107.5` |
| `depthapi_d5_gemma` | **`0.9500`** | `0.9975` | **`0.6300`** | **`0.7661`** | **`0.8550`** | **`0.9400`** | **`1.0000`** | **`0.8850`** | `1106.3` |
| `vanilla_dense_pplx` | `0.8725` | `0.9829` | `0.5650` | `0.6879` | `0.7650` | **`0.9400`** | **`1.0000`** | `0.8000` | `1144.8` |
| `depthapi_d3_pplx` | `0.9075` | **`1.0000`** | `0.5900` | `0.7188` | `0.8100` | **`0.9400`** | **`1.0000`** | `0.8300` | `1147.8` |
| `depthapi_d5_pplx` | `0.9075` | **`1.0000`** | `0.6100` | `0.7269` | `0.8000` | **`0.9400`** | **`1.0000`** | `0.8400` | `1147.4` |

### Takeaways from `Qwen3.5-4B` -> `muse-ember-1.0` + `cap=5`

- **`depthapi_d5_gemma` leads on retrieval/EM/citations and ties on Judge Acc:** With `prompt_max_context_chunks = 5` eliminating tail distractor bloat (`1106.3` vs `1088.8` avg tokens on `vanilla_dense_gemma`), `depthapi_d5_gemma` led on **EM (`0.6300`)**, **Token F1 (`0.7661`)**, **Doc R@5 (`0.9500`, `+1.75 pp`, paired bootstrap `P(>0)=0.971`)**, **Gold Cited (`0.8850`)**, **Cite Valid (`1.0000`)**, and **Refusal (`0.9400`)**, while **tying `vanilla_dense_gemma` on Judge Acc (`0.8550`)** (`+0.5 pp` EM and `+0.1 pp` F1 over `vanilla_dense_gemma` are within 200q sampling variance).
- **Clearer E2E lift on `pplx` (where dense baseline has more headroom):** Over `vanilla_dense_pplx` (`R@5 = 0.8725`), `depthapi_d5_pplx` gained **`+4.5 pp` EM** (`0.5650 -> 0.6100`, `P=0.973`), **`+3.9 pp` Token F1** (`P=0.965`), and **`+3.5 pp` Judge Acc** (`0.7650 -> 0.8000`; `depthapi_d3_pplx` `0.8100`).
- **Context cap impact:** Generation prompt input tokens across all 8 arms shifted from `1,655,957` (`Qwen3.5-4B`, uncapped) to `1,364,363` (`muse-ember-1.0`, `cap=5`); because those runs use different tokenizers, the cleanest isolation of `cap=5` is comparing `d3`/`d5` Gemma (`-29.2%` / `-29.7%` prompt tokens) against `vanilla_dense_gemma` (`-5.5%` tokenizer/prompt baseline shift).

### Methodology & Run Caveats (`muse-ember-1.0`)

- **Reasoning budget & `closed_book` loops:** After bumping `max_output_tokens` from `1024` to `4096` and re-running the `57` previously truncated queries, all **7 RAG arms completed `250/250` queries with `0` empty outputs** (max `1,019` completion tokens) and **`1.0000` Cite Valid**. Even at `4,096` output tokens, **`16/250` `closed_book` calls** (`11/200` answerable, `5/50` unanswerable) spent the full `4,096`-token budget in internal reasoning without emitting a final message (`0.6296` Judge Acc and `0.4550` EM on the `189` completed `closed_book` answerable queries vs. `0.5950` / `0.4300` overall).
- **Self-judging:** Both Track B runs used the evaluated generator model as the LLM judge (`judge_f1_agreement` was `0.920`–`0.950` on `muse-ember-1.0`, `0.825`–`0.935` on `Qwen3.5-4B`).
- **Which DepthAPI mechanisms fired in Track B:** Track B ran with `crag_insufficient_threshold = None` (so `confidence == "high"` for all `250/250` queries and refusal accuracy reflects prompt-level abstention rather than CRAG gating), and `detect_graph_hops` fired on `6/250` HotpotQA queries (`244/250` Gemma queries took the `dense_search_v5` + gated/forced rerank + `cap=5` U-ordering path).

---

## 4. Live HTTP `/api/query` End-to-End Smoke Test (`20q`)

Checked against live FastAPI (`uvicorn api.main:app`) wired to PostgreSQL `depthapi_gemma` and `Qwen/Qwen3.5-4B`:

- **Queries:** `20` HotpotQA queries at `depth=3`
- **HTTP Success:** **`20/20` (`all_200 = true`)**
- **Endpoint E2E Latency (retrieval + live unbatched LLM generation):** `p50 = 10,261.84 ms`, `p95 = 16,795.27 ms`
- **Mean Token F1:** `0.1316` (production `/api/query` returns full cited narrative prose rather than `Final answer:` short-span extraction used in Track B's answer harness).
