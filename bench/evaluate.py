#!/usr/bin/env python3
"""Frozen Track A retrieval evaluator for DepthAPI autoresearch.

DO NOT MODIFY DURING AUTORESEARCH HILL-CLIMBING.
Evaluates:
- lexical (BM25 baseline via bm25s)
- dense
- hybrid_rrf
- hybrid_graph_1hop / hybrid_graph_2hop
- hybrid_rrf_rerank
- depthapi_d3 (exact api/routers/query.py depth=3 gating/routing/rerank mirror)
- depthapi_d5 (exact api/routers/query.py depth=5 forced rerank mirror)

Fixes ArguAna self-hit exclusion (did == qid), caches embeddings by content hash,
and measures end-to-end query latency (query embed + search + gate + fuse + graph + rerank).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.config import Settings, get_settings
from api.services.rag.embeddings import _encode_with_local_model, get_local_transformer
from api.services.rag.graph.router import detect_graph_hops
from api.services.rag.reranker import get_reranker_service
from bench.prepare import BEIR_SMALL, CACHE_ROOT, _cache_key
from scripts.benchmark_beir import bm25_tokenize, build_lexical_index

ALL_DATASETS = (*BEIR_SMALL, "hotpotqa")
_DATASET_CACHE: dict[str, dict[str, Any]] = {}


def _load_cached_dataset_assets(dataset_name: str, graph_df_div: int) -> dict[str, Any]:
    if dataset_name in _DATASET_CACHE:
        return _DATASET_CACHE[dataset_name]
    splits_dir = CACHE_ROOT / "splits"
    data = json.loads((splits_dir / f"{dataset_name}_track_a.json").read_text(encoding="utf-8"))
    corpus: dict[str, str] = data["corpus"]
    bm25, bm25_doc_ids = build_lexical_index(corpus)
    g_data = json.loads((CACHE_ROOT / "graphs" / f"{dataset_name}_graph.json").read_text(encoding="utf-8"))
    doc_concepts = {k: set(v) for k, v in g_data["doc_concepts"].items()}
    concept_docs = {k: set(v) for k, v in g_data["concept_docs"].items()}
    concept_edges = {k: set(v) for k, v in g_data["concept_edges"].items()}
    _DATASET_CACHE[dataset_name] = {
        "data": data,
        "bm25": bm25,
        "bm25_doc_ids": bm25_doc_ids,
        "doc_concepts": doc_concepts,
        "concept_docs": concept_docs,
        "concept_edges": concept_edges,
    }
    return _DATASET_CACHE[dataset_name]


def compute_metrics(
    retrieved_ids: list[str],
    ground_truth: dict[str, int],
    *,
    qid: str | None = None,
    exclude_self: bool = False,
    k: int = 10,
) -> dict[str, float]:
    filtered = [did for did in retrieved_ids if not (exclude_self and qid and did == qid)]
    relevances = [ground_truth.get(did, 0) for did in filtered[:k]]

    actual_dcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(relevances))
    ideal_relevances = sorted(ground_truth.values(), reverse=True)[:k]
    ideal_dcg = sum((2**rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal_relevances))
    ndcg = actual_dcg / ideal_dcg if ideal_dcg > 0 else 0.0

    relevant_retrieved = sum(1 for r in relevances if r > 0)
    total_relevant = sum(1 for s in ground_truth.values() if s > 0)
    recall = relevant_retrieved / total_relevant if total_relevant > 0 else 0.0

    mrr = 0.0
    for i, r in enumerate(relevances):
        if r > 0:
            mrr = 1.0 / (i + 1)
            break

    return {"ndcg@10": ndcg, "recall@10": recall, "mrr@10": mrr}


def _truncate_and_norm(arr: np.ndarray, dim: int | None) -> np.ndarray:
    if dim is None or arr.shape[1] <= dim:
        return arr
    sliced = arr[:, :dim].astype(np.float32)
    norms = np.linalg.norm(sliced, axis=-1, keepdims=True)
    return sliced / np.where(norms == 0, 1.0, norms)


def _sync_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _rerank_candidates(
    reranker: Any,
    query_text: str,
    candidate_ids: list[str],
    corpus: dict[str, str],
    base_scores: dict[str, float],
    top_n: int,
    blend_alpha: float = 0.0,
) -> list[str]:
    if not candidate_ids or reranker is None:
        return candidate_ids[:top_n]
    candidates = [{"id": did, "content": corpus[did]} for did in candidate_ids]
    reranked = asyncio.run(reranker.rerank(query_text, candidates, top_n=len(candidates)))
    if blend_alpha <= 0.0:
        return [c["id"] for c in reranked[:top_n]]

    # Rank-based blend between CrossEncoder order and prior retrieval order
    ce_rank = {c["id"]: i for i, c in enumerate(reranked)}
    prior_rank = {did: i for i, did in enumerate(candidate_ids)}
    blended = sorted(
        candidate_ids,
        key=lambda d: (1.0 - blend_alpha) * (1.0 / (60.0 + ce_rank[d] + 1))
        + blend_alpha * (1.0 / (60.0 + prior_rank[d] + 1)),
        reverse=True,
    )
    return blended[:top_n]


def evaluate_dataset(
    dataset_name: str,
    model_name: str,
    dim: int | None,
    split: str,
    *,
    settings: Settings,
    rerank_blend_alpha: float = 0.0,
    rrf_k: float = 60.0,
    graph_df_div: int = 20,
    measure_e2e_latency: bool = False,
    strategies_filter: set[str] | None = None,
) -> dict[str, Any]:
    assets = _load_cached_dataset_assets(dataset_name, graph_df_div)
    data = assets["data"]

    corpus: dict[str, str] = data["corpus"]
    queries: dict[str, str] = data["queries"]
    qrels: dict[str, dict[str, int]] = data["qrels"]
    eval_qids: list[str] = data[f"{split}_qids"]
    doc_ids = list(corpus.keys())

    # Load cached embeddings
    key = _cache_key(model_name, getattr(settings, "embedding_max_seq_length", 512), doc_ids)
    safe_model = model_name.replace("/", "_")
    emb_path = CACHE_ROOT / "embeddings" / f"{dataset_name}_{safe_model}_{key}.npz"
    npz = np.load(emb_path, allow_pickle=True)
    cached_doc_ids = list(npz["doc_ids"])
    assert cached_doc_ids == doc_ids, f"Corpus mismatch for {dataset_name}"
    cached_qids = list(npz["qids"])
    qid_to_row = {q: i for i, q in enumerate(cached_qids)}

    doc_embs = _truncate_and_norm(npz["doc_embeddings"], dim)
    q_embs = _truncate_and_norm(npz["query_embeddings"], dim)

    bm25 = assets["bm25"]
    bm25_doc_ids = assets["bm25_doc_ids"]
    doc_concepts = assets["doc_concepts"]
    concept_docs = assets["concept_docs"]
    concept_edges = assets["concept_edges"]
    max_concept_df = max(50, len(corpus) // max(1, graph_df_div))

    reranker = get_reranker_service(
        model_name=settings.reranker_model,
        fp16=settings.reranker_fp16,
        max_length=settings.reranker_max_length,
    )
    embed_model = None
    if measure_e2e_latency:
        use_fp16 = "pplx-embed" in model_name
        embed_model = get_local_transformer(
            model_name,
            max_seq_length=settings.embedding_max_seq_length,
            fp16=use_fp16,
        )

    all_strats = [
        "lexical",
        "dense",
        "hybrid_rrf",
        "hybrid_graph_1hop",
        "hybrid_graph_2hop",
        "hybrid_rrf_rerank",
        "depthapi_d3",
        "depthapi_d5",
    ]
    strategies = [s for s in all_strats if strategies_filter is None or s in strategies_filter]

    per_query_ndcg: dict[str, dict[str, float]] = {s: {} for s in strategies}
    metrics_by_strategy: dict[str, list[dict[str, float]]] = {s: [] for s in strategies}
    latencies_ms: dict[str, list[float]] = {s: [] for s in strategies}

    exclude_self = dataset_name == "arguana"
    dense_w = settings.rrf_dense_weight
    lex_w = settings.rrf_lexical_weight
    graph_w = settings.graph_weight
    rerank_top_k = settings.rerank_top_k

    # Warm up embedder + reranker before latency measurements
    if measure_e2e_latency and eval_qids:
        warm_q = queries[eval_qids[0]]
        for _ in range(min(20, len(eval_qids))):
            _ = _encode_with_local_model(
                embed_model, model_name, [warm_q], is_query=True, batch_size=1, dim=dim, show_progress_bar=False
            )
        _ = _rerank_candidates(reranker, warm_q, doc_ids[:5], corpus, {}, 5, blend_alpha=rerank_blend_alpha)
        _sync_cuda()

    for qid in eval_qids:
        q_text = queries[qid]
        truth = qrels[qid]
        q_vec = q_embs[qid_to_row[qid]]

        # Dense
        t0 = time.perf_counter()
        if measure_e2e_latency and embed_model is not None:
            q_vec_live = _encode_with_local_model(
                embed_model, model_name, [q_text], is_query=True, batch_size=1, dim=dim, show_progress_bar=False
            )[0]
        else:
            q_vec_live = q_vec
        dense_scores = np.dot(doc_embs, q_vec_live)
        dense_top_idx = np.argsort(-dense_scores)[:40]
        dense_top_ids = [doc_ids[i] for i in dense_top_idx]
        dense_top_sims = [float(dense_scores[i]) for i in dense_top_idx]
        _sync_cuda()
        dense_ms = (time.perf_counter() - t0) * 1000.0

        # Lexical (BM25)
        t0 = time.perf_counter()
        tok_q = bm25_tokenize([q_text])[0]
        if tok_q:
            lex_scores = bm25.get_scores(tok_q)
            lex_top_idx = np.argsort(-lex_scores)[:40]
            lex_top_ids = [bm25_doc_ids[i] for i in lex_top_idx]
        else:
            lex_top_ids = []
        lex_ms = (time.perf_counter() - t0) * 1000.0

        # Weighted Hybrid RRF
        t0 = time.perf_counter()
        rrf_scores: dict[str, float] = defaultdict(float)
        for rank, did in enumerate(dense_top_ids):
            rrf_scores[did] += dense_w / (rrf_k + rank + 1)
        for rank, did in enumerate(lex_top_ids):
            rrf_scores[did] += lex_w / (rrf_k + rank + 1)
        hybrid_ranked = sorted(rrf_scores.keys(), key=lambda d: rrf_scores[d], reverse=True)
        rrf_ms = (time.perf_counter() - t0) * 1000.0

        # Graph 1-hop & 2-hop (matching SQL v7 DF cap + bidirectional concepts)
        t0 = time.perf_counter()
        seed_docs = hybrid_ranked[:5]
        seed_concepts: set[str] = set()
        for sdid in seed_docs:
            seed_concepts.update(doc_concepts.get(sdid, ()))

        hop1_concepts: set[str] = set()
        for sc in seed_concepts:
            hop1_concepts.update(concept_edges.get(sc, ()))

        g1_scores = dict(rrf_scores)
        for c in hop1_concepts:
            tdocs = concept_docs.get(c, ())
            if len(tdocs) > max_concept_df:
                continue
            for tdid in tdocs:
                g1_scores[tdid] = g1_scores.get(tdid, 0.0) + (0.7 * graph_w) / (rrf_k + 1.0)
        ranked_1hop = sorted(g1_scores.keys(), key=lambda d: g1_scores[d], reverse=True)
        g1_ms = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        hop2_concepts: set[str] = set()
        for c in hop1_concepts:
            hop2_concepts.update(concept_edges.get(c, ()))
        hop2_concepts -= seed_concepts
        hop2_concepts -= hop1_concepts

        g2_scores = dict(g1_scores)
        for c in hop2_concepts:
            tdocs = concept_docs.get(c, ())
            if len(tdocs) > max_concept_df:
                continue
            for tdid in tdocs:
                g2_scores[tdid] = g2_scores.get(tdid, 0.0) + (0.45 * graph_w) / (rrf_k + 2.0)
        ranked_2hop = sorted(g2_scores.keys(), key=lambda d: g2_scores[d], reverse=True)
        g2_ms = (time.perf_counter() - t0) * 1000.0

        if "lexical" in strategies:
            latencies_ms["lexical"].append(lex_ms)
            m = compute_metrics(lex_top_ids, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["lexical"].append(m)
            per_query_ndcg["lexical"][qid] = m["ndcg@10"]

        if "dense" in strategies:
            latencies_ms["dense"].append(dense_ms)
            m = compute_metrics(dense_top_ids, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["dense"].append(m)
            per_query_ndcg["dense"][qid] = m["ndcg@10"]

        if "hybrid_rrf" in strategies:
            latencies_ms["hybrid_rrf"].append(dense_ms + lex_ms + rrf_ms)
            m = compute_metrics(hybrid_ranked, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["hybrid_rrf"].append(m)
            per_query_ndcg["hybrid_rrf"][qid] = m["ndcg@10"]

        if "hybrid_graph_1hop" in strategies:
            latencies_ms["hybrid_graph_1hop"].append(dense_ms + lex_ms + rrf_ms + g1_ms)
            m = compute_metrics(ranked_1hop, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["hybrid_graph_1hop"].append(m)
            per_query_ndcg["hybrid_graph_1hop"][qid] = m["ndcg@10"]

        if "hybrid_graph_2hop" in strategies:
            latencies_ms["hybrid_graph_2hop"].append(dense_ms + lex_ms + rrf_ms + g1_ms + g2_ms)
            m = compute_metrics(ranked_2hop, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["hybrid_graph_2hop"].append(m)
            per_query_ndcg["hybrid_graph_2hop"][qid] = m["ndcg@10"]

        if "hybrid_rrf_rerank" in strategies:
            t0 = time.perf_counter()
            reranked_ids = _rerank_candidates(
                reranker,
                q_text,
                hybrid_ranked[:rerank_top_k],
                corpus,
                rrf_scores,
                top_n=10,
                blend_alpha=rerank_blend_alpha,
            )
            _sync_cuda()
            rr_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms["hybrid_rrf_rerank"].append(dense_ms + lex_ms + rrf_ms + rr_ms)
            m = compute_metrics(reranked_ids, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["hybrid_rrf_rerank"].append(m)
            per_query_ndcg["hybrid_rrf_rerank"][qid] = m["ndcg@10"]

        # Exact DepthAPI depth=3 pipeline mirror (api/routers/query.py)
        if "depthapi_d3" in strategies:
            t0 = time.perf_counter()
            hops = detect_graph_hops(q_text)
            dense_top10 = dense_top_ids[:10]
            dense_top10_sims = dense_top_sims[:10]
            top_sim = dense_top10_sims[0] if dense_top10_sims else 0.0

            if hops == 0 and len(dense_top10) >= settings.dense_hit_min_results and top_sim >= settings.dense_hit_min_similarity:
                cand_ids = dense_top10
                cand_scores = {did: s for did, s in zip(dense_top10, dense_top10_sims)}
                clear_dense = any(s >= settings.rerank_skip_similarity for s in dense_top10_sims)
                base_ms = dense_ms
            else:
                if hops > 0:
                    cand_ids = ranked_1hop[:rerank_top_k]
                    cand_scores = g1_scores
                    base_ms = dense_ms + lex_ms + rrf_ms + g1_ms
                else:
                    cand_ids = hybrid_ranked[:rerank_top_k]
                    cand_scores = rrf_scores
                    base_ms = dense_ms + lex_ms + rrf_ms
                clear_dense = False

            if not clear_dense and cand_ids:
                final_ids = _rerank_candidates(
                    reranker, q_text, cand_ids, corpus, cand_scores, top_n=10, blend_alpha=rerank_blend_alpha
                )
            else:
                final_ids = cand_ids[:10]
            _sync_cuda()
            d3_extra_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms["depthapi_d3"].append(base_ms + d3_extra_ms)
            m = compute_metrics(final_ids, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["depthapi_d3"].append(m)
            per_query_ndcg["depthapi_d3"][qid] = m["ndcg@10"]

        # Exact DepthAPI depth=5 pipeline mirror (forced rerank)
        if "depthapi_d5" in strategies:
            t0 = time.perf_counter()
            hops = detect_graph_hops(q_text)
            dense_top10 = dense_top_ids[:10]
            dense_top10_sims = dense_top_sims[:10]
            top_sim = dense_top10_sims[0] if dense_top10_sims else 0.0

            if hops == 0 and len(dense_top10) >= settings.dense_hit_min_results and top_sim >= settings.dense_hit_min_similarity:
                cand_ids = dense_top10
                cand_scores = {did: s for did, s in zip(dense_top10, dense_top10_sims)}
                base_ms = dense_ms
            elif hops > 0:
                cand_ids = ranked_1hop[:rerank_top_k]
                cand_scores = g1_scores
                base_ms = dense_ms + lex_ms + rrf_ms + g1_ms
            else:
                cand_ids = hybrid_ranked[:rerank_top_k]
                cand_scores = rrf_scores
                base_ms = dense_ms + lex_ms + rrf_ms

            final_ids = _rerank_candidates(
                reranker, q_text, cand_ids, corpus, cand_scores, top_n=10, blend_alpha=rerank_blend_alpha
            )
            _sync_cuda()
            d5_extra_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms["depthapi_d5"].append(base_ms + d5_extra_ms)
            m = compute_metrics(final_ids, truth, qid=qid, exclude_self=exclude_self)
            metrics_by_strategy["depthapi_d5"].append(m)
            per_query_ndcg["depthapi_d5"][qid] = m["ndcg@10"]

    summary: dict[str, Any] = {}
    for s in strategies:
        ms = metrics_by_strategy[s]
        ls = latencies_ms[s]
        summary[s] = {
            "ndcg@10": round(float(np.mean([x["ndcg@10"] for x in ms])), 4),
            "recall@10": round(float(np.mean([x["recall@10"] for x in ms])), 4),
            "mrr@10": round(float(np.mean([x["mrr@10"] for x in ms])), 4),
            "p50_ms": round(float(np.percentile(ls, 50)), 2),
            "p95_ms": round(float(np.percentile(ls, 95)), 2),
        }

    return {"summary": summary, "per_query_ndcg": per_query_ndcg}


def compute_objective(
    results: dict[str, dict[str, Any]],
    strategy: str = "depthapi_d3",
) -> tuple[float, dict[str, float], float]:
    """Compute J = mean_ds(nDCG@10) + 0.25 * Recall@10_hotpot averaged across 768d models."""
    model_scores: list[float] = []
    ds_means: dict[str, list[float]] = defaultdict(list)
    hotpot_p95s: list[float] = []

    for model_key, ds_map in results.items():
        if not model_key.endswith("_768d"):
            continue
        ndcgs = [ds_map[ds]["summary"][strategy]["ndcg@10"] for ds in ALL_DATASETS if ds in ds_map]
        hotpot_r10 = ds_map["hotpotqa"]["summary"][strategy]["recall@10"] if "hotpotqa" in ds_map else 0.0
        if "hotpotqa" in ds_map:
            hotpot_p95s.append(ds_map["hotpotqa"]["summary"][strategy]["p95_ms"])
        model_scores.append(float(np.mean(ndcgs)) + 0.25 * hotpot_r10)
        for ds in ALL_DATASETS:
            if ds in ds_map:
                ds_means[ds].append(ds_map[ds]["summary"][strategy]["ndcg@10"])

    j_val = float(np.mean(model_scores)) if model_scores else 0.0
    per_ds_avg = {ds: round(float(np.mean(vals)), 4) for ds, vals in ds_means.items()}
    max_hotpot_p95 = max(hotpot_p95s) if hotpot_p95s else 0.0
    return round(j_val, 6), per_ds_avg, round(max_hotpot_p95, 2)


def paired_bootstrap_prob(
    baseline_per_query: list[float],
    candidate_per_query: list[float],
    n_boot: int = 2000,
    seed: int = 42,
) -> float:
    if len(baseline_per_query) != len(candidate_per_query) or not baseline_per_query:
        return 0.0
    diff = np.array(candidate_per_query) - np.array(baseline_per_query)
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.mean(means > 0.0))


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen Track A evaluator")
    parser.add_argument("--split", choices=["dev", "val"], default="dev")
    parser.add_argument("--models", default="google/embeddinggemma-2:768,perplexity-ai/pplx-embed-v2-context-0.6b:768")
    parser.add_argument("--datasets", default=",".join(ALL_DATASETS))
    parser.add_argument("--strategies", default=None, help="Optional comma-separated subset of strategies")
    parser.add_argument("--measure-latency", action="store_true")
    parser.add_argument("--rerank-blend-alpha", type=float, default=0.0)
    parser.add_argument("--rrf-k", type=float, default=60.0)
    parser.add_argument("--graph-df-div", type=int, default=20)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    get_settings.cache_clear()
    get_reranker_service.cache_clear()
    settings = get_settings()

    ds_list = [d.strip() for d in args.datasets.split(",") if d.strip()]
    strat_filter = {s.strip() for s in args.strategies.split(",")} if args.strategies else None
    model_specs = [m.strip() for m in args.models.split(",") if m.strip()]

    all_results: dict[str, dict[str, Any]] = {}
    prev_model = None
    for spec in model_specs:
        if ":" in spec:
            m_name, d_str = spec.rsplit(":", 1)
            dim = None if d_str.lower() == "native" else int(d_str)
        else:
            m_name, dim = spec, 768
        if prev_model is not None and prev_model != m_name:
            get_local_transformer.cache_clear()
            import gc

            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        prev_model = m_name
        m_key = f"{m_name}_{dim or 'native'}d"
        all_results[m_key] = {}
        for ds in ds_list:
            all_results[m_key][ds] = evaluate_dataset(
                ds,
                m_name,
                dim,
                args.split,
                settings=settings,
                rerank_blend_alpha=args.rerank_blend_alpha,
                rrf_k=args.rrf_k,
                graph_df_div=args.graph_df_div,
                measure_e2e_latency=args.measure_latency,
                strategies_filter=strat_filter,
            )

    j_val, per_ds_avg, hotpot_p95 = compute_objective(all_results, strategy="depthapi_d3")
    payload = {
        "split": args.split,
        "J_depthapi_d3": j_val,
        "per_ds_ndcg_avg": per_ds_avg,
        "hotpotqa_d3_p95_ms": hotpot_p95,
        "results": all_results,
    }
    print(f"J_depthapi_d3: {j_val:.6f}")
    print(f"hotpotqa_d3_p95_ms: {hotpot_p95:.2f}")
    print(f"per_ds_ndcg_avg: {json.dumps(per_ds_avg)}")

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
