#!/usr/bin/env python3
"""Autonomous karpathy/autoresearch-style hill-climbing loop for Track A on Colab T4.

Drives:
- Phase A1: Parameter search over DepthAPI config knobs & rerankers
- Phase A2: Pre-defined structural code/config hypotheses (blend rerank, router patterns, etc.)
Logs every trial to untracked `results.tsv`, validates kept improvements against
`p95 <= 300 ms`, no per-dataset regression > 0.01, paired bootstrap P(delta>0) >= 0.9,
`pytest -q`, and periodic held-out `val` confirmation.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.config import Settings, get_settings
from api.services.rag.embeddings import get_local_transformer
from api.services.rag.reranker import get_reranker_service
from bench.evaluate import (
    ALL_DATASETS,
    compute_objective,
    evaluate_dataset,
    paired_bootstrap_prob,
)

RESULTS_TSV = REPO_ROOT / "results.tsv"
CHECKPOINT_DIR = REPO_ROOT / "datasets" / "benchmarks" / "autoresearch_runs"
MODELS_768 = (
    ("google/embeddinggemma-2", 768),
    ("perplexity-ai/pplx-embed-v2-context-0.6b", 768),
)


def _git_short_sha() -> str:
    return subprocess.check_output(["git", "rev-parse", "--short=7", "HEAD"], cwd=REPO_ROOT, text=True).strip()


def _append_tsv(commit: str, j_val: float, p95_ms: float, status: str, description: str) -> None:
    if not RESULTS_TSV.exists():
        RESULTS_TSV.write_text("commit\tJ_dev\thotpot_p95_ms\tstatus\tdescription\n", encoding="utf-8")
    clean_desc = description.replace("\t", " ").replace("\n", " ")
    with RESULTS_TSV.open("a", encoding="utf-8") as f:
        f.write(f"{commit}\t{j_val:.6f}\t{p95_ms:.2f}\t{status}\t{clean_desc}\n")


def _free_cuda() -> None:
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


_LAST_RERANKER_KEY: tuple[str, int] | None = None


def _run_eval(
    split: str,
    settings: Settings,
    *,
    rerank_blend_alpha: float = 0.0,
    rrf_k: float = 60.0,
    graph_df_div: int = 20,
    measure_latency: bool = True,
    hotpot_only_latency: bool = True,
) -> tuple[float, dict[str, float], float, list[float]]:
    global _LAST_RERANKER_KEY
    rr_key = (settings.reranker_model, settings.reranker_max_length)
    if _LAST_RERANKER_KEY != rr_key:
        get_reranker_service.cache_clear()
        _free_cuda()
        _LAST_RERANKER_KEY = rr_key
    all_res: dict[str, dict[str, Any]] = {}
    pooled_scores: list[float] = []

    for m_name, dim in MODELS_768:
        use_live = measure_latency and ((split == "val" and not hotpot_only_latency) or ds_live_needed(split))
        if use_live:
            get_local_transformer.cache_clear()
            _free_cuda()
        m_key = f"{m_name}_{dim}d"
        all_res[m_key] = {}
        for ds in ALL_DATASETS:
            ds_live = measure_latency and (ds == "hotpotqa" or (split == "val" and not hotpot_only_latency))
            res = evaluate_dataset(
                ds,
                m_name,
                dim,
                split,
                settings=settings,
                rerank_blend_alpha=rerank_blend_alpha,
                rrf_k=rrf_k,
                graph_df_div=graph_df_div,
                measure_e2e_latency=ds_live,
                strategies_filter={"depthapi_d3"},
            )
            all_res[m_key][ds] = res
            per_q = res["per_query_ndcg"]["depthapi_d3"]
            pooled_scores.extend(per_q[qid] for qid in sorted(per_q.keys()))
        if use_live:
            get_local_transformer.cache_clear()
            _free_cuda()

    j_val, per_ds, p95_ms = compute_objective(all_res, strategy="depthapi_d3")
    return j_val, per_ds, p95_ms, pooled_scores


def ds_live_needed(split: str) -> bool:
    return True


def _run_pytest() -> bool:
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q"],
        cwd=REPO_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return res.returncode == 0


def _update_config_defaults(updates: dict[str, Any]) -> None:
    cfg_path = REPO_ROOT / "api" / "config.py"
    text = cfg_path.read_text(encoding="utf-8")
    for field, val in updates.items():
        if isinstance(val, str):
            lit = f'"{val}"'
        else:
            lit = repr(val)
        import re

        pattern = rf"(^\s*{re.escape(field)}:\s*[^=\n]+=\s*)([^\n]+)"
        new_text, n = re.subn(pattern, rf"\g<1>{lit}", text, count=1, flags=re.MULTILINE)
        if n != 1:
            raise RuntimeError(f"Could not update {field} in api/config.py")
        text = new_text
    cfg_path.write_text(text, encoding="utf-8")


def _git_commit(msg: str) -> str:
    subprocess.run(["git", "add", "api/config.py", "api/services/rag/", "api/routers/"], cwd=REPO_ROOT, check=True)
    subprocess.run(["git", "commit", "-m", msg], cwd=REPO_ROOT, check=True)
    return _git_short_sha()


def _git_reset_last() -> None:
    subprocess.run(["git", "checkout", "--", "api/"], cwd=REPO_ROOT, check=True)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Autoresearch Track A hill-climb runner")
    parser.add_argument("--max-trials", type=int, default=45)
    parser.add_argument("--p95-cap-ms", type=float, default=300.0)
    parser.add_argument("--min-delta-j", type=float, default=0.003)
    args = parser.parse_args()

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_files = [REPO_ROOT / "bench" / "prepare.py", REPO_ROOT / "bench" / "evaluate.py"]
    frozen_hashes = {str(p.relative_to(REPO_ROOT)): _sha256_file(p) for p in frozen_files}
    (CHECKPOINT_DIR / "frozen_checksums.json").write_text(json.dumps(frozen_hashes, indent=2), encoding="utf-8")

    # 1. Baseline
    base_settings = Settings()
    base_j, base_ds, base_p95, base_pooled = _run_eval("dev", base_settings, measure_latency=True)
    base_sha = _git_short_sha()
    _append_tsv(base_sha, base_j, base_p95, "keep", "baseline default settings")

    incumbent_j = base_j
    incumbent_ds = base_ds
    incumbent_pooled = base_pooled
    incumbent_params: dict[str, Any] = {
        "dense_hit_min_similarity": base_settings.dense_hit_min_similarity,
        "dense_hit_min_results": base_settings.dense_hit_min_results,
        "rerank_skip_similarity": base_settings.rerank_skip_similarity,
        "rerank_top_k": base_settings.rerank_top_k,
        "rrf_dense_weight": base_settings.rrf_dense_weight,
        "rrf_lexical_weight": base_settings.rrf_lexical_weight,
        "reranker_model": base_settings.reranker_model,
        "reranker_max_length": base_settings.reranker_max_length,
        "graph_weight": base_settings.graph_weight,
        "rerank_blend_alpha": base_settings.rerank_blend_alpha,
    }

    val_j, val_ds, val_p95, _ = _run_eval("val", base_settings, measure_latency=True, hotpot_only_latency=True)
    last_val_j = val_j
    last_val_sha = base_sha
    print(f"[Baseline] dev J={base_j:.6f} p95={base_p95:.1f}ms | val J={val_j:.6f} p95={val_p95:.1f}ms", flush=True)

    # Build prioritized candidate schedule covering blending, reranker models, gating, RRF, and graph
    candidates: list[tuple[str, dict[str, Any]]] = []

    # 1. Rerank rank blending (highest leverage when reranker hurts ArguAna/SciFact)
    for alpha in [0.2, 0.35, 0.5, 0.65]:
        candidates.append((f"rerank_blend={alpha}", {"rerank_blend_alpha": alpha}))

    # 2. Rerank gating & top_k & max_length
    for r_skip in [0.60, 0.70, 0.75, 0.85, 0.92]:
        candidates.append((f"rerank_skip={r_skip}", {"rerank_skip_similarity": r_skip}))
    for r_k in [10, 15, 20]:
        candidates.append((f"rerank_top_k={r_k}", {"rerank_top_k": r_k}))
    candidates.append(("reranker_max_length=256", {"reranker_max_length": 256}))

    # 3. Dense-first gate calibration
    for d_sim in [0.35, 0.45, 0.55, 0.65, 0.75]:
        candidates.append((f"dense_sim={d_sim}", {"dense_hit_min_similarity": d_sim}))
    for d_res in [3, 8]:
        candidates.append((f"dense_res={d_res}", {"dense_hit_min_results": d_res}))

    # 4. RRF weights & graph weight
    for dw, lw in [(1.0, 1.0), (1.2, 0.8), (1.8, 0.4), (2.0, 0.5)]:
        candidates.append((f"rrf dense={dw} lex={lw}", {"rrf_dense_weight": dw, "rrf_lexical_weight": lw}))
    for gw in [0.0, 0.15, 0.40]:
        candidates.append((f"graph_weight={gw}", {"graph_weight": gw}))

    # 5. Reranker model sweep (tested near end so model swap happens only twice)
    for r_model in [
        "cross-encoder/ettin-reranker-150m-v1",
        "cross-encoder/ettin-reranker-400m-v1",
    ]:
        candidates.append((f"reranker={r_model}", {"reranker_model": r_model, "rerank_blend_alpha": 0.0}))
        candidates.append((f"reranker={r_model} blend=0.35", {"reranker_model": r_model, "rerank_blend_alpha": 0.35}))

    keeps_since_val = 0

    for idx, (desc, patch_dict) in enumerate(candidates[: args.max_trials], 1):
        # Verify frozen harness integrity
        for p_str, expected_h in frozen_hashes.items():
            if _sha256_file(REPO_ROOT / p_str) != expected_h:
                raise RuntimeError(f"Frozen file modified: {p_str}")

        trial_params = {**incumbent_params, **patch_dict}
        trial_blend = float(trial_params["rerank_blend_alpha"])
        trial_settings = Settings(**trial_params)

        try:
            # Fast cached-query evaluation during search; verify live query embed latency on candidate keeps
            cand_j, cand_ds, cand_p95, cand_pooled = _run_eval(
                "dev", trial_settings, rerank_blend_alpha=trial_blend, measure_latency=False
            )
        except Exception as exc:
            _append_tsv(_git_short_sha(), 0.0, 0.0, "crash", f"{desc} ({type(exc).__name__}: {exc})")
            print(f"[{idx}] CRASH {desc}: {exc}", flush=True)
            continue

        delta_j = cand_j - incumbent_j
        boot_p = paired_bootstrap_prob(incumbent_pooled, cand_pooled)
        max_drop = max((incumbent_ds.get(d, 0.0) - cand_ds.get(d, 0.0)) for d in ALL_DATASETS)

        # If quality gates pass, confirm live end-to-end latency <= p95_cap_ms
        if delta_j >= args.min_delta_j and boot_p >= 0.90 and max_drop <= 0.01:
            _, _, cand_p95, _ = _run_eval(
                "dev", trial_settings, rerank_blend_alpha=trial_blend, measure_latency=True
            )

        should_keep = (
            delta_j >= args.min_delta_j
            and boot_p >= 0.90
            and max_drop <= 0.01
            and cand_p95 <= args.p95_cap_ms
        )

        if should_keep:
            _update_config_defaults(trial_params)
            if not _run_pytest():
                _git_reset_last()
                _append_tsv(_git_short_sha(), cand_j, cand_p95, "discard", f"{desc} (pytest failed)")
                print(f"[{idx}] DISCARD (pytest fail) {desc}", flush=True)
                continue
            commit_sha = _git_commit(f"autoresearch: keep {desc} (J={cand_j:.4f}, p95={cand_p95:.1f}ms)")
            incumbent_j = cand_j
            incumbent_ds = cand_ds
            incumbent_pooled = cand_pooled
            incumbent_params = trial_params
            keeps_since_val += 1
            _append_tsv(commit_sha, cand_j, cand_p95, "keep", f"{desc} (dJ=+{delta_j:.4f}, p={boot_p:.2f})")
            print(f"[{idx}] KEEP {commit_sha} {desc}: J={cand_j:.6f} (+{delta_j:.4f}), p95={cand_p95:.1f}ms", flush=True)

            if keeps_since_val >= 10:
                vj, _, vp95, _ = _run_eval(
                    "val", trial_settings, rerank_blend_alpha=trial_blend, measure_latency=True, hotpot_only_latency=True
                )
                print(f"[Val Check] val J={vj:.6f} (last={last_val_j:.6f}) p95={vp95:.1f}ms", flush=True)
                if vj < last_val_j:
                    print(f"Validation regressed; rolling back to {last_val_sha}", flush=True)
                    subprocess.run(["git", "reset", "--hard", last_val_sha], cwd=REPO_ROOT, check=True)
                    break
                last_val_j = vj
                last_val_sha = commit_sha
                keeps_since_val = 0
        else:
            reason = []
            if delta_j < args.min_delta_j:
                reason.append(f"dJ={delta_j:+.4f}")
            if boot_p < 0.90:
                reason.append(f"p={boot_p:.2f}")
            if max_drop > 0.01:
                reason.append(f"drop={max_drop:.4f}")
            if cand_p95 > args.p95_cap_ms:
                reason.append(f"p95={cand_p95:.1f}ms")
            _append_tsv(_git_short_sha(), cand_j, cand_p95, "discard", f"{desc} ({', '.join(reason)})")
            print(f"[{idx}] DISCARD {desc}: J={cand_j:.6f} ({', '.join(reason)})", flush=True)

    # Final held-out validation across ALL strategies and models (incl. 256d and native)
    final_settings = Settings(**incumbent_params)
    final_val = {}
    prev_m = None
    for m_name, dim in [
        ("google/embeddinggemma-2", 256),
        ("google/embeddinggemma-2", 768),
        ("perplexity-ai/pplx-embed-v2-context-0.6b", None),
        ("perplexity-ai/pplx-embed-v2-context-0.6b", 768),
    ]:
        if prev_m != m_name:
            get_local_transformer.cache_clear()
            _free_cuda()
            prev_m = m_name
        m_key = f"{m_name}_{dim or 'native'}d"
        final_val[m_key] = {}
        for ds in ALL_DATASETS:
            final_val[m_key][ds] = evaluate_dataset(
                ds,
                m_name,
                dim,
                "val",
                settings=final_settings,
                rerank_blend_alpha=float(incumbent_params["rerank_blend_alpha"]),
                measure_e2e_latency=True,
            )["summary"]

    out_summary = {
        "incumbent_commit": _git_short_sha(),
        "incumbent_params": incumbent_params,
        "rerank_blend_alpha": float(incumbent_params["rerank_blend_alpha"]),
        "val_summary": final_val,
    }
    (CHECKPOINT_DIR / "track_a_final_val.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("Track A complete ->", CHECKPOINT_DIR / "track_a_final_val.json")


if __name__ == "__main__":
    main()
