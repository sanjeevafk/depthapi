#!/usr/bin/env python3
"""Frozen data preparation and embedding cache builder for Track A & Track B.

DO NOT MODIFY DURING AUTORESEARCH HILL-CLIMBING.
Builds deterministic dev/val splits for BEIR (nfcorpus, scifact, arguana) and
HotpotQA (distractor validation with hard negatives, strictly disjoint from Track B's 250q).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.services.rag.embeddings import _encode_with_local_model, get_local_transformer
from api.services.rag.graph.concept_extractor import extract_concepts_and_edges
from scripts.benchmark_beir import download_and_extract_dataset, load_beir_data

CACHE_ROOT = REPO_ROOT / "datasets" / "benchmarks" / "autoresearch_cache"
BEIR_CACHE_DIR = REPO_ROOT / "datasets" / "benchmarks" / "beir_cache"

BEIR_SMALL = ("nfcorpus", "scifact", "arguana")
MODELS_TO_PREP = (
    "google/embeddinggemma-2",
    "perplexity-ai/pplx-embed-v2-context-0.6b",
)


def _norm_q(text: str) -> str:
    return " ".join((text or "").lower().split())


def _is_dev_split(dataset: str, qid: str) -> bool:
    digest = hashlib.sha1(f"{dataset}:{qid}".encode("utf-8")).hexdigest()
    return (int(digest, 16) % 10) < 5


def _prepare_hotpotqa(out_dir: Path, seed: int = 42, target_corpus_size: int = 10000) -> dict[str, Any]:
    """Load HotpotQA distractor validation, carve out disjoint Track B (250q) & Track A (400q)."""
    from datasets import load_dataset

    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "splits_manifest.json"
    if manifest_path.exists() and (out_dir / "track_b_250.json").exists() and (out_dir / "hotpotqa_track_a.json").exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))

    ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
    rows = list(ds)
    rng = random.Random(seed)
    indices = list(range(len(rows)))
    rng.shuffle(indices)

    # First 250 unique normalized questions -> Track B (200 answerable + 50 unanswerable)
    track_b_rows: list[dict[str, Any]] = []
    track_b_qs: set[str] = set()
    used_indices: set[int] = set()

    for idx in indices:
        row = rows[idx]
        nq = _norm_q(row["question"])
        if nq in track_b_qs:
            continue
        track_b_qs.add(nq)
        used_indices.add(idx)
        gold_titles = sorted(set(row["supporting_facts"]["title"]))
        track_b_rows.append(
            {
                "id": str(row["id"]),
                "question": row["question"],
                "answer": row["answer"],
                "type": row.get("type", ""),
                "level": row.get("level", ""),
                "gold_titles": gold_titles,
                "unanswerable": len(track_b_rows) >= 200,
            }
        )
        if len(track_b_rows) >= 250:
            break

    # Next 400 disjoint questions -> Track A (200 dev + 200 val)
    track_a_queries: dict[str, str] = {}
    track_a_qrels: dict[str, dict[str, int]] = {}
    track_a_dev_qids: list[str] = []
    track_a_val_qids: list[str] = []

    # Paragraph store keyed by title -> joined text
    title_to_text: dict[str, str] = {}
    gold_titles_track_a: set[str] = set()
    hard_neg_titles_track_a: set[str] = set()

    for row in rows:
        ctx = row["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            t = str(title).strip()
            txt = " ".join(str(s).strip() for s in sents if str(s).strip())
            if t and txt and t not in title_to_text:
                title_to_text[t] = f"{t}. {txt}"

    for idx in indices:
        if idx in used_indices:
            continue
        row = rows[idx]
        nq = _norm_q(row["question"])
        if nq in track_b_qs:
            continue
        qid = str(row["id"])
        gold_titles = sorted(set(row["supporting_facts"]["title"]))
        ctx_titles = [str(t).strip() for t in row["context"]["title"]]
        if not gold_titles or not all(t in title_to_text for t in gold_titles):
            continue

        track_a_queries[qid] = row["question"]
        track_a_qrels[qid] = {t: 1 for t in gold_titles}
        gold_titles_track_a.update(gold_titles)
        for ct in ctx_titles:
            if ct not in gold_titles:
                hard_neg_titles_track_a.add(ct)

        if len(track_a_dev_qids) < 200 and (_is_dev_split("hotpotqa", qid) or len(track_a_val_qids) >= 200):
            track_a_dev_qids.append(qid)
        elif len(track_a_val_qids) < 200:
            track_a_val_qids.append(qid)
        if len(track_a_dev_qids) >= 200 and len(track_a_val_qids) >= 200:
            break

    # Build Track A corpus (~10k docs): gold + hard negatives + deterministic fill
    corpus_titles = list(gold_titles_track_a | hard_neg_titles_track_a)
    corpus_set = set(corpus_titles)
    for t in sorted(title_to_text.keys()):
        if len(corpus_titles) >= target_corpus_size:
            break
        if t not in corpus_set:
            corpus_titles.append(t)
            corpus_set.add(t)

    track_a_corpus = {t: title_to_text[t] for t in corpus_titles}
    track_a_doc_titles = {t: t for t in corpus_titles}

    # Build Track B corpus (~10k docs from first 1,000 validation rows, excluding the 50 unanswerable gold titles)
    unans_gold_titles = {t for r in track_b_rows if r["unanswerable"] for t in r["gold_titles"]}
    ans_gold_titles = {t for r in track_b_rows if not r["unanswerable"] for t in r["gold_titles"]}
    # Remove any unanswerable gold title only if it does not collide with an answerable gold title
    protected_remove = unans_gold_titles - ans_gold_titles
    for r in track_b_rows:
        if r["unanswerable"]:
            r["removed_titles"] = sorted(t for t in r["gold_titles"] if t in protected_remove)

    track_b_corpus: dict[str, str] = {}
    for t in sorted(ans_gold_titles):
        if t in title_to_text:
            track_b_corpus[t] = title_to_text[t]
    for row in rows[:1200]:
        for t in row["context"]["title"]:
            ts = str(t).strip()
            if ts in protected_remove or ts in track_b_corpus:
                continue
            if ts in title_to_text:
                track_b_corpus[ts] = title_to_text[ts]
            if len(track_b_corpus) >= target_corpus_size:
                break
        if len(track_b_corpus) >= target_corpus_size:
            break

    # Assert zero leakage between Track A and Track B
    a_qs = {_norm_q(q) for q in track_a_queries.values()}
    assert not (a_qs & track_b_qs), "Data leakage detected between Track A and Track B!"

    (out_dir / "track_b_250.json").write_text(
        json.dumps({"queries": track_b_rows, "corpus": track_b_corpus}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "hotpotqa_track_a.json").write_text(
        json.dumps(
            {
                "corpus": track_a_corpus,
                "titles": track_a_doc_titles,
                "queries": track_a_queries,
                "qrels": track_a_qrels,
                "dev_qids": track_a_dev_qids,
                "val_qids": track_a_val_qids,
            }
        ),
        encoding="utf-8",
    )
    meta = {
        "track_a_corpus_docs": len(track_a_corpus),
        "track_a_dev_queries": len(track_a_dev_qids),
        "track_a_val_queries": len(track_a_val_qids),
        "track_b_corpus_docs": len(track_b_corpus),
        "track_b_queries": len(track_b_rows),
    }
    manifest_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _prepare_beir_dataset(dataset_name: str, out_dir: Path, cap_per_split: int = 400) -> dict[str, Any]:
    out_file = out_dir / f"{dataset_name}_track_a.json"
    if out_file.exists():
        data = json.loads(out_file.read_text(encoding="utf-8"))
        return {
            "docs": len(data["corpus"]),
            "dev_queries": len(data["dev_qids"]),
            "val_queries": len(data["val_qids"]),
        }

    data_dir = download_and_extract_dataset(dataset_name, BEIR_CACHE_DIR)
    corpus, queries, qrels, titles = load_beir_data(data_dir, limit_docs=None, limit_queries=None)

    dev_qids: list[str] = []
    val_qids: list[str] = []
    for qid in sorted(queries.keys()):
        if _is_dev_split(dataset_name, qid):
            if len(dev_qids) < cap_per_split:
                dev_qids.append(qid)
        else:
            if len(val_qids) < cap_per_split:
                val_qids.append(qid)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_file.write_text(
        json.dumps(
            {
                "corpus": corpus,
                "titles": titles,
                "queries": queries,
                "qrels": qrels,
                "dev_qids": dev_qids,
                "val_qids": val_qids,
            }
        ),
        encoding="utf-8",
    )
    return {"docs": len(corpus), "dev_queries": len(dev_qids), "val_queries": len(val_qids)}


def _cache_key(model_name: str, max_seq_length: int, corpus_ids: list[str]) -> str:
    h = hashlib.sha1()
    h.update(f"{model_name}|max_seq={max_seq_length}|n={len(corpus_ids)}|".encode("utf-8"))
    for did in corpus_ids[:50] + corpus_ids[-50:]:
        h.update(did.encode("utf-8"))
    return h.hexdigest()[:16]


def precompute_embeddings(
    dataset_name: str,
    data_path: Path,
    model_name: str,
    max_seq_length: int = 512,
    batch_size: int = 16,
) -> Path:
    """Cache native-dimension normalized corpus + query embeddings for a dataset/model."""
    data = json.loads(data_path.read_text(encoding="utf-8"))
    corpus: dict[str, str] = data["corpus"]
    queries: dict[str, str] = data["queries"]
    selected_qids = sorted(set(data["dev_qids"]) | set(data["val_qids"]))
    doc_ids = list(corpus.keys())

    key = _cache_key(model_name, max_seq_length, doc_ids)
    safe_model = model_name.replace("/", "_")
    cache_path = CACHE_ROOT / "embeddings" / f"{dataset_name}_{safe_model}_{key}.npz"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists():
        return cache_path

    # Keep gemma in fp32 to avoid fp16 overflow; pplx runs cleanly in fp16 on CUDA
    use_fp16 = "pplx-embed" in model_name
    model = get_local_transformer(model_name, max_seq_length=max_seq_length, fp16=use_fp16)
    if model is None:
        raise RuntimeError(f"Failed to load {model_name}")

    doc_texts = [corpus[did] for did in doc_ids]
    q_texts = [queries[qid] for qid in selected_qids]

    doc_embs = _encode_with_local_model(
        model,
        model_name,
        doc_texts,
        is_query=False,
        batch_size=batch_size,
        dim=None,
        show_progress_bar=True,
    )
    q_embs = _encode_with_local_model(
        model,
        model_name,
        q_texts,
        is_query=True,
        batch_size=batch_size,
        dim=None,
        show_progress_bar=False,
    )

    np.savez_compressed(
        cache_path,
        doc_ids=np.array(doc_ids, dtype=object),
        qids=np.array(selected_qids, dtype=object),
        doc_embeddings=doc_embs.astype(np.float32),
        query_embeddings=q_embs.astype(np.float32),
    )
    print(f"Cached {dataset_name} ({model_name}): docs={doc_embs.shape}, queries={q_embs.shape} -> {cache_path}")
    return cache_path


def precompute_graph(dataset_name: str, data_path: Path) -> Path:
    """Cache extracted concept graph adjacency per dataset so trials are fast and uniform."""
    graph_path = CACHE_ROOT / "graphs" / f"{dataset_name}_graph.json"
    if graph_path.exists():
        return graph_path
    data = json.loads(data_path.read_text(encoding="utf-8"))
    corpus: dict[str, str] = data["corpus"]
    titles: dict[str, str] = data.get("titles", {})

    raw_entities = [t for t in titles.values() if len(t) >= 3]
    entity_catalog = raw_entities if len(raw_entities) <= 500 else None

    doc_concepts: dict[str, list[str]] = {}
    concept_docs: dict[str, list[str]] = {}
    concept_edges: dict[str, list[str]] = {}

    for did, text in corpus.items():
        g = extract_concepts_and_edges(
            raw_text=text,
            document_title=titles.get(did),
            known_entities=entity_catalog,
        )
        c_list = sorted({c.name.lower() for c in g.concepts})
        doc_concepts[did] = c_list
        for cn in c_list:
            concept_docs.setdefault(cn, []).append(did)
        for e in g.edges:
            s = e.source_concept.lower()
            t = e.target_concept.lower()
            concept_edges.setdefault(s, [])
            concept_edges.setdefault(t, [])
            if t not in concept_edges[s]:
                concept_edges[s].append(t)
            if s not in concept_edges[t]:
                concept_edges[t].append(s)

    graph_path.parent.mkdir(parents=True, exist_ok=True)
    graph_path.write_text(
        json.dumps(
            {
                "doc_concepts": doc_concepts,
                "concept_docs": concept_docs,
                "concept_edges": concept_edges,
            }
        ),
        encoding="utf-8",
    )
    return graph_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare frozen Track A/B datasets & embedding caches")
    parser.add_argument("--skip-embeddings", action="store_true", help="Only prepare splits/datasets, skip model inference")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-length", type=int, default=512)
    args = parser.parse_args()

    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    splits_dir = CACHE_ROOT / "splits"

    summary: dict[str, Any] = {}
    for ds in BEIR_SMALL:
        summary[ds] = _prepare_beir_dataset(ds, splits_dir)
    summary["hotpotqa"] = _prepare_hotpotqa(splits_dir)

    if not args.skip_embeddings:
        for ds in (*BEIR_SMALL, "hotpotqa"):
            data_path = splits_dir / f"{ds}_track_a.json"
            precompute_graph(ds, data_path)
            for model_name in MODELS_TO_PREP:
                precompute_embeddings(
                    ds,
                    data_path,
                    model_name,
                    max_seq_length=args.max_seq_length,
                    batch_size=args.batch_size,
                )

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
