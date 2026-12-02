#!/usr/bin/env python3
"""Track B External E2E Comparative Benchmark for DepthAPI.

Runs real PostgreSQL (pgvector 001-008) + FastAPI retrieval/gating/ordering + LLM synthesis
on 250 HotpotQA questions (200 answerable + 50 unanswerable with gold docs withheld)
across BOTH 768d embedders (`google/embeddinggemma-2` and `perplexity-ai/pplx-embed-v2-context-0.6b`).

Arms:
1. closed_book (1x)
2. bm25_rag (1x via bm25s)
3. vanilla_dense (dense_search_v5 top-5, no graph/rerank/CRAG) x 2 embedders
4. depthapi_d3 (depth=3, dense-first + v7/008 hybrid + auto graph + gated rerank + CRAG) x 2 embedders
5. depthapi_d5 (depth=5, forced rerank + U-shaped ordering) x 2 embedders
"""
from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import os
import re
import string
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid5

import asyncpg
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from api.adapters import pg_adapter
from api.config import get_settings
from api.routers.ingest import _chunk_document, _store_document
from api.routers.query import QueryRequest, _retrieve
from api.services.inference.inference import (
    _citation_system_prompt,
    _numbered_sources,
    looks_like_abstention,
    strip_thinking_blocks,
)
from api.services.rag.context_processing import reorder_lost_in_the_middle
from api.services.rag.embeddings import _encode_with_local_model, _vector_literal, get_local_transformer
from api.services.rag.graph.concept_extractor import extract_concepts_and_edges
from api.services.rag.reranker import get_reranker_service
from api.services.security.api_key_auth import ApiKeyRecord
from bench.evaluate import compute_metrics
from bench.prepare import CACHE_ROOT
from scripts.benchmark_beir import bm25_tokenize, build_lexical_index

OUT_DIR = REPO_ROOT / "results" / "reports"
DEV_API_KEY_UUID = UUID("00000000-0000-0000-0000-000000000001")
DEV_API_KEY_RAW = "sk-depth-dev-local-0000000000000000"

EMBEDDER_SPECS = [
    ("gemma", "google/embeddinggemma-2", "depthapi_gemma"),
    ("pplx", "perplexity-ai/pplx-embed-v2-context-0.6b", "depthapi_pplx"),
]


def _normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def _extract_final_answer(raw_answer: str) -> str:
    cleaned = strip_thinking_blocks(raw_answer or "")
    m = re.search(r"final\s*answer\s*:\s*(.+)$", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    if m:
        ans = m.group(1).strip()
    else:
        lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
        ans = lines[-1] if lines else ""
    return re.sub(r"\[\d+\]", "", ans).strip()


def compute_em_f1(pred: str, gold: str) -> tuple[float, float]:
    p_norm = _normalize_answer(pred)
    g_norm = _normalize_answer(gold)
    em = 1.0 if p_norm == g_norm else 0.0
    p_toks = p_norm.split()
    g_toks = g_norm.split()
    if not p_toks or not g_toks:
        return em, (1.0 if p_toks == g_toks else 0.0)
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = (2 * prec * rec) / (prec + rec)
    return em, f1


def _is_refusal(answer: str, confidence: str | None = None) -> bool:
    if confidence == "insufficient":
        return True
    low = (answer or "").lower()
    return looks_like_abstention(low) or any(
        p in low for p in ("i don't know", "i do not know", "cannot answer", "not mentioned", "no information", "not enough information")
    )


async def bulk_load_db(
    *,
    dsn: str,
    model_name: str,
    corpus: dict[str, str],
    collection_name: str = "hotpotqa_track_b",
    batch_size: int = 128,
) -> dict[str, str]:
    """Bulk chunk, batch-embed (768d), extract graph, and persist into Postgres via _store_document."""
    conn_init = await asyncpg.connect(dsn)
    try:
        await conn_init.execute(
            """
            INSERT INTO api_keys (id, key_hash, plan, monthly_token_budget)
            VALUES ($1, encode(digest($2, 'sha256'), 'hex'), 'enterprise', 0)
            ON CONFLICT (key_hash) DO UPDATE SET id = EXCLUDED.id;
            """,
            DEV_API_KEY_UUID,
            DEV_API_KEY_RAW,
        )
        existing_cnt = await conn_init.fetchval("SELECT count(*) FROM knowledge_chunks")
        if existing_cnt and existing_cnt >= len(corpus) * 0.9:
            print(f"[DB {dsn.rsplit('/', 1)[-1]}] Already loaded ({existing_cnt} chunks). Building title map...")
            rows = await conn_init.fetch("SELECT id, filename, content_hash FROM knowledge_documents")
            hash_to_id = {r["content_hash"]: str(r["id"]) for r in rows}
            title_to_doc_id: dict[str, str] = {}
            for r in rows:
                if r["filename"]:
                    title_to_doc_id[r["filename"]] = str(r["id"])
            for title, text in corpus.items():
                if title not in title_to_doc_id:
                    ch = hashlib.sha256(text.encode("utf-8")).hexdigest()
                    if ch in hash_to_id:
                        title_to_doc_id[title] = hash_to_id[ch]
            return title_to_doc_id

        # Drop vector indexes for fast bulk insert
        await conn_init.execute("DROP INDEX IF EXISTS knowledge_chunks_embedding_hnsw;")
        await conn_init.execute("DROP INDEX IF EXISTS knowledge_chunks_embedding_half_hnsw;")
    finally:
        await conn_init.close()

    # 1. Chunk & extract graph offline
    doc_records: list[dict[str, Any]] = []
    all_chunk_texts: list[str] = []
    chunk_slices: list[tuple[int, int]] = []
    col_id = uuid5(NAMESPACE_URL, f"collection:{collection_name}")

    for title, text in corpus.items():
        chunks = _chunk_document(text, None)
        start = len(all_chunk_texts)
        all_chunk_texts.extend(c.content for c in chunks)
        end = len(all_chunk_texts)
        graph = extract_concepts_and_edges(
            raw_text=text,
            chunks=chunks,
            document_title=title,
            user_metadata={"ext_title": title},
        )
        chash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        doc_records.append(
            {
                "title": title,
                "raw_text": text,
                "content_hash": chash,
                "document_id": uuid5(NAMESPACE_URL, f"hotpotqa:{title}"),
                "chunks": chunks,
                "slice": (start, end),
                "graph": graph,
            }
        )

    # 2. Batch-embed all chunks at 768d (match embed_texts cache key fp16=None)
    model = get_local_transformer(model_name, max_seq_length=512)
    if model is None:
        raise RuntimeError(f"Could not load embedder {model_name}")
    t0 = time.perf_counter()
    embs_np = _encode_with_local_model(
        model,
        model_name,
        all_chunk_texts,
        is_query=False,
        batch_size=16 if ("pplx" in model_name or "gemma" in model_name.lower()) else 64,
        dim=768,
        show_progress_bar=True,
    )
    print(f"[Embed {model_name}] Embedded {len(all_chunk_texts)} chunks in {time.perf_counter() - t0:.1f}s")
    emb_literals = [_vector_literal(row.round(8).tolist()) for row in embs_np]

    # 3. Persist concurrently into Postgres
    pool = await asyncpg.create_pool(dsn, min_size=4, max_size=8)
    sem = asyncio.Semaphore(6)
    title_to_doc_id: dict[str, str] = {}
    hash_to_doc_id: dict[str, str] = {}

    async def _persist_one(rec: dict[str, Any]) -> None:
        s, e = rec["slice"]
        async with sem:
            async with pool.acquire() as conn:
                async with conn.transaction():
                    resp = await _store_document(
                        conn,
                        raw_text=rec["raw_text"],
                        content_hash=rec["content_hash"],
                        document_id=rec["document_id"],
                        collection_id=col_id,
                        owner_id=DEV_API_KEY_UUID,
                        filename=rec["title"],
                        source_url=None,
                        collection_name=collection_name,
                        user_metadata={"ext_title": rec["title"]},
                        chunks=rec["chunks"],
                        embeddings=emb_literals[s:e],
                        graph=rec["graph"],
                    )
                    title_to_doc_id[rec["title"]] = resp.document_id
                    hash_to_doc_id[rec["content_hash"]] = resp.document_id

    await asyncio.gather(*(_persist_one(r) for r in doc_records))
    for r in doc_records:
        if r["title"] not in title_to_doc_id:
            title_to_doc_id[r["title"]] = hash_to_doc_id[r["content_hash"]]

    # 4. Rebuild vector indexes & ANALYZE
    async with pool.acquire() as conn:
        await conn.execute("SET maintenance_work_mem = '512MB';")
        await conn.execute(
            "CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_hnsw ON knowledge_chunks USING hnsw (embedding vector_cosine_ops);"
        )
        has_half = await conn.fetchval(
            "SELECT EXISTS (SELECT 1 FROM information_schema.columns WHERE table_name='knowledge_chunks' AND column_name='embedding_half')"
        )
        if has_half:
            await conn.execute(
                "CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_half_hnsw ON knowledge_chunks USING hnsw (embedding_half halfvec_cosine_ops) WITH (m = 16, ef_construction = 128);"
            )
        await conn.execute("ANALYZE knowledge_chunks;")
        await conn.execute("ANALYZE knowledge_concepts;")
        await conn.execute("ANALYZE knowledge_edges;")
    await pool.close()
    print(f"[DB {dsn.rsplit('/', 1)[-1]}] Loaded {len(doc_records)} docs & rebuilt HNSW indexes.")
    return title_to_doc_id


async def retrieve_phase(
    *,
    queries: list[dict[str, Any]],
    corpus: dict[str, str],
    db_base_url: str,
) -> dict[str, list[dict[str, Any]]]:
    """Phase 2: Run retrieval-only across BM25 and both Postgres DBs with LLM idle."""
    retrieval_out: dict[str, list[dict[str, Any]]] = {}

    # 1. BM25-only arm (embedder-independent)
    bm25, bm25_doc_ids = build_lexical_index(corpus)
    bm25_rows: list[dict[str, Any]] = []
    for q in queries:
        t0 = time.perf_counter()
        tok = bm25_tokenize([q["question"]])[0]
        if tok:
            scores = bm25.get_scores(tok)
            top_idx = np.argsort(-scores)[:5]
            top_titles = [bm25_doc_ids[i] for i in top_idx]
        else:
            top_titles = []
        lat_ms = (time.perf_counter() - t0) * 1000.0
        ctxs = [{"content": corpus[t], "document_id": t, "title": t, "score": 1.0} for t in top_titles]
        bm25_rows.append(
            {
                "id": q["id"],
                "retrieved_ids": top_titles,
                "contexts": ctxs,
                "ordered_contexts": ctxs,
                "confidence": "high" if ctxs else "insufficient",
                "latency_ms": round(lat_ms, 2),
                "metadata": {"retrieval_mode": "bm25", "rerank_applied": False, "graph_hops": 0},
            }
        )
    retrieval_out["bm25_rag"] = bm25_rows

    # 2. Postgres arms for both embedders
    fake_key = ApiKeyRecord(id=str(DEV_API_KEY_UUID), plan="pro", is_pro=True)
    for tag, model_name, db_name in EMBEDDER_SPECS:
        dsn = f"{db_base_url.rstrip('/')}/{db_name}"
        os.environ["DATABASE_URL"] = dsn
        os.environ["EMBEDDING_PROVIDER"] = "local"
        os.environ["EMBEDDING_MODEL"] = model_name
        os.environ["EMBEDDING_DIMENSION"] = "768"
        os.environ["EMBEDDING_STRICT"] = "1"
        get_settings.cache_clear()
        get_local_transformer.cache_clear()
        get_reranker_service.cache_clear()

        title_to_doc_id = await bulk_load_db(dsn=dsn, model_name=model_name, corpus=corpus)
        doc_id_to_title = {v: k for k, v in title_to_doc_id.items()}

        await pg_adapter.init_pool(dsn)
        try:
            async with pg_adapter.get_pool().acquire() as conn:
                await conn.execute("SET hnsw.ef_search = 64;")

            # Warmup
            for wq in queries[:5]:
                req = QueryRequest(query=wq["question"], depth=3, bypass_cache=True)
                await _retrieve(req, fake_key)

            for arm_name, mode in [
                (f"vanilla_dense_{tag}", "vanilla"),
                (f"depthapi_d3_{tag}", "d3"),
                (f"depthapi_d5_{tag}", "d5"),
            ]:
                arm_rows: list[dict[str, Any]] = []
                for q in queries:
                    t0 = time.perf_counter()
                    if mode == "vanilla":
                        q_emb = (await _embed_query_direct(q["question"]))[0]
                        rows = await pg_adapter.execute_rpc(
                            "dense_search_v5",
                            {"query_embedding": q_emb, "collection_filter": None, "api_key_filter": DEV_API_KEY_UUID},
                        )
                        ctxs = rows[:5]
                        ordered = ctxs
                        conf = "high" if ctxs else "insufficient"
                        meta = {"retrieval_mode": "dense_vanilla", "rerank_applied": False, "graph_hops": 0}
                    else:
                        depth = 3 if mode == "d3" else 5
                        req = QueryRequest(query=q["question"], depth=depth, bypass_cache=True, explain=True)
                        ctxs, ordered, meta, _, conf = await _retrieve(req, fake_key)
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    ret_doc_ids = [str(c.get("document_id") or "") for c in ctxs]
                    ret_titles = [doc_id_to_title.get(did, did) for did in ret_doc_ids]
                    arm_rows.append(
                        {
                            "id": q["id"],
                            "retrieved_ids": ret_titles,
                            "contexts": ctxs,
                            "ordered_contexts": ordered,
                            "confidence": conf,
                            "latency_ms": round(lat_ms, 2),
                            "metadata": meta,
                        }
                    )
                retrieval_out[arm_name] = arm_rows
        finally:
            await pg_adapter.close_pool()

        get_local_transformer.cache_clear()
        get_reranker_service.cache_clear()
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return retrieval_out


async def _embed_query_direct(text: str) -> list[str]:
    from api.services.rag.embeddings import embed_texts

    return await embed_texts([text], is_query=True)


async def generate_and_judge(
    *,
    queries: list[dict[str, Any]],
    retrieval_out: dict[str, list[dict[str, Any]]],
    llm_base_url: str,
    llm_model: str,
    checkpoint_path: Path,
    concurrency: int = 8,
) -> dict[str, list[dict[str, Any]]]:
    """Phase 3 & 4: Generate answers + run Qwen3.5-4B judge against gold answers."""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(base_url=llm_base_url, api_key="local", timeout=180.0)
    q_by_id = {q["id"]: q for q in queries}

    # Build arm map including closed-book
    arms: dict[str, list[dict[str, Any]]] = {
        "closed_book": [
            {
                "id": q["id"],
                "retrieved_ids": [],
                "contexts": [],
                "ordered_contexts": [],
                "confidence": "high",
                "latency_ms": 0.0,
                "metadata": {"retrieval_mode": "closed_book"},
            }
            for q in queries
        ],
        **retrieval_out,
    }

    existing: dict[tuple[str, str], dict[str, Any]] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            existing[(r["arm"], r["id"])] = r

    sem = asyncio.Semaphore(max(1, concurrency))
    final_arms: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arms}
    write_lock = asyncio.Lock()

    async def _run_one(arm: str, row: dict[str, Any]) -> dict[str, Any]:
        qid = row["id"]
        if (arm, qid) in existing:
            return existing[(arm, qid)]

        q = q_by_id[qid]
        ordered = row["ordered_contexts"]
        conf = row["confidence"]
        prompt_tokens = 0
        completion_tokens = 0

        if conf == "insufficient" and arm != "closed_book":
            raw_ans = "I could not find sufficient matching documentation in your collection to answer this query reliably.\nFinal answer: I don't know"
        else:
            if arm == "closed_book":
                sys_p = "Answer the question concisely. End with a final line: Final answer: <short answer in <=8 words or yes/no>."
                usr_p = f"Question: {q['question']}"
            else:
                sys_p = (
                    _citation_system_prompt()
                    + " End with a final line: Final answer: <short answer in <=8 words, yes/no, or I don't know if context is insufficient>."
                )
                usr_p = f"Question: {q['question']}\n\nKnowledge:\n{_numbered_sources(ordered)}"

            async with sem:
                resp = await client.chat.completions.create(
                    model=llm_model,
                    temperature=0.0,
                    max_tokens=128,
                    messages=[
                        {"role": "system", "content": sys_p},
                        {"role": "user", "content": usr_p},
                    ],
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            raw_ans = strip_thinking_blocks(resp.choices[0].message.content or "")
            if resp.usage:
                prompt_tokens = resp.usage.prompt_tokens or 0
                completion_tokens = resp.usage.completion_tokens or 0

        final_ans = _extract_final_answer(raw_ans)
        em, f1 = (0.0, 0.0) if q["unanswerable"] else compute_em_f1(final_ans, q["answer"])
        refused = _is_refusal(raw_ans, conf)

        # Judge on answerable questions
        judge_correct = None
        if not q["unanswerable"]:
            judge_prompt = (
                'Return strict JSON only: {"correct": 0 or 1, "reason": "brief"}.\n'
                f"Question: {q['question']}\nGold Answer: {q['answer']}\nModel Answer: {final_ans}"
            )
            async with sem:
                jresp = await client.chat.completions.create(
                    model=llm_model,
                    temperature=0.0,
                    max_tokens=96,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": judge_prompt}],
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            jtxt = strip_thinking_blocks(jresp.choices[0].message.content or "{}")
            try:
                judge_correct = int(json.loads(jtxt).get("correct", 0))
            except Exception:
                m_json = re.search(r"\{[^{}]*\}", jtxt, flags=re.DOTALL)
                if m_json:
                    try:
                        judge_correct = int(json.loads(m_json.group(0)).get("correct", 0))
                    except Exception:
                        judge_correct = 1 if f1 >= 0.5 else 0
                else:
                    judge_correct = 1 if f1 >= 0.5 else 0

        # Citation grounding check
        cited_nums = [int(m) for m in re.findall(r"\[(\d+)\]", raw_ans)]
        valid_cites = [n for n in cited_nums if 1 <= n <= len(ordered)]
        cite_valid_rate = (len(valid_cites) / len(cited_nums)) if cited_nums else (1.0 if refused else 0.0)
        gold_set = set(q["gold_titles"])
        gold_cited = any(
            (row["retrieved_ids"][n - 1] in gold_set if n - 1 < len(row["retrieved_ids"]) else False)
            for n in valid_cites
        )

        # Retrieval metrics (for answerable queries)
        ret_m = {"ndcg@10": 0.0, "recall@10": 0.0, "mrr@10": 0.0}
        recall5 = 0.0
        if not q["unanswerable"] and arm != "closed_book":
            qrel = {t: 1 for t in gold_set}
            ret_m = compute_metrics(row["retrieved_ids"], qrel, k=10)
            recall5 = compute_metrics(row["retrieved_ids"], qrel, k=5)["recall@10"]

        out_row = {
            "arm": arm,
            "id": qid,
            "unanswerable": q["unanswerable"],
            "raw_answer": raw_ans,
            "final_answer": final_ans,
            "gold_answer": q["answer"],
            "em": em,
            "f1": f1,
            "judge_correct": judge_correct,
            "refused": refused,
            "cite_valid_rate": cite_valid_rate,
            "gold_cited": gold_cited,
            "recall@5": recall5,
            "recall@10": ret_m["recall@10"],
            "mrr@10": ret_m["mrr@10"],
            "ndcg@10": ret_m["ndcg@10"],
            "latency_ms": row["latency_ms"],
            "rerank_applied": bool(row["metadata"].get("rerank_applied", False)),
            "graph_hops": int(row["metadata"].get("graph_hops", 0) or 0),
            "confidence": conf,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        }
        async with write_lock:
            with checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(out_row) + "\n")
        return out_row

    for arm, arm_rows in arms.items():
        filtered_rows = [r for r in arm_rows if r["id"] in q_by_id]
        print(f"[Track B Gen+Judge] Running arm={arm} ({len(filtered_rows)} queries)...", flush=True)
        arm_results: list[dict[str, Any]] = []
        for start in range(0, len(filtered_rows), 24):
            chunk = filtered_rows[start : start + 24]
            arm_results.extend(await asyncio.gather(*(_run_one(arm, r) for r in chunk)))
        final_arms[arm] = arm_results

    return final_arms


def summarize_and_save(final_arms: dict[str, list[dict[str, Any]]]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    table: dict[str, dict[str, Any]] = {}
    md_lines = [
        "# Track B External E2E Comparative Benchmark (HotpotQA 200q + Unanswerable 50q)",
        "",
        "| Arm | Doc R@5 | Doc MRR@10 | EM | Token F1 | Judge Acc | Refusal Acc (50q) | Cite Valid | p50 ms | p95 ms | Avg Tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arm, rows in final_arms.items():
        ans = [r for r in rows if not r["unanswerable"]]
        unans = [r for r in rows if r["unanswerable"]]
        lats = [r["latency_ms"] for r in rows]
        judges = [r["judge_correct"] for r in ans if r["judge_correct"] is not None]
        agree = [1.0 if ((r["judge_correct"] == 1) == (r["f1"] >= 0.5)) else 0.0 for r in ans if r["judge_correct"] is not None]

        stats = {
            "doc_recall@5": round(float(np.mean([r["recall@5"] for r in ans])), 4),
            "doc_recall@10": round(float(np.mean([r["recall@10"] for r in ans])), 4),
            "doc_mrr@10": round(float(np.mean([r["mrr@10"] for r in ans])), 4),
            "ndcg@10": round(float(np.mean([r["ndcg@10"] for r in ans])), 4),
            "em": round(float(np.mean([r["em"] for r in ans])), 4),
            "f1": round(float(np.mean([r["f1"] for r in ans])), 4),
            "judge_acc": round(float(np.mean(judges)), 4) if judges else 0.0,
            "judge_f1_agreement": round(float(np.mean(agree)), 4) if agree else 0.0,
            "refusal_acc_50q": round(float(np.mean([1.0 if r["refused"] else 0.0 for r in unans])), 4) if unans else 0.0,
            "cite_valid_rate": round(float(np.mean([r["cite_valid_rate"] for r in ans])), 4),
            "p50_ms": round(float(np.percentile(lats, 50)), 2),
            "p95_ms": round(float(np.percentile(lats, 95)), 2),
            "rerank_rate": round(float(np.mean([1.0 if r["rerank_applied"] else 0.0 for r in rows])), 4),
            "avg_tokens": round(float(np.mean([r["prompt_tokens"] + r["completion_tokens"] for r in rows])), 1),
        }
        table[arm] = stats
        md_lines.append(
            f"| `{arm}` | {stats['doc_recall@5']:.4f} | {stats['doc_mrr@10']:.4f} | {stats['em']:.4f} | {stats['f1']:.4f} | "
            f"{stats['judge_acc']:.4f} | {stats['refusal_acc_50q']:.4f} | {stats['cite_valid_rate']:.4f} | "
            f"{stats['p50_ms']:.1f} | {stats['p95_ms']:.1f} | {stats['avg_tokens']:.0f} |"
        )

    (OUT_DIR / "external_e2e_comparison.json").write_text(json.dumps(table, indent=2), encoding="utf-8")
    (OUT_DIR / "external_e2e_comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n".join(md_lines))


def main() -> None:
    parser = argparse.ArgumentParser(description="Track B Postgres+FastAPI+LLM E2E benchmark")
    parser.add_argument("--db-base-url", default="postgresql://depthapi:depthapi@127.0.0.1:5432")
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--llm-model", default="Qwen/Qwen3.5-4B")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--limit-queries", type=int, default=0)
    parser.add_argument("--retrieval-only", action="store_true")
    args = parser.parse_args()

    track_b_path = CACHE_ROOT / "splits" / "track_b_250.json"
    data = json.loads(track_b_path.read_text(encoding="utf-8"))
    queries: list[dict[str, Any]] = data["queries"]
    if args.limit_queries > 0:
        queries = queries[: args.limit_queries]
    corpus: dict[str, str] = data["corpus"]

    retrieval_cache = OUT_DIR / "track_b_retrieval_cache.json"
    if retrieval_cache.exists():
        retrieval_out = json.loads(retrieval_cache.read_text(encoding="utf-8"))
    else:
        retrieval_out = asyncio.run(retrieve_phase(queries=queries, corpus=corpus, db_base_url=args.db_base_url))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        retrieval_cache.write_text(json.dumps(retrieval_out, default=str), encoding="utf-8")

    if args.retrieval_only:
        print("Retrieval phase complete ->", retrieval_cache)
        return

    ckpt = OUT_DIR / "track_b_gen_checkpoint.jsonl"
    final_arms = asyncio.run(
        generate_and_judge(
            queries=queries,
            retrieval_out=retrieval_out,
            llm_base_url=args.llm_base_url,
            llm_model=args.llm_model,
            checkpoint_path=ckpt,
            concurrency=args.concurrency,
        )
    )
    summarize_and_save(final_arms)


if __name__ == "__main__":
    main()
