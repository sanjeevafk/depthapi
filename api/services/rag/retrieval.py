"""Adaptive retrieval engine: negation algebra, intent routing, dense-first/RRF, reranking, and CRAG."""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Sequence
from typing import Any
from uuid import UUID

from fastapi import HTTPException

from api.config import get_settings
from api.domain.models import ChunkHit, RetrievalResult
from api.services.rag.embeddings import embed_texts
from api.services.rag.reranker import get_reranker_service
from api.storage import postgres as pg_store

log = logging.getLogger(__name__)

_NEGATION_KEYWORDS = frozenset({"not", "without", "except", "sans"})

_RELATIONAL_PATTERNS: list[re.Pattern[str]] = [
    re.compile(r"\b(depend(s|ency|encies|ent)?|depends\s+on)\b", re.IGNORECASE),
    re.compile(r"\b(lineage|provenance|origin(s)?)\b", re.IGNORECASE),
    re.compile(r"\b(connect(ed|ion|ions|s)?|link(ed|s)?|relations?(hip|hips)?)\b", re.IGNORECASE),
    re.compile(r"\b(upstream|downstream|caller(s)?|callee(s)?)\b", re.IGNORECASE),
    re.compile(r"\b(impact(s|ed)?|blast\s+radius|break(s)?\s+if)\b", re.IGNORECASE),
    re.compile(r"\b(hierarch(y|ical)|parent|child(ren)?|subclass(es)?|superclass(es)?)\b", re.IGNORECASE),
    re.compile(r"\b(architect(ure)?|flow|pipeline|interact(s|ion|ions)?)\b", re.IGNORECASE),
    re.compile(r"\bhow\s+does\s+.+\s+(relate|connect|interact|affect|interface)", re.IGNORECASE),
    re.compile(r"\b(what|who|which)\s+(uses|calls|imports|requires|references)\b", re.IGNORECASE),
    re.compile(r"\b(between\s+.+\s+and\s+.+)\b", re.IGNORECASE),
    re.compile(r"\b(trace|path\s+between|graph\s+of)\b", re.IGNORECASE),
]


def detect_graph_hops(query: str) -> int:
    """Detect whether a query benefits from concept-graph traversal (1) or stays flat (0)."""
    if not query:
        return 0
    query_clean = query.strip()
    for pattern in _RELATIONAL_PATTERNS:
        if pattern.search(query_clean):
            return 1
    return 0


def parse_query_negations(query: str, explicit_negatives: list[str] | None = None) -> tuple[str, list[str]]:
    """Extract negative query terms (e.g. 'NOT term', '-term', 'without term') and return clean query + negatives."""
    negatives: list[str] = [n.strip().lower() for n in (explicit_negatives or []) if n.strip()]
    seen = set(negatives)
    kept: list[str] = []
    tokens = query.split()
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok.lower() in _NEGATION_KEYWORDS and i + 1 < len(tokens):
            term = tokens[i + 1].strip(",.;:!?").lower()
            if term and term not in seen:
                seen.add(term)
                negatives.append(term)
            i += 2
            continue
        if len(tok) > 1 and tok.startswith("-") and all(ch.isalnum() or ch in "_-" for ch in tok[1:]):
            term = tok[1:].lower()
            if term not in seen:
                seen.add(term)
                negatives.append(term)
            i += 1
            continue
        kept.append(tok)
        i += 1

    clean_query = " ".join(kept) or query.strip()
    return clean_query, negatives


def _evaluate_confidence(hits: list[ChunkHit], settings: Any) -> str:
    """Evaluate CRAG retrieval confidence using explicit score scales."""
    if not hits:
        return "insufficient"

    crag_cutoff = getattr(settings, "crag_insufficient_threshold", None)
    reranked = [h for h in hits if h.rerank_score is not None]
    if reranked:
        best = max(reranked, key=lambda h: h.rerank_score if h.rerank_score is not None else -999.0)
        max_score = best.rerank_score if best.rerank_score is not None else -999.0
        if crag_cutoff is not None and max_score < crag_cutoff:
            return "insufficient"
        scale = best.rerank_scale or ("prob" if 0.0 <= max_score <= 1.0 else "logit")
        if scale == "prob":
            if max_score < 0.15:
                return "low"
            if max_score < 0.5:
                return "medium"
            return "high"
        if max_score < -2.0:
            return "low"
        if max_score < 0.0:
            return "medium"
        return "high"

    if any(h.match_source == "dense" for h in hits):
        top_dense = max(h.score for h in hits)
        if crag_cutoff is not None and top_dense < crag_cutoff:
            return "insufficient"
        if top_dense < 0.55:
            return "low"
        if top_dense < 0.7:
            return "medium"
        return "high"

    top_rrf = max(h.score for h in hits)
    if top_rrf < 0.012:
        return "low"
    if top_rrf < 0.020:
        return "medium"
    return "high"


def _apply_negations(hits: list[ChunkHit], negatives: list[str], *, reranked: bool) -> list[ChunkHit]:
    if not negatives or not hits:
        return hits
    norm_negs = [t.lower() for t in negatives]
    for hit in hits:
        if any(neg in hit.content.lower() for neg in norm_negs):
            hit.score *= 0.5
            if reranked and hit.rerank_score is not None:
                if hit.rerank_scale == "prob" or (0.0 < hit.rerank_score <= 1.0):
                    hit.rerank_score *= 0.25
                    hit.rerank_scale = "prob"
                else:
                    hit.rerank_score -= 2.0
    if reranked:
        return sorted(hits, key=lambda h: h.rerank_score if h.rerank_score is not None else h.score, reverse=True)
    return sorted(hits, key=lambda h: h.score, reverse=True)


async def retrieve(
    *,
    query: str,
    api_key_id: str,
    collection_id: str | None = None,
    depth: int = 3,
    rerank: bool = True,
    use_trusted_corpus: bool = True,
    graph_hops: int | None = None,
    use_quality_signals: bool = False,
    recency_weight: float = 0.3,
    quality_weight: float = 0.3,
    explain: bool = False,
    negative_terms: list[str] | None = None,
    query_embedding: Sequence[float] | None = None,
) -> RetrievalResult:
    """Execute DepthAPI's adaptive retrieval pipeline and return typed ChunkHits + confidence."""
    try:
        collection_filter = UUID(collection_id) if collection_id else None
    except ValueError as exc:
        raise HTTPException(400, "collection_id must be a UUID") from exc

    owner_uuid = UUID(api_key_id)
    clean_query, parsed_negatives = parse_query_negations(query, negative_terms)

    if graph_hops is not None:
        effective_hops = graph_hops
        graph_mode = "manual"
    elif depth in (1, 2):
        effective_hops = 0
        graph_mode = "concept_direct"
    else:
        effective_hops = detect_graph_hops(clean_query)
        graph_mode = "auto"

    hits: list[ChunkHit] = []
    if depth in (1, 2):
        hits = await pg_store.lookup_concepts(
            api_key_id=owner_uuid,
            collection_id=collection_filter,
            clean_query=clean_query,
            limit=2 if depth == 1 else 4,
        )

    retrieval_mode = "concept" if hits else "dense"
    settings = get_settings()

    if not hits:
        if query_embedding is None:
            async def _warm_conn() -> None:
                try:
                    pool = pg_store.get_pool()
                    conn = await pool.acquire()
                    await pool.release(conn)
                except Exception:
                    pass

            embed_res, _ = await asyncio.gather(embed_texts([clean_query], is_query=True), _warm_conn())
            query_embedding = embed_res[0]

        dense_hits: list[ChunkHit] = []
        if effective_hops == 0:
            try:
                dense_hits = await pg_store.search_dense(
                    query_embedding=query_embedding,
                    collection_id=collection_filter,
                    api_key_id=owner_uuid,
                )
            except Exception as exc:
                log.warning("Dense search failed, falling back to hybrid: %s", exc)
                dense_hits = []

        dense_top = max((h.score for h in dense_hits), default=0.0)
        if len(dense_hits) >= settings.dense_hit_min_results and dense_top >= settings.dense_hit_min_similarity:
            hits = dense_hits[:10]
            retrieval_mode = "dense"
        else:
            retrieval_mode = "hybrid"
            hits = await pg_store.search_hybrid(
                query_text=clean_query,
                query_embedding=query_embedding,
                collection_id=collection_filter,
                api_key_id=owner_uuid,
                use_trusted=use_trusted_corpus,
                graph_hops=effective_hops,
                graph_weight=getattr(settings, "graph_weight", 0.25),
                dense_weight=settings.rrf_dense_weight,
                lexical_weight=settings.rrf_lexical_weight,
                use_quality_signals=use_quality_signals,
                recency_weight=recency_weight,
                quality_weight=quality_weight,
                max_results=(1 if depth == 1 else 2) if depth in (1, 2) else None,
            )

    hits = _apply_negations(hits, parsed_negatives, reranked=False)

    clear_dense = any(
        h.match_source == "dense" and h.score >= settings.rerank_skip_similarity
        for h in hits
    )
    rerank_applied = False
    should_rerank = (depth == 5) or (rerank and depth >= 3 and not clear_dense)
    if should_rerank and hits:
        try:
            top_n = 7 if depth == 5 else 5
            rerank_k = getattr(settings, "rerank_top_k", 10)
            candidates = hits[:rerank_k] if rerank_k and rerank_k > 0 else hits
            reranked = await get_reranker_service().rerank(clean_query, candidates, top_n=len(candidates))
            reranked_hits = [
                h if isinstance(h, ChunkHit) else ChunkHit.from_row(h, default_source=retrieval_mode)
                for h in reranked
            ]
            blend_alpha = getattr(settings, "rerank_blend_alpha", 0.0)
            if blend_alpha > 0.0 and len(reranked_hits) > 1:
                ce_rank = {id(h): i for i, h in enumerate(reranked_hits)}
                by_key = {(h.document_id, h.content): i for i, h in enumerate(candidates)}
                reranked_hits = sorted(
                    reranked_hits,
                    key=lambda h: (1.0 - blend_alpha) * (1.0 / (60.0 + ce_rank.get(id(h), 0) + 1))
                    + blend_alpha * (1.0 / (60.0 + by_key.get((h.document_id, h.content), len(hits)) + 1)),
                    reverse=True,
                )
            reranked_hits = _apply_negations(reranked_hits, parsed_negatives, reranked=True)
            hits = reranked_hits[:top_n]
            rerank_applied = True
        except Exception as exc:
            log.warning("Rerank failed, using retrieval order: %s", exc)

    confidence = _evaluate_confidence(hits, settings)

    metadata: dict[str, Any] = {
        "depth": depth,
        "cognitive_depth": depth,
        "graph_hops": effective_hops,
        "graph_mode": graph_mode,
        "confidence": confidence,
        "prompt_ordering": "lost_in_the_middle",
        "retrieval_mode": retrieval_mode,
        "rerank_applied": rerank_applied,
    }
    if parsed_negatives:
        metadata["negative_terms"] = parsed_negatives
    if explain:
        metadata["explanation"] = {
            "retrieval_mode": retrieval_mode,
            "effective_hops": effective_hops,
            "graph_mode": graph_mode,
            "rerank_applied": rerank_applied,
            "confidence": confidence,
            "total_chunks_retrieved": len(hits),
            "chunks": [
                {
                    "document_id": h.document_id,
                    "source_url": h.source_url,
                    "score": h.score,
                    "match_source": h.match_source or retrieval_mode,
                }
                for h in hits
            ],
        }
        if parsed_negatives:
            metadata["explanation"]["negative_terms"] = parsed_negatives

    return RetrievalResult(contexts=hits, confidence=confidence, metadata=metadata)
