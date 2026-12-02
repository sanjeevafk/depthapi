"""Thin FastAPI router for adaptive RAG queries and SSE streaming."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from api.config import get_settings
from api.services import cache as query_cache
from api.services.inference.inference import (
    build_citations,
    generate_response,
    generate_stream_response,
    has_citation_markers,
    prepare_prompt_contexts,
)
from api.services.rag.embeddings import embed_texts
from api.services.rag.retrieval import parse_query_negations, retrieve
from api.services.security.api_key_auth import ApiKeyRecord, verify_api_key
from api.storage import postgres as pg_store

router = APIRouter(tags=["query"])

log = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=8000)
    collection_id: str | None = None
    use_trusted_corpus: bool = True
    bypass_cache: bool = False
    rerank: bool = True
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    graph_hops: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="Number of graph hops (0=disabled, 1=1-hop, 2=2-hop). If None, auto-detected from query intent or cognitive depth.",
    )
    depth: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Cognitive depth level (1-2: direct concept summaries, 3-4: dense-first hybrid, 5: deep retrieval + forced rerank).",
    )
    use_quality_signals: bool = Field(
        default=False,
        description="Blend recency decay and quality_score into BM25 first-stage scorer (requires migration 005).",
    )
    recency_weight: float = Field(default=0.3, ge=0.0, le=5.0)
    quality_weight: float = Field(default=0.3, ge=0.0, le=5.0)
    explain: bool = Field(
        default=False,
        description="Include retrieval scoring diagnostics in response metadata.",
    )
    negative_terms: list[str] = Field(
        default_factory=list,
        description="Terms to penalize in retrieval ranking.",
    )


class QueryResponse(BaseModel):
    answer: str
    contexts: list[dict[str, Any]] = Field(default_factory=list)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    cached: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


async def _prepare_query(
    req: QueryRequest,
    _api_key: ApiKeyRecord,
) -> tuple[Any, str, bool, str, QueryResponse | None, list[float] | None]:
    """Check quota and concurrently evaluate cache, embed query, and warm DB pool."""
    settings = get_settings()
    model = settings.llm_model
    use_cache = not req.bypass_cache
    clean_query, negative_terms = parse_query_negations(req.query, req.negative_terms)
    ckey = query_cache.cache_key(
        _api_key.id, req.query, req.collection_id, req.depth, req.temperature,
        req.rerank, req.use_trusted_corpus, req.graph_hops, model, req.explain,
        negative_terms=negative_terms,
        use_quality_signals=req.use_quality_signals,
        recency_weight=req.recency_weight,
        quality_weight=req.quality_weight,
    )
    if settings.quota_enabled:
        await query_cache.check_quota(_api_key.id, _api_key.is_pro, query_cache.count_tokens(req.query, model))

    if use_cache:
        hit = await query_cache.get_cached(ckey)
        if hit is not None:
            try:
                cached_resp = QueryResponse(**hit)
                cached_resp.cached = True
                if settings.quota_enabled:
                    await query_cache.consume_quota(_api_key.id, query_cache.count_tokens(req.query, model))
                return settings, model, use_cache, ckey, cached_resp, None
            except Exception as exc:
                log.warning("Cached payload invalid, treating as miss: %s", exc)

    async def _embed_query() -> list[float] | None:
        if req.depth in (1, 2):
            return None
        try:
            embs = await embed_texts([clean_query], is_query=True)
            return embs[0] if embs else None
        except Exception as exc:
            log.warning("Concurrent embedding failed: %s", exc)
            return None

    async def _checkout_conn() -> None:
        try:
            pool = pg_store.get_pool()
            conn = await pool.acquire()
            await pool.release(conn)
        except Exception:
            pass

    precomputed_embedding, _ = await asyncio.gather(_embed_query(), _checkout_conn())
    return settings, model, use_cache, ckey, None, precomputed_embedding


async def _run_retrieval(
    req: QueryRequest,
    api_key: ApiKeyRecord,
    precomputed_embedding: list[float] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], str]:
    result = await retrieve(
        query=req.query,
        api_key_id=api_key.id,
        collection_id=req.collection_id,
        depth=req.depth,
        rerank=req.rerank,
        use_trusted_corpus=req.use_trusted_corpus,
        graph_hops=req.graph_hops,
        use_quality_signals=req.use_quality_signals,
        recency_weight=req.recency_weight,
        quality_weight=req.quality_weight,
        explain=req.explain,
        negative_terms=req.negative_terms,
        query_embedding=precomputed_embedding,
    )
    settings = get_settings()
    ordered_contexts = prepare_prompt_contexts(result.contexts, settings)
    context_dicts = [h.to_dict() for h in result.contexts]
    return context_dicts, ordered_contexts, result.metadata, result.confidence


@router.post("/query", response_model=QueryResponse)
async def query(req: QueryRequest, request: Request, _api_key: ApiKeyRecord = Depends(verify_api_key)) -> QueryResponse:
    settings, model, use_cache, ckey, cached_resp, precomputed_embedding = await _prepare_query(req, _api_key)
    if cached_resp is not None:
        return cached_resp

    contexts, ordered_contexts, response_metadata, confidence = await _run_retrieval(
        req, _api_key, precomputed_embedding
    )

    if confidence == "insufficient":
        answer = "I could not find sufficient matching documentation in your collection to answer this query reliably."
    else:
        answer = await generate_response(req.query, ordered_contexts, req.temperature)

    citations = build_citations(ordered_contexts)
    response_metadata["citations_enforced"] = (
        not contexts or confidence == "insufficient" or has_citation_markers(answer)
    )
    resp = QueryResponse(answer=answer, contexts=contexts, citations=citations, metadata=response_metadata)
    if settings.quota_enabled:
        await query_cache.consume_quota(
            _api_key.id,
            query_cache.count_tokens(req.query, model) + query_cache.count_tokens(answer, model),
        )
    if use_cache:
        await query_cache.put_cached(ckey, resp.model_dump())
    return resp


@router.post("/query/stream")
async def query_stream(req: QueryRequest, request: Request, _api_key: ApiKeyRecord = Depends(verify_api_key)) -> StreamingResponse:
    settings, model, use_cache, ckey, replay, precomputed_embedding = await _prepare_query(req, _api_key)
    if replay is not None:
        async def replay_events():
            yield ": stream start\n\n"
            yield f"data: {json.dumps({'delta': replay.answer}, default=str)}\n\n"
            final = {
                "answer": replay.answer,
                "contexts": replay.contexts,
                "citations": replay.citations,
                "cached": True,
                "metadata": replay.metadata,
            }
            yield f"data: {json.dumps(final, default=str)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            replay_events(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    contexts, ordered_contexts, response_metadata, confidence = await _run_retrieval(
        req, _api_key, precomputed_embedding
    )
    citations = build_citations(ordered_contexts)

    async def events():
        yield ": stream start\n\n"
        disconnected = False
        if confidence == "insufficient":
            answer = "I could not find sufficient matching documentation in your collection to answer this query reliably."
            response_metadata["citations_enforced"] = True
            yield f"data: {json.dumps({'delta': answer}, default=str)}\n\n"
            final = {"answer": answer, "contexts": contexts, "citations": citations, "metadata": response_metadata}
            yield f"data: {json.dumps(final, default=str)}\n\n"
        else:
            parts: list[str] = []
            async for token in generate_stream_response(req.query, ordered_contexts, req.temperature):
                parts.append(token)
                yield f"data: {json.dumps({'delta': token}, default=str)}\n\n"
                if await request.is_disconnected():
                    disconnected = True
                    break
            answer = "".join(parts)
            response_metadata["citations_enforced"] = (
                not contexts or confidence == "insufficient" or has_citation_markers(answer)
            )
            final = {"answer": answer, "contexts": contexts, "citations": citations, "metadata": response_metadata}
            yield f"data: {json.dumps(final, default=str)}\n\n"
        if settings.quota_enabled:
            await query_cache.consume_quota(
                _api_key.id,
                query_cache.count_tokens(req.query, model) + query_cache.count_tokens(answer, model),
            )
        if use_cache and not disconnected:
            await query_cache.put_cached(ckey, final)
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
