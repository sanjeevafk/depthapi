"""PostgreSQL + pgvector storage boundary hiding SQL tables, RPC versions, and wire literals."""
from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any
from uuid import NAMESPACE_URL, UUID, uuid4, uuid5

import asyncpg
from fastapi import HTTPException

from api.domain.models import ChunkHit

log = logging.getLogger(__name__)

_pool: asyncpg.Pool | None = None


async def init_pool(dsn: str) -> None:
    global _pool
    if _pool is None:
        _pool = await asyncpg.create_pool(dsn)


async def close_pool() -> None:
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


def get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("PostgreSQL pool has not been initialised")
    return _pool


def vector_literal(vector: Sequence[float]) -> str:
    """Serialize float vector into pgvector text literal '[x,y,...]'."""
    return "[" + ",".join(str(value) for value in vector) + "]"


async def _fetch_rpc(fn_name: str, *values: Any) -> list[dict[str, Any]]:
    placeholders = ", ".join(f"${i}" for i in range(1, len(values) + 1))
    async with get_pool().acquire() as conn:
        rows = await conn.fetch(f"SELECT * FROM {fn_name}({placeholders})", *values)
    return [dict(row) for row in rows]


async def lookup_api_key(key_hash: str) -> dict[str, Any] | None:
    """Fetch active API key projection by SHA-256 hash."""
    async with get_pool().acquire() as conn:
        row = await conn.fetchrow(
            """SELECT id, key_hash, plan, scopes, expires_at, revoked_at
               FROM api_keys
               WHERE key_hash = $1 AND is_active = true
               LIMIT 1""",
            key_hash,
        )
    return dict(row) if row else None


async def lookup_concepts(
    *,
    api_key_id: UUID,
    collection_id: UUID | None,
    clean_query: str,
    limit: int,
) -> list[ChunkHit]:
    """Direct concept summary lookup for depths 1-2."""
    try:
        escaped = clean_query.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        async with get_pool().acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT c.id, c.name, c.concept_type, c.description, c.metadata
                FROM knowledge_concepts c
                JOIN knowledge_collections k ON k.id = c.collection_id
                WHERE k.api_key_id = $1
                  AND ($2::uuid IS NULL OR c.collection_id = $2::uuid)
                  AND (c.name ILIKE $3 ESCAPE '\\' OR c.description ILIKE $3 ESCAPE '\\')
                LIMIT $4
                """,
                api_key_id,
                collection_id,
                pattern,
                limit,
            )
    except Exception as exc:
        log.warning("Concept lookup failed: %s", exc)
        return []

    return [
        ChunkHit(
            document_id=str(r["id"]),
            content=f"### Concept: {r['name']} ({r['concept_type']})\n{r['description'] or ''}",
            source_url=f"concept:{r['name']}",
            score=1.0,
            match_source="concept",
            concept_name=r["name"],
        )
        for r in rows
    ]


async def search_dense(
    *,
    query_embedding: Sequence[float],
    collection_id: UUID | None,
    api_key_id: UUID,
) -> list[ChunkHit]:
    """First-pass pgvector cosine similarity search."""
    q_lit = vector_literal(query_embedding)
    rows = await _fetch_rpc("dense_search_v5", q_lit, collection_id, api_key_id)
    return [ChunkHit.from_row(row, default_source="dense") for row in rows]


async def search_hybrid(
    *,
    query_text: str,
    query_embedding: Sequence[float],
    collection_id: UUID | None,
    api_key_id: UUID,
    use_trusted: bool,
    graph_hops: int,
    graph_weight: float,
    dense_weight: float,
    lexical_weight: float,
    use_quality_signals: bool,
    recency_weight: float,
    quality_weight: float,
    max_results: int | None = None,
) -> list[ChunkHit]:
    """Weighted RRF (+ optional graph hop expansion), falling back to v5/v6 only on missing v7 RPC."""
    q_lit = vector_literal(query_embedding)
    if graph_hops > 0:
        rpc_fn = "hybrid_search_trusted_with_graph_v7" if use_trusted else "hybrid_search_with_graph_v7"
        args: tuple[Any, ...] = (
            query_text,
            q_lit,
            collection_id,
            api_key_id,
            graph_hops,
            graph_weight,
            dense_weight,
            lexical_weight,
        )
    else:
        rpc_fn = "hybrid_search_trusted_v7" if use_trusted else "hybrid_search_v7"
        args = (
            query_text,
            q_lit,
            collection_id,
            api_key_id,
            recency_weight if use_quality_signals else 0.0,
            quality_weight if use_quality_signals else 0.0,
            dense_weight,
            lexical_weight,
        )

    try:
        rows = await _fetch_rpc(rpc_fn, *args)
    except asyncpg.UndefinedFunctionError:
        if use_quality_signals and graph_hops == 0:
            fb_fn = "hybrid_search_trusted_v6" if use_trusted else "hybrid_search_v6"
            fb_args: tuple[Any, ...] = (query_text, q_lit, collection_id, api_key_id, recency_weight, quality_weight)
        else:
            fb_fn = "hybrid_search_trusted_v5" if use_trusted else "hybrid_search_v5"
            fb_args = (query_text, q_lit, collection_id, api_key_id)
        try:
            rows = await _fetch_rpc(fb_fn, *fb_args)
        except Exception as exc:
            raise HTTPException(503, "PostgreSQL retrieval is unavailable") from exc
    except Exception as exc:
        raise HTTPException(503, "PostgreSQL retrieval is unavailable") from exc

    if max_results is not None:
        rows = rows[:max_results]
    return [ChunkHit.from_row(row, default_source="hybrid") for row in rows]


async def check_ingest_preconditions(
    *,
    collection_id: UUID,
    owner_id: UUID,
    content_hash: str,
) -> str | None:
    """Verify collection ownership and return existing document_id if content_hash is already stored."""
    try:
        async with get_pool().acquire() as conn:
            row = await conn.fetchrow(
                """SELECT k.api_key_id, d.id AS doc_id
                   FROM knowledge_collections k
                   LEFT JOIN knowledge_documents d
                     ON d.collection_id = k.id AND d.content_hash = $2
                   WHERE k.id = $1
                   LIMIT 1""",
                collection_id,
                content_hash,
            )
            if row is not None:
                if row["api_key_id"] != owner_id:
                    raise HTTPException(403, "Collection belongs to a different API key")
                if row["doc_id"] is not None:
                    return str(row["doc_id"])
    except HTTPException:
        raise
    except Exception as exc:
        log.debug("Pre-txn ownership/idempotency check skipped: %s", exc)
    return None


async def store_document(
    conn: Any,
    *,
    raw_text: str,
    content_hash: str,
    document_id: UUID,
    collection_id: UUID,
    owner_id: UUID,
    filename: str | None,
    source_url: str | None,
    collection_name: str | None,
    user_metadata: dict[str, Any],
    chunks: list[Any],
    embeddings: Sequence[Sequence[float]],
    graph: Any,
    queue_id: UUID | None = None,
) -> dict[str, str]:
    """Persist a pre-chunked, pre-embedded document and concept graph inside a DB connection."""
    resolved_queue_id = queue_id or uuid4()
    encoded_metadata = json.dumps(user_metadata)

    collection = await conn.fetchrow(
        """INSERT INTO knowledge_collections (id, api_key_id, name, metadata)
           VALUES ($1, $2, $3, $4::jsonb)
           ON CONFLICT (id) DO UPDATE SET name = knowledge_collections.name
           WHERE knowledge_collections.api_key_id = EXCLUDED.api_key_id
           RETURNING id""",
        collection_id,
        owner_id,
        collection_name or "default",
        encoded_metadata,
    )
    if collection is None:
        raise HTTPException(403, "Collection belongs to a different API key")

    resolved_collection_id = collection["id"]

    existing_doc = await conn.fetchrow(
        """SELECT id FROM knowledge_documents
           WHERE collection_id = $1 AND content_hash = $2
           LIMIT 1""",
        resolved_collection_id,
        content_hash,
    )
    if existing_doc is not None:
        doc_id_str = str(existing_doc["id"])
        return {
            "collection_id": str(resolved_collection_id),
            "document_id": doc_id_str,
            "queue_id": doc_id_str,
            "status": "complete",
        }

    try:
        async with conn.transaction():
            await conn.execute(
                """INSERT INTO knowledge_documents (
                    id, collection_id, filename, source_url, content, content_hash, metadata
                ) VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)""",
                document_id,
                resolved_collection_id,
                filename,
                source_url,
                raw_text,
                content_hash,
                encoded_metadata,
            )
    except asyncpg.UniqueViolationError:
        dup = await conn.fetchrow(
            """SELECT id FROM knowledge_documents
               WHERE collection_id = $1 AND content_hash = $2
               LIMIT 1""",
            resolved_collection_id,
            content_hash,
        )
        if dup is None:
            raise
        doc_id_str = str(dup["id"])
        return {
            "collection_id": str(resolved_collection_id),
            "document_id": doc_id_str,
            "queue_id": doc_id_str,
            "status": "complete",
        }

    chunk_rows = []
    for chunk, embedding in zip(chunks, embeddings):
        chunk_metadata = {
            **user_metadata,
            "source_content_hash": content_hash,
            "content_hash": chunk.content_hash,
        }
        chunk_rows.append((
            document_id,
            chunk.chunk_order,
            chunk.content,
            chunk.token_count,
            vector_literal(embedding),
            json.dumps(chunk_metadata),
            chunk.section_title,
            chunk.content_hash,
        ))

    if chunk_rows:
        await conn.executemany(
            """INSERT INTO knowledge_chunks (
                document_id, chunk_order, content, token_count, embedding, metadata, section_title, chunk_hash
            ) VALUES ($1, $2, $3, $4, $5::vector, $6::jsonb, $7, $8)""",
            chunk_rows,
        )

    graph_failed = False
    if graph is not None:
        try:
            async with conn.transaction():
                concept_id_map: dict[str, UUID] = {}
                concept_by_id: dict[UUID, tuple[Any, ...]] = {}
                for concept in graph.concepts:
                    norm_name = concept.name.strip().lower()
                    c_id = uuid5(NAMESPACE_URL, f"concept:{resolved_collection_id}:{norm_name}")
                    concept_id_map[norm_name] = c_id
                    if c_id not in concept_by_id:
                        concept_by_id[c_id] = (
                            c_id,
                            resolved_collection_id,
                            concept.name.strip(),
                            concept.concept_type,
                            concept.description,
                            json.dumps(concept.metadata),
                        )
                concept_rows = [concept_by_id[k] for k in sorted(concept_by_id)]
                if concept_rows:
                    await conn.executemany(
                        """INSERT INTO knowledge_concepts (id, collection_id, name, concept_type, description, metadata)
                           VALUES ($1, $2, $3, $4, $5, $6::jsonb)
                           ON CONFLICT (id) DO UPDATE
                           SET metadata = knowledge_concepts.metadata || EXCLUDED.metadata""",
                        concept_rows,
                    )

                edge_by_id: dict[UUID, tuple[Any, ...]] = {}
                for edge in graph.edges:
                    src_id = concept_id_map.get(edge.source_concept.strip().lower())
                    tgt_id = concept_id_map.get(edge.target_concept.strip().lower())
                    if src_id and tgt_id:
                        edge_id = uuid5(NAMESPACE_URL, f"edge:{resolved_collection_id}:{src_id}:{tgt_id}:{edge.relation_type}")
                        edge_by_id[edge_id] = (
                            edge_id,
                            resolved_collection_id,
                            src_id,
                            tgt_id,
                            edge.relation_type,
                            edge.weight,
                            json.dumps(edge.metadata),
                        )
                edge_rows = [edge_by_id[k] for k in sorted(edge_by_id)]
                if edge_rows:
                    await conn.executemany(
                        """INSERT INTO knowledge_edges (id, collection_id, source_concept_id, target_concept_id, relation_type, weight, metadata)
                           VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb)
                           ON CONFLICT (id) DO UPDATE
                           SET weight = EXCLUDED.weight""",
                        edge_rows,
                    )

                link_rows = []
                seen_links: set[tuple[int, UUID]] = set()
                for link in graph.chunk_links:
                    c_id = concept_id_map.get(link.concept_name.strip().lower())
                    if c_id and (link.chunk_index, c_id) not in seen_links:
                        seen_links.add((link.chunk_index, c_id))
                        link_rows.append((
                            document_id,
                            link.chunk_index,
                            c_id,
                            link.confidence,
                            json.dumps(link.metadata),
                        ))
                if link_rows:
                    await conn.executemany(
                        """SELECT link_chunk_to_concept($1, $2, $3, $4, $5::jsonb)""",
                        link_rows,
                    )
        except Exception as g_exc:
            graph_failed = True
            log.warning("Concept graph upsert skipped or encountered error: %s", g_exc)

    await conn.execute(
        """INSERT INTO knowledge_ingestion_queue (id, document_id, status)
           VALUES ($1, $2, 'complete')""",
        resolved_queue_id,
        document_id,
    )

    return {
        "collection_id": str(resolved_collection_id),
        "document_id": str(document_id),
        "queue_id": str(resolved_queue_id),
        "status": "partial" if graph_failed else "complete",
    }
