-- Migration 008: Fix hybrid_search_v7 and hybrid_search_with_graph_v7 SQL semantics & index usage.
-- 1. Replace strict AND plainto_tsquery with OR-ed tsquery + ts_rank_cd so multi-word queries return lexical matches.
-- 2. Wrap dense and lexical top-40 in ordered subqueries before ROW_NUMBER() so HNSW/GIN indexes engage.
-- 3. Add concept document-frequency cap and bidirectional edge traversal in hybrid_search_with_graph_v7.

CREATE OR REPLACE FUNCTION _depthapi_or_tsquery(query_text text)
RETURNS tsquery
LANGUAGE sql IMMUTABLE AS $$
    SELECT CASE
        WHEN numnode(q) > 0 THEN regexp_replace(q::text, ''' & ''', ''' | ''', 'g')::tsquery
        ELSE NULL::tsquery
    END
    FROM (SELECT plainto_tsquery('english', COALESCE(query_text, '')) AS q) s
$$;

CREATE OR REPLACE FUNCTION hybrid_search_v7(
    query_text           text,
    query_embedding      vector(768),
    collection_filter    uuid    DEFAULT NULL,
    api_key_filter       uuid    DEFAULT NULL,
    recency_weight       float   DEFAULT 0.0,
    quality_weight       float   DEFAULT 0.0,
    dense_weight         float   DEFAULT 1.5,
    lexical_weight       float   DEFAULT 0.5
)
RETURNS TABLE(content text, document_id uuid, source_url text, score real)
LANGUAGE sql STABLE AS $$
WITH dense_matches AS (
    SELECT
        sub.id,
        sub.content,
        sub.document_id,
        sub.source_url,
        ROW_NUMBER() OVER (ORDER BY sub.dist ASC) AS dense_rank
    FROM (
        SELECT
            c.id,
            c.content,
            c.document_id,
            d.source_url,
            (c.embedding <=> query_embedding) AS dist
        FROM knowledge_chunks c
        JOIN knowledge_documents d ON d.id = c.document_id
        JOIN knowledge_collections k ON k.id = d.collection_id
        WHERE api_key_filter IS NOT NULL
          AND k.api_key_id = api_key_filter
          AND (collection_filter IS NULL OR d.collection_id = collection_filter)
          AND c.embedding IS NOT NULL
        ORDER BY c.embedding <=> query_embedding ASC
        LIMIT 40
    ) sub
),
lexical_matches AS (
    SELECT
        sub.id,
        sub.content,
        sub.document_id,
        sub.source_url,
        ROW_NUMBER() OVER (ORDER BY sub.lex_score DESC) AS lex_rank
    FROM (
        SELECT
            c.id,
            c.content,
            c.document_id,
            d.source_url,
            (
                ts_rank_cd(c.fts_tokens, q.tsq)
                + recency_weight * (
                    1.0 / (1.0 + exp(EXTRACT(EPOCH FROM (now() - d.created_at)) / 86400.0 / 90.0))
                )
                + quality_weight * COALESCE(NULLIF(d.metadata->>'quality_score', '')::float, 0.5)
            ) AS lex_score
        FROM knowledge_chunks c
        JOIN knowledge_documents d ON d.id = c.document_id
        JOIN knowledge_collections k ON k.id = d.collection_id
        CROSS JOIN (SELECT _depthapi_or_tsquery(query_text) AS tsq) q
        WHERE api_key_filter IS NOT NULL
          AND k.api_key_id = api_key_filter
          AND (collection_filter IS NULL OR d.collection_id = collection_filter)
          AND q.tsq IS NOT NULL
          AND c.fts_tokens @@ q.tsq
        ORDER BY lex_score DESC
        LIMIT 40
    ) sub
),
fused AS (
    SELECT
        COALESCE(d.id, l.id)                   AS id,
        COALESCE(d.content, l.content)         AS content,
        COALESCE(d.document_id, l.document_id) AS document_id,
        COALESCE(d.source_url, l.source_url)   AS source_url,
        (
            COALESCE(dense_weight / (60.0 + d.dense_rank), 0.0)
            + COALESCE(lexical_weight / (60.0 + l.lex_rank), 0.0)
        )::real AS score
    FROM dense_matches d
    FULL OUTER JOIN lexical_matches l ON d.id = l.id
)
SELECT content, document_id, source_url, score
FROM fused
ORDER BY score DESC
LIMIT 25
$$;

CREATE OR REPLACE FUNCTION hybrid_search_with_graph_v7(
    query_text           text,
    query_embedding      vector(768),
    collection_filter    uuid    DEFAULT NULL,
    api_key_filter       uuid    DEFAULT NULL,
    graph_hops           integer DEFAULT 1,
    graph_weight         float   DEFAULT 0.25,
    dense_weight         float   DEFAULT 1.5,
    lexical_weight       float   DEFAULT 0.5
)
RETURNS TABLE(content text, document_id uuid, source_url text, score real)
LANGUAGE sql STABLE AS $$
WITH dense_matches AS (
    SELECT
        sub.id,
        ROW_NUMBER() OVER (ORDER BY sub.dist ASC) AS dense_rank
    FROM (
        SELECT
            c.id,
            (c.embedding <=> query_embedding) AS dist
        FROM knowledge_chunks c
        JOIN knowledge_documents d ON d.id = c.document_id
        JOIN knowledge_collections k ON k.id = d.collection_id
        WHERE api_key_filter IS NOT NULL
          AND k.api_key_id = api_key_filter
          AND (collection_filter IS NULL OR d.collection_id = collection_filter)
          AND c.embedding IS NOT NULL
        ORDER BY c.embedding <=> query_embedding ASC
        LIMIT 40
    ) sub
),
lexical_matches AS (
    SELECT
        sub.id,
        ROW_NUMBER() OVER (ORDER BY sub.lex_score DESC) AS lex_rank
    FROM (
        SELECT
            c.id,
            ts_rank_cd(c.fts_tokens, q.tsq) AS lex_score
        FROM knowledge_chunks c
        JOIN knowledge_documents d ON d.id = c.document_id
        JOIN knowledge_collections k ON k.id = d.collection_id
        CROSS JOIN (SELECT _depthapi_or_tsquery(query_text) AS tsq) q
        WHERE api_key_filter IS NOT NULL
          AND k.api_key_id = api_key_filter
          AND (collection_filter IS NULL OR d.collection_id = collection_filter)
          AND q.tsq IS NOT NULL
          AND c.fts_tokens @@ q.tsq
        ORDER BY lex_score DESC
        LIMIT 40
    ) sub
),
base_fused AS (
    SELECT
        COALESCE(d.id, l.id) AS id,
        (
            COALESCE(dense_weight / (60.0 + d.dense_rank), 0.0)
            + COALESCE(lexical_weight / (60.0 + l.lex_rank), 0.0)
        )::real AS base_score
    FROM dense_matches d
    FULL OUTER JOIN lexical_matches l ON d.id = l.id
),
max_df AS (
    SELECT GREATEST(50, (COUNT(*) / 20))::bigint AS cap
    FROM knowledge_chunks
),
top_seed_concepts AS (
    SELECT cc.concept_id
    FROM base_fused bf
    JOIN knowledge_chunk_concepts cc ON cc.chunk_id = bf.id
    GROUP BY cc.concept_id
    ORDER BY MAX(bf.base_score) DESC
    LIMIT 5
),
hop1_concepts AS (
    SELECT e.target_concept_id AS concept_id, 0.7 * e.weight AS decay
    FROM top_seed_concepts sc
    JOIN knowledge_edges e ON e.source_concept_id = sc.concept_id
    WHERE graph_hops >= 1
    UNION
    SELECT e.source_concept_id AS concept_id, 0.7 * e.weight AS decay
    FROM top_seed_concepts sc
    JOIN knowledge_edges e ON e.target_concept_id = sc.concept_id
    WHERE graph_hops >= 1
),
hop2_concepts AS (
    SELECT e.target_concept_id AS concept_id, 0.45 * h1.decay * e.weight AS decay
    FROM hop1_concepts h1
    JOIN knowledge_edges e ON e.source_concept_id = h1.concept_id
    WHERE graph_hops >= 2
    UNION
    SELECT e.source_concept_id AS concept_id, 0.45 * h1.decay * e.weight AS decay
    FROM hop1_concepts h1
    JOIN knowledge_edges e ON e.target_concept_id = h1.concept_id
    WHERE graph_hops >= 2
),
related_concepts AS (
    SELECT concept_id, MAX(decay) AS decay
    FROM (
        SELECT concept_id, 1.0::float AS decay FROM top_seed_concepts
        UNION ALL
        SELECT concept_id, decay FROM hop1_concepts
        UNION ALL
        SELECT concept_id, decay FROM hop2_concepts
    ) all_hops
    GROUP BY concept_id
),
eligible_concepts AS (
    SELECT rc.concept_id, rc.decay
    FROM related_concepts rc
    JOIN knowledge_chunk_concepts cc ON cc.concept_id = rc.concept_id
    CROSS JOIN max_df
    GROUP BY rc.concept_id, rc.decay, max_df.cap
    HAVING COUNT(*) <= max_df.cap
),
graph_connected_chunks AS (
    SELECT cc.chunk_id, MAX(ec.decay * cc.confidence) AS graph_score
    FROM eligible_concepts ec
    JOIN knowledge_chunk_concepts cc ON cc.concept_id = ec.concept_id
    GROUP BY cc.chunk_id
)
SELECT
    c.content,
    c.document_id,
    d.source_url,
    (COALESCE(bf.base_score, 0.0) + (COALESCE(gc.graph_score, 0.0) * graph_weight * (1.0 / 60.0)))::real AS score
FROM base_fused bf
FULL OUTER JOIN graph_connected_chunks gc ON bf.id = gc.chunk_id
JOIN knowledge_chunks c ON c.id = COALESCE(bf.id, gc.chunk_id)
JOIN knowledge_documents d ON d.id = c.document_id
JOIN knowledge_collections k ON k.id = d.collection_id
WHERE api_key_filter IS NOT NULL
  AND k.api_key_id = api_key_filter
  AND (collection_filter IS NULL OR d.collection_id = collection_filter)
ORDER BY score DESC
LIMIT 25
$$;
