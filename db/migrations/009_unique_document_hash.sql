-- Migration 009: enforce idempotent document uniqueness per collection.
-- Eliminates TOCTOU duplicate document inserts on concurrent /api/ingest retries.

CREATE UNIQUE INDEX IF NOT EXISTS knowledge_documents_collection_hash_uidx
ON knowledge_documents (collection_id, content_hash)
WHERE content_hash IS NOT NULL;
