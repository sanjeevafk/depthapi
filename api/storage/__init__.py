"""PostgreSQL + pgvector persistence and retrieval repository."""
from api.storage.postgres import (
    check_ingest_preconditions,
    close_pool,
    get_pool,
    init_pool,
    lookup_api_key,
    lookup_concepts,
    search_dense,
    search_hybrid,
    store_document,
    vector_literal,
)

__all__ = [
    "check_ingest_preconditions",
    "close_pool",
    "get_pool",
    "init_pool",
    "lookup_api_key",
    "lookup_concepts",
    "search_dense",
    "search_hybrid",
    "store_document",
    "vector_literal",
]
