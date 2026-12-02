"""Repro and regression tests for /deep-audit findings."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from fastapi import HTTPException
from pydantic import SecretStr
from starlette.requests import Request

from api.config import get_settings
from api.routers import ingest as ingest_module
from api.routers import query as query_module
from api.services import cache as cache_mod
from api.services.inference import inference as inference_module
from api.services.rag import retrieval as retrieval_mod
from api.services.security import api_key_auth
from api.services.security.api_key_auth import ApiKeyRecord
from api.storage import postgres as pg_store


@pytest.mark.asyncio
async def test_negative_terms_penalized_before_rerank_top_n_slice(monkeypatch):
    """Rank 6 clean chunk must displace ranks 1..5 when all top-5 contain a negated term."""
    candidates = [
        {"document_id": f"bad-{i}", "content": f"FastAPI oauth2 guide part {i}", "score": 0.4}
        for i in range(5)
    ] + [{"document_id": "clean-5", "content": "FastAPI API key bearer authentication", "score": 0.35}]

    reranked = [
        {**c, "rerank_score": 0.9 - i * 0.05}
        for i, c in enumerate(candidates)
    ]

    mock_reranker = AsyncMock()
    mock_reranker.rerank = AsyncMock(return_value=reranked)
    fake_key = ApiKeyRecord(str(uuid4()), "pro", True)

    with patch("api.storage.postgres._fetch_rpc", AsyncMock(side_effect=[[], candidates])), patch(
        "api.services.rag.retrieval.embed_texts", AsyncMock(return_value=[[0.0] * 768])
    ), patch("api.services.rag.retrieval.get_reranker_service", return_value=mock_reranker):
        res = await retrieval_mod.retrieve(
            query="FastAPI authentication NOT oauth2",
            api_key_id=fake_key.id,
            depth=3,
        )

    assert res.contexts[0].document_id == "clean-5"
    ordered = inference_module.prepare_prompt_contexts(res.contexts, get_settings())
    assert ordered[0]["document_id"] == "clean-5"


@pytest.mark.asyncio
async def test_sigmoid_negative_penalty_stays_in_probability_scale(monkeypatch):
    """Penalizing a [0, 1] sigmoid rerank_score must not drop below 0 into raw-logit CRAG branch."""
    candidates = [
        {"document_id": "d1", "content": "FastAPI oauth2 flow", "score": 0.4},
    ]
    reranked = [{"document_id": "d1", "content": "FastAPI oauth2 flow", "rerank_score": 0.85}]
    mock_reranker = AsyncMock()
    mock_reranker.rerank = AsyncMock(return_value=reranked)
    fake_key = ApiKeyRecord(str(uuid4()), "pro", True)

    with patch("api.storage.postgres._fetch_rpc", AsyncMock(side_effect=[[], candidates])), patch(
        "api.services.rag.retrieval.embed_texts", AsyncMock(return_value=[[0.0] * 768])
    ), patch("api.services.rag.retrieval.get_reranker_service", return_value=mock_reranker):
        res = await retrieval_mod.retrieve(
            query="FastAPI auth NOT oauth2",
            api_key_id=fake_key.id,
            depth=3,
        )

    assert res.contexts[0].rerank_score >= 0.0
    assert res.confidence == "medium"


@pytest.mark.asyncio
async def test_local_fallback_keeps_highest_scoring_chunks_not_u_order_slice(monkeypatch):
    """Primary OpenAI failure cascading to local LLM must send top-3 by score, not U-ordered [0, 2, 4]."""
    captured_prompts: list[str] = []

    class _FakeCompletions:
        def __init__(self, is_local: bool):
            self.is_local = is_local

        async def create(self, **kwargs):
            if not self.is_local:
                raise ConnectionError("Primary OpenAI timeout")
            captured_prompts.append(kwargs["messages"][1]["content"])

            class _Choice:
                message = type("M", (), {"content": "Local answer [1]."})()

            return type("R", (), {"choices": [_Choice()]})()

    class _FakeClient:
        def __init__(self, base_url=None, **_kwargs):
            self.chat = type("C", (), {"completions": _FakeCompletions(is_local=bool(base_url))})()

    class _Settings:
        openai_api_key = SecretStr("sk-primary")
        openai_base_url = ""
        llm_model = "gpt-4o-mini"
        llm_timeout_seconds = 60
        llm_max_tokens = 256
        local_llm_base_url = "http://localhost:11434/v1"
        local_llm_model = "qwen2.5:1.5b"
        local_llm_api_key = SecretStr("local")
        local_llm_timeout_seconds = 60
        local_llm_max_context_chunks = 3

    import sys
    import types

    stub = types.ModuleType("openai")
    stub.AsyncOpenAI = _FakeClient
    monkeypatch.setitem(sys.modules, "openai", stub)
    monkeypatch.setattr(inference_module, "get_settings", lambda: _Settings())
    inference_module._cached_openai_client.cache_clear()

    # U-ordered [0, 2, 4, 3, 1] as produced by reorder_lost_in_the_middle
    u_ordered = [
        {"document_id": "d0", "content": "Rank-0 best.", "score": 0.95},
        {"document_id": "d2", "content": "Rank-2 third.", "score": 0.85},
        {"document_id": "d4", "content": "Rank-4 worst.", "score": 0.70},
        {"document_id": "d3", "content": "Rank-3 fourth.", "score": 0.78},
        {"document_id": "d1", "content": "Rank-1 second.", "score": 0.90},
    ]
    await inference_module.generate_response("Question?", u_ordered)

    assert len(captured_prompts) == 1
    prompt = captured_prompts[0]
    assert "Rank-0 best." in prompt
    assert "Rank-1 second." in prompt
    assert "Rank-2 third." in prompt
    assert "Rank-4 worst." not in prompt


def test_cache_key_varies_on_quality_signals_and_models(monkeypatch):
    """cache_key must not collide across quality_signals or embedding/reranker settings."""
    monkeypatch.setenv("EMBEDDING_MODEL", "google/embeddinggemma-2")
    monkeypatch.setenv("RERANKER_MODEL", "cross-encoder/ettin-reranker-150m-v1")
    get_settings.cache_clear()
    try:
        k_base = cache_mod.cache_key("t1", "q", None, 3, 0.7, True, True, None, "m")
        k_qual = cache_mod.cache_key(
            "t1", "q", None, 3, 0.7, True, True, None, "m", use_quality_signals=True, recency_weight=1.0
        )
        assert k_base != k_qual

        monkeypatch.setenv("EMBEDDING_MODEL", "perplexity-ai/pplx-embed-v2-context-0.6b")
        get_settings.cache_clear()
        k_emb = cache_mod.cache_key("t1", "q", None, 3, 0.7, True, True, None, "m")
        assert k_base != k_emb
    finally:
        monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
        monkeypatch.delenv("RERANKER_MODEL", raising=False)
        get_settings.cache_clear()


@pytest.mark.asyncio
async def test_ingest_checks_foreign_collection_before_paying_embeddings(monkeypatch):
    """Unauthorized collection_id must fail 403 before embed_texts runs."""
    owner_a = uuid4()
    owner_b = ApiKeyRecord(str(uuid4()), "pro", True)
    col_id = uuid4()
    embed_calls = 0

    class _Conn:
        async def fetchrow(self, stmt, *args):
            if "SELECT k.api_key_id, d.id AS doc_id" in stmt:
                return {"api_key_id": owner_a, "doc_id": None}
            return None

    class _Pool:
        def acquire(self):
            c = _Conn()

            class _A:
                async def __aenter__(self):
                    return c

                async def __aexit__(self, *_):
                    return False

            return _A()

    async def counting_embed(texts, **_kw):
        nonlocal embed_calls
        embed_calls += 1
        return [[0.0] * 768 for _ in texts]

    monkeypatch.setattr(pg_store, "get_pool", lambda: _Pool())
    monkeypatch.setattr(ingest_module, "embed_texts", counting_embed)

    req = ingest_module.IngestRequest(collection_id=str(col_id), raw_text="Unauthorized content")
    with pytest.raises(HTTPException) as exc:
        await ingest_module.ingest(req, Request({"type": "http", "method": "POST", "path": "/api/ingest", "headers": []}), owner_b)

    assert exc.value.status_code == 403
    assert embed_calls == 0


@pytest.mark.asyncio
async def test_api_key_revocation_takes_effect_immediately(monkeypatch):
    """Revoking an API key in Postgres must immediately return None (no 60s stale cache)."""
    state = {"active": True}
    kid = str(uuid4())

    async def fake_lookup_api_key(key_hash: str):
        if state["active"]:
            return {"id": kid, "key_hash": key_hash, "plan": "pro", "scopes": [], "expires_at": None, "revoked_at": None}
        return None

    monkeypatch.setattr(api_key_auth, "lookup_api_key", fake_lookup_api_key)

    first = await api_key_auth._lookup_in_db("hash-123")
    assert first is not None
    state["active"] = False
    second = await api_key_auth._lookup_in_db("hash-123")
    assert second is None


@pytest.mark.asyncio
async def test_query_rpc_does_not_mask_unexpected_db_errors_via_v5_fallback(monkeypatch):
    """Unexpected DB/connection errors must raise 503 instead of silently falling back to v5."""
    called: list[str] = []

    async def fake_embed(_texts, **_kw):
        return [[0.0] * 768]

    async def failing_rpc(fn_name, *_args):
        called.append(fn_name)
        raise ConnectionError("pool exhausted")

    monkeypatch.setattr(query_module, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval_mod, "embed_texts", fake_embed)
    monkeypatch.setattr(pg_store, "_fetch_rpc", failing_rpc)

    req = query_module.QueryRequest(query="Explain dependency graph", graph_hops=1, rerank=False)
    with pytest.raises(HTTPException) as exc:
        await query_module.query(req, Request({"type": "http", "method": "POST", "path": "/api/query", "headers": []}), ApiKeyRecord(str(uuid4()), "free", False))
    assert exc.value.status_code == 503
    assert called == ["hybrid_search_trusted_with_graph_v7"]


@pytest.mark.asyncio
async def test_ingest_concurrent_unique_violation_resolves_idempotently(monkeypatch):
    """UniqueViolationError during concurrent duplicate ingest returns existing document instead of 503."""
    import asyncpg

    existing_doc_id = uuid4()
    col_id = uuid4()
    owner_id = ApiKeyRecord(str(uuid4()), "pro", True)

    class _Txn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

    class _Conn:
        def transaction(self):
            return _Txn()

        async def fetchrow(self, stmt, *args):
            if "SELECT api_key_id FROM knowledge_collections" in stmt:
                return None
            if "INSERT INTO knowledge_collections" in stmt:
                return {"id": col_id}
            if "SELECT id FROM knowledge_documents" in stmt:
                # First check inside _store_document misses (race window), post-UniqueViolation finds winner.
                self.calls = getattr(self, "calls", 0) + 1
                return None if self.calls == 1 else {"id": existing_doc_id}
            return None

        async def execute(self, stmt, *args):
            if "INSERT INTO knowledge_documents" in stmt:
                raise asyncpg.UniqueViolationError("duplicate key")

    class _Pool:
        def acquire(self):
            c = _Conn()

            class _A:
                async def __aenter__(self):
                    return c

                async def __aexit__(self, *_):
                    return False

            return _A()

    monkeypatch.setattr(pg_store, "get_pool", lambda: _Pool())
    monkeypatch.setattr(ingest_module, "embed_texts", AsyncMock(return_value=[[0.0] * 768]))

    res = await ingest_module.ingest(
        ingest_module.IngestRequest(collection_id=str(col_id), raw_text="Concurrent text"),
        Request({"type": "http", "method": "POST", "path": "/api/ingest", "headers": []}),
        owner_id,
    )
    assert res.status == "complete"
    assert res.document_id == str(existing_doc_id)


@pytest.mark.asyncio
async def test_ingest_graph_failure_reports_partial_status(monkeypatch):
    """Graph savepoint failure must return status='partial' instead of silently claiming 'complete'."""
    col_id = uuid4()
    owner_id = ApiKeyRecord(str(uuid4()), "pro", True)

    class _Txn:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

    class _Conn:
        def transaction(self):
            return _Txn()

        async def fetchrow(self, stmt, *args):
            if "INSERT INTO knowledge_collections" in stmt:
                return {"id": col_id}
            return None

        async def execute(self, stmt, *args):
            if "INSERT INTO knowledge_concepts" in stmt:
                raise RuntimeError("graph insert failed")

        async def executemany(self, stmt, args_seq):
            for args in args_seq:
                await self.execute(stmt, *args)

    class _Pool:
        def acquire(self):
            c = _Conn()

            class _A:
                async def __aenter__(self):
                    return c

                async def __aexit__(self, *_):
                    return False

            return _A()

    monkeypatch.setattr(pg_store, "get_pool", lambda: _Pool())
    monkeypatch.setattr(ingest_module, "embed_texts", AsyncMock(return_value=[[0.0] * 768]))

    res = await ingest_module.ingest(
        ingest_module.IngestRequest(collection_id=str(col_id), raw_text="# Title\nBody text"),
        Request({"type": "http", "method": "POST", "path": "/api/ingest", "headers": []}),
        owner_id,
    )
    assert res.status == "partial"
