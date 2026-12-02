"""Unit tests for graph-augmented retrieval and traversal hops."""
from __future__ import annotations

from uuid import uuid4

import asyncpg
import pytest
from starlette.requests import Request

from api.routers import query as query_module
from api.services.rag import retrieval as retrieval_mod
from api.services.security.api_key_auth import ApiKeyRecord
from api.storage import postgres as pg_store


def _dummy_request() -> Request:
    return Request({"type": "http", "method": "POST", "url": "http://testserver/api/query", "headers": []})


@pytest.mark.asyncio
async def test_query_with_graph_hops_calls_graph_rpc(monkeypatch):
    called_rpc = None
    called_args = None

    async def fake_embed(_texts, **_kw):
        return [[0.0] * 768]

    async def fake_rpc(function_name, *args):
        nonlocal called_rpc, called_args
        called_rpc = function_name
        called_args = args
        return [
            {"content": "Direct seed chunk", "document_id": str(uuid4()), "score": 0.06},
            {"content": "Graph-connected chunk", "document_id": str(uuid4()), "score": 0.04},
        ]

    monkeypatch.setattr(query_module, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval_mod, "embed_texts", fake_embed)
    monkeypatch.setattr(pg_store, "_fetch_rpc", fake_rpc)

    key_id = uuid4()
    req = query_module.QueryRequest(query="Lineage query", graph_hops=2, rerank=False)
    res = await query_module.query(req, _dummy_request(), ApiKeyRecord(str(key_id), "free", False))

    assert called_rpc == "hybrid_search_trusted_with_graph_v7"
    assert called_args[4] == 2
    assert len(res.contexts) == 2


@pytest.mark.asyncio
async def test_query_graph_rpc_graceful_fallback_on_failure(monkeypatch):
    rpc_calls = []

    async def fake_embed(_texts, **_kw):
        return [[0.0] * 768]

    async def fake_rpc(function_name, *args):
        rpc_calls.append(function_name)
        if function_name == "hybrid_search_trusted_with_graph_v7":
            raise asyncpg.UndefinedFunctionError("function hybrid_search_trusted_with_graph_v7 does not exist")
        return [{"content": "Fallback standard chunk", "document_id": str(uuid4()), "score": 0.03}]

    monkeypatch.setattr(query_module, "embed_texts", fake_embed)
    monkeypatch.setattr(retrieval_mod, "embed_texts", fake_embed)
    monkeypatch.setattr(pg_store, "_fetch_rpc", fake_rpc)

    key_id = uuid4()
    req = query_module.QueryRequest(query="Fallback query", graph_hops=1, rerank=False)
    res = await query_module.query(req, _dummy_request(), ApiKeyRecord(str(key_id), "free", False))

    assert rpc_calls == ["hybrid_search_trusted_with_graph_v7", "hybrid_search_trusted_v5"]
    assert len(res.contexts) == 1
    assert res.contexts[0]["content"] == "Fallback standard chunk"
