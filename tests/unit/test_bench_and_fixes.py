"""Unit tests for Track A/B fixes: embedding strictness, thinking stripping, and ArguAna self-hit exclusion."""
from __future__ import annotations

import pytest

from api.services.inference.inference import strip_thinking_blocks
from api.services.rag import embeddings as emb_module
from bench.evaluate import compute_metrics, paired_bootstrap_prob


def test_strip_thinking_blocks():
    raw = "<think>let me check [1] carefully</think>\nParis is the capital [1]."
    assert strip_thinking_blocks(raw) == "Paris is the capital [1]."


@pytest.mark.asyncio
async def test_embedding_strict_raises_when_model_unavailable(monkeypatch):
    from api.config import get_settings

    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("EMBEDDING_STRICT", "1")
    get_settings.cache_clear()
    monkeypatch.setattr(emb_module, "get_local_transformer", lambda *args, **kwargs: None)
    try:
        with pytest.raises(RuntimeError, match="Strict embedding mode"):
            await emb_module.embed_texts(["test"], is_query=True)
    finally:
        monkeypatch.delenv("EMBEDDING_PROVIDER", raising=False)
        monkeypatch.delenv("EMBEDDING_STRICT", raising=False)
        get_settings.cache_clear()


def test_arguana_self_hit_excluded_from_metrics():
    qrel = {"doc-gold": 1}
    # q1 appears at rank 0; excluding self should promote doc-gold to rank 0 (MRR=1.0)
    m_excl = compute_metrics(["q1", "doc-gold"], qrel, qid="q1", exclude_self=True, k=10)
    m_incl = compute_metrics(["q1", "doc-gold"], qrel, qid="q1", exclude_self=False, k=10)
    assert m_excl["mrr@10"] == 1.0
    assert m_incl["mrr@10"] == 0.5


def test_paired_bootstrap_prob_detects_clear_improvement():
    base = [0.2, 0.3, 0.4, 0.5, 0.2, 0.3, 0.4, 0.5]
    cand = [0.4, 0.5, 0.6, 0.7, 0.4, 0.5, 0.6, 0.7]
    assert paired_bootstrap_prob(base, cand, n_boot=500, seed=1) > 0.99


@pytest.mark.asyncio
async def test_confidence_handles_sigmoid_rerank_scores(monkeypatch):
    from unittest.mock import AsyncMock, patch
    from api.routers.query import QueryRequest, query
    from api.services.security.api_key_auth import ApiKeyRecord

    req = QueryRequest(query="unrelated?", rerank=True)
    fake_key = ApiKeyRecord(id="00000000-0000-0000-0000-000000000001", plan="pro", is_pro=True)
    mock_rpc = AsyncMock(return_value=[{"document_id": "d1", "content": "Unrelated chunk"}])
    mock_embed = AsyncMock(return_value=["[" + ",".join(["0"] * 768) + "]"])
    mock_reranker = AsyncMock()
    mock_reranker.rerank = AsyncMock(return_value=[{"document_id": "d1", "content": "Unrelated chunk", "rerank_score": 0.02}])
    mock_gen = AsyncMock(return_value="Uncertain.")

    with patch("api.routers.query.execute_rpc", mock_rpc), patch(
        "api.routers.query.embed_texts", mock_embed
    ), patch("api.routers.query.get_reranker_service", return_value=mock_reranker), patch(
        "api.routers.query.generate_response", mock_gen
    ):
        res = await query(req, request=AsyncMock(), _api_key=fake_key)
    assert res.metadata["confidence"] == "low"
