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
