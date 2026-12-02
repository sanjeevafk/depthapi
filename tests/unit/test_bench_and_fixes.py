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
    mock_embed = AsyncMock(return_value=[[0.0] * 768])
    mock_reranker = AsyncMock()
    mock_reranker.rerank = AsyncMock(return_value=[{"document_id": "d1", "content": "Unrelated chunk", "rerank_score": 0.02}])
    mock_gen = AsyncMock(return_value="Uncertain.")

    with patch("api.storage.postgres._fetch_rpc", mock_rpc), patch(
        "api.routers.query.embed_texts", mock_embed
    ), patch("api.services.rag.retrieval.embed_texts", mock_embed), patch(
        "api.services.rag.retrieval.get_reranker_service", return_value=mock_reranker
    ), patch("api.routers.query.generate_response", mock_gen):
        res = await query(req, request=AsyncMock(), _api_key=fake_key)
    assert res.metadata["confidence"] == "low"


@pytest.mark.asyncio
async def test_prompt_max_context_chunks_caps_d5_and_dense_without_shrinking_contexts(monkeypatch):
    from unittest.mock import AsyncMock, patch

    from api.config import get_settings
    from api.routers.query import QueryRequest, query
    from api.services.security.api_key_auth import ApiKeyRecord

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    get_settings.cache_clear()
    fake_key = ApiKeyRecord(id="00000000-0000-0000-0000-000000000001", plan="pro", is_pro=True)
    mock_embed = AsyncMock(return_value=[[0.0] * 768])

    # Case 1: depth=5 returns 7 reranked evidence contexts in res.contexts, but only top 5 go to LLM + citations.
    captured_prompt_ctxs: list[list[dict]] = []

    async def capture_gen(q, ordered, temp):
        captured_prompt_ctxs.append(ordered)
        return "Synthesized [1]."

    dense_10 = [{"document_id": f"d{i}", "content": f"Chunk {i}", "score": 0.9 - i * 0.02} for i in range(10)]
    mock_reranker = AsyncMock()
    mock_reranker.rerank = AsyncMock(return_value=[{**r, "rerank_score": 0.9 - i * 0.1} for i, r in enumerate(dense_10)])

    with patch("api.storage.postgres._fetch_rpc", AsyncMock(return_value=dense_10)), patch(
        "api.routers.query.embed_texts", mock_embed
    ), patch("api.services.rag.retrieval.embed_texts", mock_embed), patch(
        "api.services.rag.retrieval.get_reranker_service", return_value=mock_reranker
    ), patch("api.routers.query.generate_response", capture_gen):
        res_d5 = await query(QueryRequest(query="Explain architecture", depth=5, bypass_cache=True), AsyncMock(), fake_key)

    assert len(res_d5.contexts) == 7
    assert len(captured_prompt_ctxs[0]) == 5
    assert len(res_d5.citations) == 5
    assert {c["document_id"] for c in captured_prompt_ctxs[0]} == {"d0", "d1", "d2", "d3", "d4"}

    # Case 2: depth=3 clear dense hit skips rerank and preserves 10 contexts in response, but caps prompt at 5.
    mock_reranker.rerank.reset_mock()
    with patch("api.storage.postgres._fetch_rpc", AsyncMock(return_value=dense_10)), patch(
        "api.routers.query.embed_texts", mock_embed
    ), patch("api.services.rag.retrieval.embed_texts", mock_embed), patch(
        "api.services.rag.retrieval.get_reranker_service", return_value=mock_reranker
    ), patch("api.routers.query.generate_response", capture_gen):
        res_d3 = await query(QueryRequest(query="What is Redis?", depth=3, bypass_cache=True), AsyncMock(), fake_key)

    mock_reranker.rerank.assert_not_awaited()
    assert len(res_d3.contexts) == 10
    assert len(captured_prompt_ctxs[1]) == 5
    assert len(res_d3.citations) == 5
    assert {c["document_id"] for c in captured_prompt_ctxs[1]} == {"d0", "d1", "d2", "d3", "d4"}


@pytest.mark.asyncio
async def test_local_fallback_caps_prompt_chunks_via_query(monkeypatch):
    from unittest.mock import AsyncMock, patch

    from api.config import get_settings
    from api.routers.query import QueryRequest, query
    from api.services.security.api_key_auth import ApiKeyRecord

    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8001/v1")
    monkeypatch.setenv("LOCAL_LLM_MAX_CONTEXT_CHUNKS", "2")
    get_settings.cache_clear()
    captured: list[list[dict]] = []

    async def capture_gen(q, ordered, temp):
        captured.append(ordered)
        return "Local [1]."

    dense_6 = [{"document_id": f"d{i}", "content": f"Chunk {i}", "score": 0.9 - i * 0.02} for i in range(6)]
    mock_embed = AsyncMock(return_value=[[0.0] * 768])
    with patch("api.storage.postgres._fetch_rpc", AsyncMock(return_value=dense_6)), patch(
        "api.routers.query.embed_texts", mock_embed
    ), patch("api.services.rag.retrieval.embed_texts", mock_embed), patch(
        "api.routers.query.generate_response", capture_gen
    ):
        res = await query(QueryRequest(query="What is Redis?", depth=3, bypass_cache=True), AsyncMock(), ApiKeyRecord("00000000-0000-0000-0000-000000000001", "pro", True))

    assert len(res.contexts) == 6
    assert [c["document_id"] for c in captured[0]] == ["d0", "d1"]
    assert len(res.citations) == 2


def test_extract_responses_text():
    from evaluation.external_e2e_benchmark import _extract_responses_text

    payload = {
        "output": [
            {"type": "reasoning", "summary": []},
            {"type": "message", "content": [{"type": "output_text", "text": "Answer [1].\nFinal answer: Paris"}]},
        ]
    }
    assert _extract_responses_text(payload) == "Answer [1].\nFinal answer: Paris"


@pytest.mark.asyncio
async def test_query_rerank_respects_rerank_top_k(monkeypatch):
    from unittest.mock import AsyncMock, patch

    from api.config import get_settings
    from api.services.rag.retrieval import retrieve
    from api.services.security.api_key_auth import ApiKeyRecord

    monkeypatch.setenv("RERANK_TOP_K", "10")
    get_settings.cache_clear()
    fake_key = ApiKeyRecord(id="00000000-0000-0000-0000-000000000001", plan="pro", is_pro=True)
    hybrid_25 = [{"document_id": f"d{i}", "content": f"Chunk {i}", "score": 0.03 - i * 0.001} for i in range(25)]
    captured_n: list[int] = []

    async def fake_rerank(q, candidates, top_n=10):
        captured_n.append(len(candidates))
        return [{**c, "rerank_score": 1.0} for c in candidates]

    mock_reranker = AsyncMock()
    mock_reranker.rerank = fake_rerank

    try:
        mock_embed = AsyncMock(return_value=[[0.0] * 768])
        with patch("api.storage.postgres._fetch_rpc", AsyncMock(side_effect=[[], hybrid_25])), patch(
            "api.services.rag.retrieval.embed_texts", mock_embed
        ), patch("api.services.rag.retrieval.get_reranker_service", return_value=mock_reranker):
            await retrieve(query="What is Redis?", api_key_id=fake_key.id, depth=3)
        assert captured_n == [10]
    finally:
        monkeypatch.delenv("RERANK_TOP_K", raising=False)
        get_settings.cache_clear()


def test_gemma_title_formatting_and_summarize_gold_cited(tmp_path):
    import json
    from unittest.mock import MagicMock

    import numpy as np

    from evaluation import external_e2e_benchmark as bench_mod

    fake_model = MagicMock()
    fake_model.encode.return_value = np.ones((2, 4), dtype=np.float32)
    emb_module._encode_with_local_model(
        fake_model,
        "google/embeddinggemma-2",
        ["body one", "body two"],
        is_query=False,
        titles=["Doc A", ""],
    )
    encoded_inputs = fake_model.encode.call_args.args[0]
    assert encoded_inputs == ["title: Doc A | text: body one", "title: none | text: body two"]

    orig_out = bench_mod.OUT_DIR
    bench_mod.OUT_DIR = tmp_path
    try:
        bench_mod.summarize_and_save(
            {
                "arm1": [
                    {
                        "unanswerable": False,
                        "recall@5": 1.0,
                        "recall@10": 1.0,
                        "mrr@10": 1.0,
                        "ndcg@10": 1.0,
                        "em": 1.0,
                        "f1": 1.0,
                        "judge_correct": 1,
                        "refused": False,
                        "cite_valid_rate": 1.0,
                        "gold_cited": True,
                        "latency_ms": 10.0,
                        "rerank_applied": False,
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                    }
                ]
            },
            report_prefix="test_rep",
        )
        saved = json.loads((tmp_path / "test_rep.json").read_text(encoding="utf-8"))
        assert saved["arm1"]["gold_cited"] == 1.0
        assert "Gold Cited" in (tmp_path / "test_rep.md").read_text(encoding="utf-8")
    finally:
        bench_mod.OUT_DIR = orig_out
