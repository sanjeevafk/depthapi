"""Reranker service for DepthAPI.
Uses Cross-Encoders to re-sort hybrid search results for higher precision.
"""

import asyncio
import functools
import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from api.config import get_settings
from api.domain.models import ChunkHit

logger = logging.getLogger(__name__)


class RerankerService:
    def __init__(
        self,
        model_name: str | None = None,
        fp16: bool | None = None,
        max_length: int | None = None,
    ):
        settings = get_settings()
        self.model_name = (
            model_name
            or os.getenv("RAG_RERANKER_MODEL")
            or getattr(settings, "reranker_model", "BAAI/bge-reranker-base")
        )
        self.fp16 = getattr(settings, "reranker_fp16", True) if fp16 is None else fp16
        self.max_length = getattr(settings, "reranker_max_length", 384) if max_length is None else max_length
        self.model: Any = None

    def _ensure_model(self) -> Any:
        if self.model is None:
            try:
                import torch
                from sentence_transformers import CrossEncoder

                kwargs: dict[str, Any] = {}
                if self.max_length:
                    kwargs["max_length"] = self.max_length
                if self.fp16 and torch.cuda.is_available():
                    kwargs["model_kwargs"] = {"torch_dtype": torch.float16}
                try:
                    self.model = CrossEncoder(self.model_name, **kwargs)
                except TypeError:
                    kwargs.pop("model_kwargs", None)
                    self.model = CrossEncoder(self.model_name, **kwargs)
                    if self.fp16 and torch.cuda.is_available() and hasattr(self.model, "model"):
                        self.model.model.half()
                logger.info("Loaded reranker model %s (fp16=%s, max_length=%s)", self.model_name, self.fp16, self.max_length)
            except Exception as exc:
                logger.warning("Failed to load reranker model %s: %s", self.model_name, exc)
                return None
        return self.model

    async def rerank(
        self, query: str, candidates: Sequence[ChunkHit | dict[str, Any]], top_n: int = 10
    ) -> list[Any]:
        """Re-score and re-sort candidates, preserving input type (ChunkHit or dict)."""
        cand_list = list(candidates)
        if not cand_list:
            return []

        model = await asyncio.to_thread(self._ensure_model)
        if model is None:
            return cand_list[:top_n]

        try:
            pairs = [
                [query, c.content if isinstance(c, ChunkHit) else c.get("content", "")]
                for c in cand_list
            ]
            scores = await asyncio.to_thread(model.predict, pairs)

            scored: list[Any] = []
            for i, candidate in enumerate(cand_list):
                score_val = float(scores[i])
                scale = "prob" if 0.0 <= score_val <= 1.0 else "logit"
                if isinstance(candidate, ChunkHit):
                    scored.append(replace(candidate, rerank_score=score_val, rerank_scale=scale))
                else:
                    item = dict(candidate)
                    item["rerank_score"] = score_val
                    item["rerank_scale"] = scale
                    scored.append(item)

            scored.sort(
                key=lambda x: x.rerank_score if isinstance(x, ChunkHit) else x["rerank_score"],
                reverse=True,
            )
            return scored[:top_n]
        except Exception as exc:
            logger.warning("Rerank inference failed: %s", exc)
            return cand_list[:top_n]


@functools.cache
def get_reranker_service(
    model_name: str | None = None,
    fp16: bool | None = None,
    max_length: int | None = None,
) -> RerankerService:
    return RerankerService(model_name=model_name, fp16=fp16, max_length=max_length)
