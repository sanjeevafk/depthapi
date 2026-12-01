"""Reranker service for DepthAPI.
Uses Cross-Encoders to re-sort hybrid search results for higher precision.
"""

import asyncio
import functools
import logging
import os
from typing import Any

from api.config import get_settings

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
        self, query: str, candidates: list[dict[str, Any]], top_n: int = 10
    ) -> list[dict[str, Any]]:
        """
        Re-scores and re-sorts candidates based on the query.
        Falls back gracefully to original candidate order if the model is unavailable.
        """
        if not candidates:
            return []

        model = await asyncio.to_thread(self._ensure_model)
        if model is None:
            return candidates[:top_n]

        try:
            pairs = [[query, c.get("content", "")] for c in candidates]
            scores = await asyncio.to_thread(model.predict, pairs)

            scored: list[dict[str, Any]] = []
            for i, candidate in enumerate(candidates):
                item = dict(candidate)
                item["rerank_score"] = float(scores[i])
                scored.append(item)

            scored.sort(key=lambda x: x["rerank_score"], reverse=True)
            return scored[:top_n]
        except Exception as exc:
            logger.warning("Rerank inference failed: %s", exc)
            return candidates[:top_n]


@functools.cache
def get_reranker_service(
    model_name: str | None = None,
    fp16: bool | None = None,
    max_length: int | None = None,
) -> RerankerService:
    return RerankerService(model_name=model_name, fp16=fp16, max_length=max_length)
