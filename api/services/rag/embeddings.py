"""Embedding generation with local SentenceTransformer / pplx-context and deterministic fallback."""
from __future__ import annotations

import asyncio
import functools
import hashlib
import logging
import math
from collections.abc import Sequence
from typing import Any

from api.config import get_settings

log = logging.getLogger(__name__)

DIMENSION = 768
DEFAULT_LOCAL_MODEL = "BAAI/bge-base-en-v1.5"
_GEMMA_QUERY_PREFIX = "task: search result | query: "
_GEMMA_DOC_PREFIX = "title: none | text: "


class _PplxContextEmbedder:
    """Adapter for perplexity-ai/pplx-embed-v2-context-* (transformers custom code).

    Queries go through `encode_queries`, documents through `encode` (each as a
    single-chunk list). Inputs are truncated to `max_seq_length` tokens.
    """

    def __init__(self, model_name: str, max_seq_length: int | None = 512, fp16: bool = True):
        import torch
        from transformers import AutoModel, AutoTokenizer

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModel.from_pretrained(model_name, trust_remote_code=True).to(device).eval()
        # Inject tokenizer explicitly to avoid lazy property failures across transformers versions.
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, padding_side="right")
        self.model.tokenizer = self.tokenizer
        self.max_seq_length = max_seq_length
        if fp16 and device == "cuda":
            self.model.half()

    def half(self) -> None:
        self.model.half()

    def _truncate(self, text: str) -> str:
        limit = self.max_seq_length
        if not limit or len(text) <= limit * 3:
            return text
        if self.tokenizer is None:
            return text[: limit * 4]
        ids = self.tokenizer(text, add_special_tokens=False, truncation=True, max_length=limit)["input_ids"]
        return self.tokenizer.decode(ids) if len(ids) >= limit else text

    def encode(
        self,
        texts: Sequence[str],
        batch_size: int = 16,
        show_progress_bar: bool = False,
        normalize_embeddings: bool = True,
        is_query: bool = False,
    ) -> Any:
        import numpy as np
        import torch

        chunks = [[self._truncate(t) or " "] for t in texts]
        fn = self.model.encode_queries if is_query else self.model.encode
        with torch.inference_mode():
            out = fn(
                chunks,
                batch_size=batch_size,
                normalize_embeddings=normalize_embeddings,
                show_progress_bar=show_progress_bar,
            )
        return np.stack([np.asarray(o, dtype=np.float32)[0] for o in out])


@functools.cache
def get_local_transformer(
    model_name: str = DEFAULT_LOCAL_MODEL,
    max_seq_length: int | None = 512,
    fp16: bool | None = None,
) -> Any:
    """Lazy-loaded singleton local embedding model."""
    try:
        if "pplx-embed" in model_name:
            use_fp16 = True if fp16 is None else fp16
            log.info("Loading pplx-context embedding model: %s", model_name)
            return _PplxContextEmbedder(model_name, max_seq_length=max_seq_length, fp16=use_fp16)

        from sentence_transformers import SentenceTransformer

        log.info("Loading local embedding model: %s", model_name)
        is_gemma = "embeddinggemma" in model_name.lower()
        st_kwargs: dict[str, Any] = {}
        if is_gemma:
            try:
                import torch

                if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
                    st_kwargs["model_kwargs"] = {"torch_dtype": torch.bfloat16}
            except Exception:
                pass
        try:
            model = SentenceTransformer(model_name, **st_kwargs)
        except TypeError:
            model = SentenceTransformer(model_name)
        if max_seq_length:
            model.max_seq_length = max_seq_length
        # EmbeddingGemma degrades/NaNs under fp16; only apply .half() to non-Gemma models.
        if fp16 and not is_gemma:
            import torch

            if torch.cuda.is_available():
                model.half()
        return model
    except Exception as exc:
        log.warning(
            "Could not load local embedding model '%s', falling back to hash embeddings: %s",
            model_name,
            exc,
        )
        return None


def _encode_with_local_model(
    model: Any,
    model_name: str,
    texts: Sequence[str],
    *,
    is_query: bool = False,
    batch_size: int = 64,
    dim: int | None = None,
    show_progress_bar: bool = False,
    titles: Sequence[str] | None = None,
) -> Any:
    import numpy as np

    text_list = list(texts)
    if isinstance(model, _PplxContextEmbedder):
        embs = model.encode(
            text_list,
            batch_size=batch_size,
            show_progress_bar=show_progress_bar,
            normalize_embeddings=True,
            is_query=is_query,
        )
    elif "embeddinggemma" in model_name.lower():
        if is_query and hasattr(model, "encode_query"):
            embs = model.encode_query(
                text_list, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress_bar
            )
        elif (not is_query) and titles is not None:
            formatted = [
                f"title: {(title or '').strip() or 'none'} | text: {text}"
                for title, text in zip(titles, text_list)
            ]
            embs = model.encode(
                formatted, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress_bar
            )
        elif (not is_query) and hasattr(model, "encode_document"):
            embs = model.encode_document(
                text_list, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress_bar
            )
        else:
            prefix = _GEMMA_QUERY_PREFIX if is_query else _GEMMA_DOC_PREFIX
            prefixed = [f"{prefix}{t}" for t in text_list]
            embs = model.encode(
                prefixed, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress_bar
            )
    else:
        embs = model.encode(
            text_list, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=show_progress_bar
        )

    arr = np.asarray(embs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[None, :]
    if dim is not None:
        if arr.shape[1] < dim:
            raise ValueError(f"Model {model_name} produced dim={arr.shape[1]} < requested dim={dim}")
        if arr.shape[1] > dim:
            arr = arr[:, :dim]
            norms = np.linalg.norm(arr, axis=-1, keepdims=True)
            arr = arr / np.where(norms == 0, 1.0, norms)
    return arr


def _local_hash_embedding(text: str, dim: int = DIMENSION) -> list[float]:
    """Deterministic hash fallback when neural embedding model cannot be loaded."""
    vector = [0.0] * dim
    for token in text.lower().split():
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dim
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[index] += sign
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [round(value / norm, 8) for value in vector]


def _vector_literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(str(value) for value in vector) + "]"


@functools.lru_cache(maxsize=4)
def _cached_embedding_client(client_cls: Any, base_url: str | None, api_key: str) -> Any:
    if base_url:
        return client_cls(base_url=base_url, api_key=api_key)
    return client_cls(api_key=api_key)


async def embed_texts(texts: Sequence[str], *, is_query: bool = False) -> list[str]:
    settings = get_settings()
    provider = settings.embedding_provider.lower()
    target_dim = settings.embedding_dimension
    strict = bool(getattr(settings, "embedding_strict", False))

    # 1. Cloud OpenAI-compatible provider (explicit "openai" or "auto" when API key is set)
    if provider in {"openai", "auto"} and settings.openai_api_key.get_secret_value():
        try:
            from openai import AsyncOpenAI

            client = _cached_embedding_client(
                AsyncOpenAI,
                settings.openai_base_url or None,
                settings.openai_api_key.get_secret_value(),
            )
            response = await client.embeddings.create(
                model=settings.embedding_model,
                input=list(texts),
                dimensions=target_dim,
            )
            if any(len(item.embedding) != target_dim for item in response.data):
                raise ValueError("Embedding provider returned an unexpected vector dimension")
            return [_vector_literal(item.embedding) for item in response.data]
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Strict embedding mode: API embedding failed: {exc}") from exc
            log.warning("API embedding failed, falling back to local/hash: %s", exc)

    # 2. Local neural embeddings via sentence-transformers / pplx-context
    local_model = (
        settings.embedding_model
        if settings.embedding_model and settings.embedding_model != "text-embedding-3-small"
        else DEFAULT_LOCAL_MODEL
    )
    max_seq = getattr(settings, "embedding_max_seq_length", 512)
    model = get_local_transformer(local_model, max_seq_length=max_seq)
    if model is not None:
        try:
            batch_size = 16 if "pplx-embed" in local_model or "embeddinggemma" in local_model.lower() else 64
            arr = await asyncio.to_thread(
                _encode_with_local_model,
                model,
                local_model,
                texts,
                is_query=is_query,
                batch_size=batch_size,
                dim=target_dim,
            )
            return [_vector_literal(row.round(8).tolist()) for row in arr]
        except Exception as exc:
            if strict:
                raise RuntimeError(f"Strict embedding mode: local embedding failed: {exc}") from exc
            log.warning("Local neural embedding failed, falling back to hash: %s", exc)
    elif strict:
        raise RuntimeError(f"Strict embedding mode: could not load local model {local_model!r}")

    # 3. Deterministic hash fallback
    return [_vector_literal(_local_hash_embedding(text, dim=target_dim)) for text in texts]
