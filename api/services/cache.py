"""Query-result cache and per-key token quotas backed by Redis.

Both features fail open: if Redis is unreachable, queries run uncached and
quotas are not enforced (with a loud warning). Availability first; enforcement
is best-effort until Redis becomes a hard deployment dependency.
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any

from fastapi import HTTPException

from api.config import get_settings

log = logging.getLogger(__name__)

CACHE_VERSION = 1

_client = None


def get_client():
    """Lazy async Redis singleton; None when Redis client cannot be built. Monkeypatchable."""
    global _client
    if _client is not None:
        return _client
    try:
        import redis.asyncio as aioredis

        _client = aioredis.from_url(
            get_settings().redis_url,
            socket_connect_timeout=2,
            socket_timeout=2,
            decode_responses=True,
        )
        return _client
    except Exception as exc:
        log.warning("Redis unavailable, running without cache/quotas: %s", exc)
        return None


async def close_client() -> None:
    """Close the lazy async Redis client during application shutdown."""
    global _client
    if _client is not None:
        close_fn = getattr(_client, "aclose", None) or getattr(_client, "close", None)
        if close_fn is not None:
            res = close_fn()
            if hasattr(res, "__await__"):
                await res
        _client = None


def cache_key(tenant_id: str, query: str, collection_id: str | None, depth: int,
              temperature: float, rerank: bool, use_trusted: bool,
              graph_hops: int | None, llm_model: str, explain: bool = False,
              negative_terms: list[str] | None = None,
              use_quality_signals: bool = False,
              recency_weight: float = 0.3,
              quality_weight: float = 0.3) -> str:
    """Generate a deterministic Redis cache key scoped by tenant/API key ID."""
    settings = get_settings()
    neg_str = ",".join(sorted(t.strip().lower() for t in (negative_terms or []) if t.strip()))
    material = "|".join([
        f"v{CACHE_VERSION}", query.strip(),
        collection_id or "", str(depth), f"{temperature:.2f}",
        str(rerank), str(use_trusted), str(graph_hops), llm_model, str(explain),
        neg_str,
        str(use_quality_signals), f"{recency_weight:.3f}", f"{quality_weight:.3f}",
        str(getattr(settings, "embedding_model", "")),
        str(getattr(settings, "reranker_model", "")),
        str(getattr(settings, "prompt_max_context_chunks", "")),
    ])
    digest = hashlib.sha256(material.encode("utf-8"), usedforsecurity=False).hexdigest()
    return f"depthapi:q:{tenant_id}:{digest}"


async def get_cached(key: str) -> dict[str, Any] | None:
    client = get_client()
    if client is None:
        return None
    try:
        raw = await client.get(key)
        if not raw:
            return None
        payload = json.loads(raw)
        if not isinstance(payload, dict) or "answer" not in payload or "contexts" not in payload:
            return None
        return payload
    except Exception as exc:
        log.warning("Cache read failed, treating as miss: %s", exc)
        return None


async def put_cached(key: str, payload: dict[str, Any]) -> None:
    client = get_client()
    if client is None:
        return
    try:
        await client.set(key, json.dumps(payload, default=str), ex=get_settings().query_cache_ttl_seconds)
    except Exception as exc:
        log.warning("Cache write failed: %s", exc)


def quota_limit(is_pro: bool) -> int:
    settings = get_settings()
    return settings.pro_daily_token_quota if is_pro else settings.daily_token_quota_per_user


@functools.lru_cache(maxsize=16)
def _get_encoding(model: str):
    import tiktoken

    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str, model: str) -> int:
    try:
        return len(_get_encoding(model).encode(text or ""))
    except Exception as exc:
        log.warning("Token counting failed, assuming 0: %s", exc)
        return 0


def _quota_redis_key(tenant_id: str) -> str:
    day = datetime.now(timezone.utc).strftime("%Y%m%d")
    return f"depthapi:quota:{tenant_id}:{day}"


async def check_quota(tenant_id: str, is_pro: bool, estimated_tokens: int) -> None:
    """Raise 429 when the key would exceed its daily token budget. Fail-open."""
    limit = quota_limit(is_pro)
    if limit <= 0:
        return
    client = get_client()
    if client is None:
        return
    try:
        used = int(await client.get(_quota_redis_key(tenant_id)) or 0)
    except Exception as exc:
        log.warning("Quota read failed, allowing request: %s", exc)
        return
    if used + estimated_tokens > limit:
        raise HTTPException(429, "Daily token quota exceeded")


async def consume_quota(tenant_id: str, tokens: int) -> None:
    if tokens <= 0:
        return
    client = get_client()
    if client is None:
        return
    try:
        key = _quota_redis_key(tenant_id)
        await client.incrby(key, tokens)
        await client.expire(key, 172800)
    except Exception as exc:
        log.warning("Quota accounting failed: %s", exc)
