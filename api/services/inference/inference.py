"""Mode-free response generation, prompt context shaping, and citation enforcement."""
import functools
import logging
import re
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any

from api.config import get_settings
from api.domain.models import ChunkHit

logger = logging.getLogger(__name__)

CITATION_PATTERN = re.compile(r"\[\d+\]")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

_ABSTENTION_MARKERS = (
    "could not find sufficient",
    "no matching knowledge",
    "insufficient",
)


def strip_thinking_blocks(text: str) -> str:
    """Remove <think>...</think> reasoning traces from model outputs."""
    return _THINK_BLOCK_RE.sub("", text or "").strip()


@dataclass(frozen=True)
class _LLMTarget:
    client: Any
    model: str
    max_chunks: int | None


def _fallback_response(contexts: list[dict[str, Any]]) -> str:
    if not contexts:
        return "No matching knowledge was found."
    excerpts = [str(context.get("content", "")).strip() for context in contexts]
    return "\n\n".join(excerpt for excerpt in excerpts if excerpt) or "No matching knowledge was found."


def has_citation_markers(answer: str) -> bool:
    """True when the answer cites at least one numbered source like [1]."""
    return CITATION_PATTERN.search(answer or "") is not None


def looks_like_abstention(answer: str) -> bool:
    """True for honest no-match answers, which carry no citations by design."""
    lowered = (answer or "").lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def reorder_lost_in_the_middle(contexts: list[Any]) -> list[Any]:
    """Reorder contexts into a U-shaped distribution to prevent lost-in-the-middle degradation.

    Input ranks:  [0, 1, 2, 3, 4]
    Output ranks: [0, 2, 4, 3, 1]
    """
    if len(contexts) <= 2:
        return list(contexts)
    reordered: list[Any] = [None] * len(contexts)
    left = 0
    right = len(contexts) - 1
    for i, ctx in enumerate(contexts):
        if i % 2 == 0:
            reordered[left] = ctx
            left += 1
        else:
            reordered[right] = ctx
            right -= 1
    return reordered


def select_prompt_contexts(contexts: Sequence[Any], settings: Any) -> list[Any]:
    """Cap prompt contexts before U-shaped reordering so tail hits do not dilute generation."""
    selected = list(contexts)
    prompt_cap = getattr(settings, "prompt_max_context_chunks", 5)
    if prompt_cap and prompt_cap > 0:
        selected = selected[:prompt_cap]
    secret = getattr(settings, "openai_api_key", None)
    has_primary_openai = bool(secret.get_secret_value() if hasattr(secret, "get_secret_value") else secret)
    if not has_primary_openai and getattr(settings, "local_llm_base_url", ""):
        local_cap = getattr(settings, "local_llm_max_context_chunks", 0)
        if local_cap and local_cap > 0:
            selected = selected[:local_cap]
    return selected


def prepare_prompt_contexts(contexts: Sequence[ChunkHit | dict[str, Any]], settings: Any) -> list[dict[str, Any]]:
    """Convert retrieved contexts to prompt-capped, U-ordered dicts aligned with citations."""
    selected = select_prompt_contexts(contexts, settings)
    ordered = reorder_lost_in_the_middle(selected)
    return [c.to_dict() if isinstance(c, ChunkHit) else c for c in ordered]


def build_citations(ordered_contexts: Sequence[ChunkHit | dict[str, Any]]) -> list[dict[str, Any]]:
    """Build citations aligned with the 1-based [N] numbering passed to the LLM."""
    out: list[dict[str, Any]] = []
    for row in ordered_contexts:
        if isinstance(row, ChunkHit):
            out.append({"source": row.source_url or row.document_id or "unknown"})
        else:
            out.append({"source": row.get("source_url") or str(row.get("document_id") or "unknown")})
    return out


def _numbered_sources(contexts: list[dict[str, Any]]) -> str:
    chunks = []
    for idx, item in enumerate(contexts, 1):
        chunks.append(f"[{idx}] {str(item.get('content', ''))[:6000]}")
    return "\n\n".join(chunks)


def _format_sources(contexts: list[dict[str, Any]], max_chunks: int | None) -> str:
    if max_chunks is not None and max_chunks > 0 and len(contexts) > max_chunks:
        if any("rerank_score" in c or "score" in c for c in contexts):
            ranked = sorted(
                contexts,
                key=lambda c: float(c.get("rerank_score", c.get("score", 0.0)) or 0.0),
                reverse=True,
            )
            effective = reorder_lost_in_the_middle(ranked[:max_chunks])
        else:
            effective = contexts[:max_chunks]
    else:
        effective = contexts
    return _numbered_sources(effective)


def _citation_system_prompt() -> str:
    return (
        "Answer using only the supplied knowledge, which is numbered [1], [2], ... . "
        "Cite every factual claim inline with its source number, e.g. [1]. "
        "If the knowledge is insufficient, say so plainly without citations."
    )


@functools.lru_cache(maxsize=8)
def _cached_openai_client(client_cls: Any, base_url: str | None, api_key: str, timeout: int) -> Any:
    if base_url:
        return client_cls(base_url=base_url, api_key=api_key, timeout=timeout)
    return client_cls(api_key=api_key, timeout=timeout)


def _get_llm_targets(settings: Any) -> list[_LLMTarget]:
    """Resolve ordered LLM provider targets: primary OpenAI followed by local LLM fallback."""
    targets: list[_LLMTarget] = []
    api_key = settings.openai_api_key.get_secret_value() if hasattr(settings, "openai_api_key") else ""
    if api_key:
        try:
            from openai import AsyncOpenAI

            primary_base_url = getattr(settings, "openai_base_url", "") or None
            client = _cached_openai_client(AsyncOpenAI, primary_base_url, api_key, settings.llm_timeout_seconds)
            targets.append(_LLMTarget(client=client, model=settings.llm_model, max_chunks=None))
        except Exception as exc:
            logger.warning("Failed to initialize primary OpenAI client: %s", exc)

    local_url = getattr(settings, "local_llm_base_url", "")
    if local_url:
        try:
            from openai import AsyncOpenAI

            local_key = (
                settings.local_llm_api_key.get_secret_value()
                if hasattr(settings, "local_llm_api_key")
                else "local"
            ) or "local"
            local_timeout = getattr(settings, "local_llm_timeout_seconds", 120)
            client = _cached_openai_client(AsyncOpenAI, local_url, local_key, local_timeout)
            local_model = getattr(settings, "local_llm_model", "") or settings.llm_model
            max_chunks = getattr(settings, "local_llm_max_context_chunks", 3)
            targets.append(_LLMTarget(client=client, model=local_model, max_chunks=max_chunks))
        except Exception as exc:
            logger.warning("Failed to initialize local LLM client: %s", exc)

    return targets


async def _complete_once(
    client: Any,
    model: str,
    temperature: float,
    query: str,
    source_text: str,
    nudge: str = "",
    max_tokens: int | None = None,
) -> str | None:
    user_content = f"Question: {query}\n\nKnowledge:\n{source_text}"
    if nudge:
        user_content += f"\n\n{nudge}"
    kwargs: dict[str, Any] = {
        "model": model,
        "temperature": temperature,
        "messages": [
            {"role": "system", "content": _citation_system_prompt()},
            {"role": "user", "content": user_content},
        ],
    }
    if max_tokens and max_tokens > 0:
        kwargs["max_tokens"] = max_tokens
    response = await client.chat.completions.create(**kwargs)
    answer = response.choices[0].message.content if response.choices else None
    cleaned = strip_thinking_blocks(answer) if answer else ""
    return cleaned or None


async def generate_response(
    query: str, contexts: list[dict[str, Any]], temperature: float = 0.7, enforce_citations: bool = True
) -> str:
    if not contexts:
        return _fallback_response(contexts)

    settings = get_settings()
    targets = _get_llm_targets(settings)
    if not targets:
        return _fallback_response(contexts)
    max_tokens = getattr(settings, "llm_max_tokens", None)

    for target in targets:
        try:
            source_text = _format_sources(contexts, target.max_chunks)
            answer = await _complete_once(
                target.client, target.model, temperature, query, source_text, max_tokens=max_tokens
            )
            if not answer:
                continue
            if (
                enforce_citations
                and not has_citation_markers(answer)
                and not looks_like_abstention(answer)
            ):
                retried = await _complete_once(
                    target.client,
                    target.model,
                    temperature,
                    query,
                    source_text,
                    nudge="Your previous answer contained no citations like [1]. Answer again, citing every factual claim with its source number.",
                    max_tokens=max_tokens,
                )
                if retried and (has_citation_markers(retried) or looks_like_abstention(retried)):
                    return retried
            return answer
        except Exception as exc:
            logger.warning("LLM generation attempt failed on model %s: %s", target.model, exc)
            continue

    return _fallback_response(contexts)


async def generate_stream_response(
    query: str, contexts: list[dict[str, Any]], temperature: float = 0.7
) -> AsyncIterator[str]:
    """Yield answer tokens incrementally; cascades from primary to local LLM, falling back to chunked excerpts."""
    if not contexts:
        fallback = _fallback_response(contexts)
        chunk_size = 500
        for i in range(0, max(1, len(fallback)), chunk_size):
            yield fallback[i : i + chunk_size]
        return
    settings = get_settings()
    targets = _get_llm_targets(settings)

    for target in targets:
        streamed_any = False
        try:
            source_text = _format_sources(contexts, target.max_chunks)
            stream = await target.client.chat.completions.create(
                model=target.model,
                temperature=temperature,
                stream=True,
                messages=[
                    {"role": "system", "content": _citation_system_prompt()},
                    {"role": "user", "content": f"Question: {query}\n\nKnowledge:\n{source_text}"},
                ],
            )
            async for chunk in stream:
                try:
                    delta = chunk.choices[0].delta.content if chunk.choices else None
                except Exception:
                    delta = None
                if delta:
                    streamed_any = True
                    yield delta
            if streamed_any:
                return
        except Exception as exc:
            logger.warning("LLM stream generation attempt failed on model %s: %s", target.model, exc)
            if streamed_any:
                return
            continue

    # Fallback to chunked context excerpts for progressive SSE
    fallback = _fallback_response(contexts)
    chunk_size = 500
    for i in range(0, max(1, len(fallback)), chunk_size):
        yield fallback[i : i + chunk_size]
