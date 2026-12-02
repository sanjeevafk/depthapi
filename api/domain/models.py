"""Minimal core domain types shared across storage, retrieval, and inference."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

ScoreScale = Literal["dense", "rrf", "logit", "prob", "concept"]


@dataclass
class ChunkHit:
    """Single retrieved context unit flowing from storage through rerank to prompt synthesis."""

    document_id: str
    content: str
    score: float = 0.0
    source_url: str | None = None
    match_source: str = "hybrid"
    rerank_score: float | None = None
    rerank_scale: Literal["logit", "prob"] | None = None
    concept_name: str | None = None

    @classmethod
    def from_row(cls, row: dict[str, Any], *, default_source: str = "hybrid") -> ChunkHit:
        """Normalize a Postgres record or test dict into a typed ChunkHit."""
        rerank_raw = row.get("rerank_score")
        rerank_val = float(rerank_raw) if rerank_raw is not None else None
        scale = row.get("rerank_scale")
        if scale not in ("logit", "prob") and rerank_val is not None:
            scale = "prob" if 0.0 <= rerank_val <= 1.0 else "logit"
        return cls(
            document_id=str(row.get("document_id") or ""),
            content=str(row.get("content") or ""),
            score=float(row.get("score") or 0.0),
            source_url=row.get("source_url"),
            match_source=str(row.get("match_source") or default_source),
            rerank_score=rerank_val,
            rerank_scale=scale,
            concept_name=row.get("concept_name"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize back to the wire/JSON dict shape expected by API responses."""
        out: dict[str, Any] = {
            "content": self.content,
            "document_id": self.document_id,
            "source_url": self.source_url,
            "score": self.score,
            "match_source": self.match_source,
        }
        if self.rerank_score is not None:
            out["rerank_score"] = self.rerank_score
        if self.concept_name is not None:
            out["concept_name"] = self.concept_name
        return out


@dataclass(frozen=True)
class RetrievalResult:
    """Output of the retrieval/rerank/CRAG pipeline prior to LLM synthesis."""

    contexts: list[ChunkHit]
    confidence: str
    metadata: dict[str, Any] = field(default_factory=dict)
