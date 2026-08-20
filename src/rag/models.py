"""Response dataclasses for the production RAG service."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class LatencyBreakdown:
    preprocessing_ms: float = 0.0
    retrieval_ms: float = 0.0
    verification_ms: float = 0.0
    generation_ms: float = 0.0
    citation_ms: float = 0.0
    total_ms: float = 0.0

    def to_dict(self) -> Dict[str, float]:
        return {
            "preprocessing_ms": self.preprocessing_ms,
            "retrieval_ms": self.retrieval_ms,
            "verification_ms": self.verification_ms,
            "generation_ms": self.generation_ms,
            "citation_ms": self.citation_ms,
            "total_ms": self.total_ms,
        }


@dataclass
class Citation:
    passage_id: str
    text: str
    support_score: float
    language: str
    rank: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passage_id": self.passage_id,
            "text": self.text,
            "support_score": round(self.support_score, 4),
            "language": self.language,
            "rank": self.rank,
        }


@dataclass
class RAGResponse:
    answer: str
    verdict: str
    support_score: float
    citations: List[Citation]
    language: str
    query: str
    latency: LatencyBreakdown
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "answer": self.answer,
            "verdict": self.verdict,
            "support_score": round(self.support_score, 4),
            "citations": [c.to_dict() for c in self.citations],
            "language": self.language,
            "query": self.query,
            "latency": self.latency.to_dict(),
            "metadata": self.metadata,
        }


@dataclass
class RAGResult:
    response: RAGResponse
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        if self.error:
            return {"error": self.error}
        return self.response.to_dict()