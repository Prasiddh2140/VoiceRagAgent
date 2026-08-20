"""Production RAG package: service, generation, citations, STT/voice integration.

Wraps the FROZEN Phase 7B retrieval/evidence path. Never modifies frozen artifacts.
"""

from src.rag.models import (
    Citation,
    LatencyBreakdown,
    RAGResponse,
    RAGResult,
)
from src.rag.service import RAGService

__all__ = [
    "RAGService",
    "RAGResponse",
    "RAGResult",
    "Citation",
    "LatencyBreakdown",
]