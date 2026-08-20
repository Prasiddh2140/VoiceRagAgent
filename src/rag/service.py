"""RAGService — production orchestration layer.

    RAGService
       |
       +-- Query preprocessing (script-based language detection)
       |
       +-- Optimized dense retrieval (FROZEN Phase 7B path)
       |
       +-- Evidence verification (FROZEN Phase 7B path)
       |
       +-- Answer generation (evidence-only extractive QA)
       |
       +-- Citation construction (real corpus passage IDs)
       |
       +-- Response formatting (RAGResponse)

Models load once at startup; warmup runs before the service serves requests.
Every request reports per-stage latency (preprocessing/retrieval/verification/
generation/citation/total). Errors never propagate to the caller.
"""

import time
from pathlib import Path
from typing import Optional

import torch

from src.rag.citations import CitationBuilder
from src.rag.evidence import EvidenceEngine
from src.rag.generation import AnswerGenerator
from src.rag.models import LatencyBreakdown, RAGResponse, RAGResult
from src.rag.preprocessing import clean_query, detect_language
from src.rag.retrieval import DenseRetrieverService


class RAGService:
    def __init__(self, base_dir, device: str = "cuda", top_k: int = 10):
        self.base_dir = Path(base_dir)
        self.device = device
        self.top_k = top_k
        self.prod = self.base_dir / "data" / "production"
        self.retriever = None
        self.evidence = None
        self.generator = None
        self.citations = None
        self.last_pipeline_ms = None

    def load(self) -> None:
        self.retriever = DenseRetrieverService(
            self.base_dir / "data" / "models" / "multilingual_retriever" / "full_train",
            self.prod / "indexes" / "dense" / "passage_flat.index",
            self.prod / "indexes" / "dense" / "passage_ids.json",
            self.prod / "corpus" / "corpus.jsonl",
            device=self.device,
        )
        self.retriever.load()
        self.evidence = EvidenceEngine()
        self.generator = AnswerGenerator(device=self.device)
        self.generator.load()
        self.citations = CitationBuilder()

    def warmup(self) -> None:
        self.generator.warmup()
        self.retriever.search("test query for warm up", top_k=self.top_k)
        torch.cuda.synchronize()

    def query(self, text: str, language: Optional[str] = None) -> RAGResult:
        lat = LatencyBreakdown()
        t_total = time.perf_counter()
        try:
            t0 = time.perf_counter()
            query = clean_query(text)
            if not query:
                raise ValueError("Query cannot be empty.")
            lang = language or detect_language(query)
            lat.preprocessing_ms = (time.perf_counter() - t0) * 1000

            hits, lat.retrieval_ms = DenseRetrieverService.timed_search(
                self.retriever, query, top_k=self.top_k)

            t0 = time.perf_counter()
            evidence = self.evidence.verify(query, hits, lang=lang)
            torch.cuda.synchronize()
            lat.verification_ms = (time.perf_counter() - t0) * 1000

            ev_dict = {
                "verdict": evidence.verdict,
                "support_score": evidence.support_score,
                "passage_id": evidence.passage_id,
                "passage_text": evidence.passage_text,
                "passage_language": evidence.passage_language,
                "passage_rank": evidence.passage_rank,
                "answer_candidate": evidence.answer_candidate,
                "direct_passages": evidence.direct_passages,
            }
            gen = self.generator.generate(query, evidence.verdict,
                                          evidence.support_score, ev_dict)
            lat.generation_ms = gen["generation_ms"]

            t0 = time.perf_counter()
            citation_list = self.citations.build(ev_dict)
            lat.citation_ms = (time.perf_counter() - t0) * 1000

            lat.total_ms = (time.perf_counter() - t_total) * 1000
            self.last_pipeline_ms = round(lat.retrieval_ms + lat.verification_ms, 2)
            response = RAGResponse(
                answer=gen["answer"],
                verdict=evidence.verdict,
                support_score=evidence.support_score,
                citations=citation_list,
                language=lang,
                query=query,
                latency=lat,
                metadata={
                    "generation_source": gen.get("source"),
                    "answer_span": gen.get("answer_span"),
                    "qa_confidence": gen.get("qa_confidence"),
                    "query_type": evidence.query_type,
                    "refused_by_negation_guard": evidence.refused_by_negation_guard,
                },
            )
            return RAGResult(response=response)
        except Exception as e:
            lat.total_ms = (time.perf_counter() - t_total) * 1000
            return RAGResult(
                response=RAGResponse(
                    answer="An internal error occurred while processing the query.",
                    verdict="ERROR",
                    support_score=0.0,
                    citations=[],
                    language=language or "unknown",
                    query=text,
                    latency=lat,
                    metadata={"error": str(e)},
                ),
                error=str(e),
            )