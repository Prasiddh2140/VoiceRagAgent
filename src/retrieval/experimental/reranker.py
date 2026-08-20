"""
Cross-Encoder Reranker for multilingual passage reranking.

Uses a multilingual cross-encoder to rescore (query, passage) pairs.
Model: BAAI/bge-reranker-v2-m3 — supports 100+ languages including Indic scripts.

No modification to production retrievers.
Preserves dense scores; attaches reranker_score separately.
"""

import time
from typing import Dict, List, Any, Optional


class CrossEncoderReranker:
    """
    Multilingual cross-encoder reranker.

    Takes dense retrieval candidates and rescores them using a cross-encoder
    that jointly encodes (query, passage) pairs.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        batch_size: int = 32,
        max_length: int = 512,
    ):
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        self.model = None

    def load(self):
        """Load the cross-encoder model."""
        from sentence_transformers import CrossEncoder
        t0 = time.time()
        print(f"Loading CrossEncoder reranker: {self.model_name}")
        self.model = CrossEncoder(
            self.model_name,
            device=self.device,
            max_length=self.max_length,
        )
        print(f"CrossEncoder loaded in {time.time() - t0:.2f}s")

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        """
        Rerank candidates using cross-encoder scoring.

        Args:
            query: The query text.
            candidates: List of dicts, each with at least:
                - passage_id: str
                - score: float (dense score)
                - text: str (passage text)
                - language: str
                Additional keys are preserved.
            top_k: Number of results to return.

        Returns:
            List of dicts sorted by reranker_score descending, each with:
                - passage_id: str
                - dense_score: float (original dense score)
                - reranker_score: float (cross-encoder score)
                - original_rank: int (1-based rank in dense results)
                - reranked_rank: int (1-based rank after reranking)
                - text: str
                - language: str
                - all original keys preserved
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load() first.")

        if not candidates:
            return []

        t0 = time.perf_counter()

        # Prepare (query, passage) pairs
        pairs = [(query, c.get("text", "")) for c in candidates]

        # Score all pairs at once (CrossEncoder handles internal batching)
        raw_scores = self.model.predict(pairs, show_progress_bar=False)
        all_scores = raw_scores.tolist() if hasattr(raw_scores, 'tolist') else list(raw_scores)

        rerank_ms = (time.perf_counter() - t0) * 1000

        # Build results with both scores
        results = []
        for i, (cand, rscore) in enumerate(zip(candidates, all_scores)):
            result = dict(cand)  # preserve all original keys
            result["dense_score"] = cand.get("score", 0.0)
            result["reranker_score"] = float(rscore)
            result["original_rank"] = cand.get("rank", i + 1)
            results.append(result)

        # Sort by reranker_score descending, with deterministic tiebreaking
        # (by original_rank ascending for stable ordering)
        results.sort(
            key=lambda x: (-x["reranker_score"], x["original_rank"])
        )

        # Assign reranked ranks
        for i, r in enumerate(results):
            r["reranked_rank"] = i + 1

        reranked = results[:top_k]

        return reranked

    def get_latency_info(self, rerank_ms: float) -> Dict[str, float]:
        """Return latency breakdown."""
        return {"reranker_ms": rerank_ms}


class NoOpReranker:
    """
    Pass-through reranker that preserves dense ordering.
    Used as a control/baseline to ensure the pipeline works identically.
    """

    def __init__(self):
        self.model = None

    def load(self):
        pass

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        results = []
        for i, cand in enumerate(candidates):
            result = dict(cand)
            result["dense_score"] = cand.get("score", 0.0)
            result["reranker_score"] = cand.get("score", 0.0)
            result["original_rank"] = cand.get("rank", i + 1)
            result["reranked_rank"] = i + 1
            results.append(result)
        return results[:top_k]
