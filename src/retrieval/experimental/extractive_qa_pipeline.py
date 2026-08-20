"""
Extractive QA Pipeline: End-to-end deterministic answer extraction + evidence verification.

Pipeline:
  Query -> Dense Retrieval -> Candidate Extraction -> Candidate Ranking
  -> Evidence Verification -> Answer / Refusal

No LLM. No external knowledge. Corpus is the sole source of truth.
"""

import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

from src.retrieval.experimental.evidence_verifier import (
    EvidenceVerifier,
    EvidenceVerdict,
    SupportLevel,
)

# Import existing components
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from phase6.model_free.query_classifier import QueryClassifier
from phase6.model_free.candidate_extractor import CandidateExtractor
from phase6.model_free.mathematical_ranker import MathematicalRanker
from phase6.model_free.confidence_estimator import ConfidenceEstimator
from phase5.generation.fallback_generator import FallbackGenerator


class ExtractiveQAPipeline:
    """
    Deterministic extractive QA with evidence verification.

    Steps:
      1. Classify query type
      2. Dense retrieval (pre-computed or on-the-fly)
      3. Candidate extraction from each retrieved passage
      4. Candidate ranking
      5. Evidence verification of top candidate
      6. Return answer (if DIRECT support) or refusal
    """

    def __init__(
        self,
        evidence_threshold: float = 0.50,
        min_dense_score: float = 0.0,
        max_candidates_per_passage: int = 10,
    ):
        self.classifier = QueryClassifier()
        self.extractor = CandidateExtractor()
        self.ranker = MathematicalRanker()
        self.confidence_estimator = ConfidenceEstimator()
        self.fallback = FallbackGenerator()
        self.verifier = EvidenceVerifier(threshold=evidence_threshold)
        self.evidence_threshold = evidence_threshold
        self.min_dense_score = min_dense_score
        self.max_candidates_per_passage = max_candidates_per_passage

    def run(
        self,
        query: str,
        dense_hits: List[Dict[str, Any]],
        lang: str = "eng",
    ) -> Dict[str, Any]:
        """
        Run the full pipeline on a query with pre-retrieved dense hits.

        Args:
            query: The user query text.
            dense_hits: List of dense retrieval results, each with
                        passage_id, score, rank, language, text.
            lang: Query language code.

        Returns:
            dict with keys:
              - answer: str or None
              - verdict: "ANSWERABLE" | "UNANSWERABLE" | "INSUFFICIENT_EVIDENCE"
              - support_level: "DIRECT" | "PARTIAL" | "UNSUPPORTED"
              - support_score: float
              - candidate: str or None
              - candidate_type: str or None
              - passage_id: str or None
              - evidence: dict (detailed verification features)
              - all_candidates: list of candidates considered
              - timings: dict of component latencies
        """
        timings = {}

        # Step 1: Classify query
        t0 = time.perf_counter()
        classification = self.classifier.classify(query)
        query_type = classification.get("query_type", "OTHER")
        timings["classify_ms"] = (time.perf_counter() - t0) * 1000

        # Step 2: Filter by minimum dense score
        t0 = time.perf_counter()
        filtered_hits = [
            h for h in dense_hits
            if h.get("score", 0.0) >= self.min_dense_score
        ]
        timings["filter_ms"] = (time.perf_counter() - t0) * 1000

        if not filtered_hits:
            return self._make_refusal(
                query, query_type, lang, timings,
                reason="no_passages_above_threshold"
            )

        # Step 3: Extract candidates from each passage
        t0 = time.perf_counter()
        all_candidates = []
        for hit in filtered_hits:
            cands = self.extractor.extract_candidates(
                hit["text"], hit["passage_id"],
                query=query, query_type=query_type, lang=lang,
            )
            for c in cands[:self.max_candidates_per_passage]:
                c["dense_score"] = hit.get("score", 0.0)
                c["dense_rank"] = hit.get("rank", 999)
                c["passage_language"] = hit.get("language", "unknown")
                c["passage_text"] = hit.get("text", "")
            all_candidates.extend(cands)
        timings["extract_ms"] = (time.perf_counter() - t0) * 1000

        if not all_candidates:
            return self._make_refusal(
                query, query_type, lang, timings,
                reason="no_candidates_extracted"
            )

        # Step 4: Rank candidates
        t0 = time.perf_counter()
        # Prepare passages for the ranker
        passages_for_ranker = [
            {
                "passage_id": h["passage_id"],
                "score": h.get("score", 0.0),
                "text": h.get("text", ""),
            }
            for h in filtered_hits
        ]
        # Dense hits for the ranker (same format)
        dense_for_ranker = [
            {"passage_id": h["passage_id"], "score": h.get("score", 0.0)}
            for h in filtered_hits
        ]
        ranked = self.ranker.score_candidates(
            query, query_type, all_candidates,
            passages_for_ranker, dense_for_ranker, [],
        )
        timings["rank_ms"] = (time.perf_counter() - t0) * 1000

        if not ranked:
            return self._make_refusal(
                query, query_type, lang, timings,
                reason="no_ranked_candidates"
            )

        # Step 5: Evidence verification of top candidates
        t0 = time.perf_counter()
        best_verdict = None
        best_candidate_text = None
        best_candidate_type = None
        best_passage_id = None

        for ranked_cand in ranked[:10]:  # Check top 10 ranked candidates
            cand_text = ranked_cand["candidate"]
            cand_type = ranked_cand["type"]
            pid = ranked_cand["passage_id"]
            passage_text = ranked_cand.get("parent_sentence", ranked_cand.get("passage_text", ""))

            # If parent_sentence is too short, use full passage text
            if len(passage_text) < len(cand_text):
                # Find passage text from dense_hits
                for h in filtered_hits:
                    if h["passage_id"] == pid:
                        passage_text = h.get("text", "")
                        break

            verdict = self.verifier.verify(
                candidate_text=cand_text,
                candidate_type=cand_type,
                passage_text=passage_text,
                passage_id=pid,
                query=query,
                query_type=query_type,
                passage_rank=ranked_cand.get("features", {}).get("dense", 0),
                dense_score=ranked_cand.get("features", {}).get("dense", 0.0),
            )

            if best_verdict is None or verdict.support_score > best_verdict.support_score:
                best_verdict = verdict
                best_candidate_text = cand_text
                best_candidate_type = cand_type
                best_passage_id = pid
        timings["verify_ms"] = (time.perf_counter() - t0) * 1000

        timings["total_ms"] = sum(timings.values())

        if best_verdict is None:
            return self._make_refusal(
                query, query_type, lang, timings,
                reason="verification_failed"
            )

        # Step 6: Decision
        if best_verdict.support_level == SupportLevel.DIRECT:
            verdict_str = "ANSWERABLE"
        elif best_verdict.support_level == SupportLevel.PARTIAL:
            verdict_str = "INSUFFICIENT_EVIDENCE"
        else:
            verdict_str = "UNANSWERABLE"

        return {
            "answer": best_candidate_text if best_verdict.support_level == SupportLevel.DIRECT else None,
            "verdict": verdict_str,
            "support_level": best_verdict.support_level.value,
            "support_score": best_verdict.support_score,
            "candidate": best_candidate_text,
            "candidate_type": best_candidate_type,
            "passage_id": best_passage_id,
            "query_type": query_type,
            "evidence": best_verdict.to_dict(),
            "all_candidates_count": len(all_candidates),
            "ranked_count": len(ranked),
            "timings": timings,
        }

    def _make_refusal(
        self, query: str, query_type: str, lang: str,
        timings: Dict[str, float], reason: str = ""
    ) -> Dict[str, Any]:
        timings["total_ms"] = sum(timings.values())
        return {
            "answer": None,
            "verdict": "UNANSWERABLE",
            "support_level": "UNSUPPORTED",
            "support_score": 0.0,
            "candidate": None,
            "candidate_type": None,
            "passage_id": None,
            "query_type": query_type,
            "evidence": {},
            "all_candidates_count": 0,
            "ranked_count": 0,
            "reason": reason,
            "timings": timings,
        }


if __name__ == "__main__":
    pipeline = ExtractiveQAPipeline(evidence_threshold=0.50)
    # Quick smoke test
    dummy_hits = [
        {"passage_id": "test_p0", "score": 0.85, "rank": 1, "language": "eng",
         "text": "The capital of France is Paris. It is a major European city."},
        {"passage_id": "test_p1", "score": 0.80, "rank": 2, "language": "eng",
         "text": "Ireland is a parliamentary democracy with a capital in Dublin."},
    ]
    result = pipeline.run("What is the capital of France?", dummy_hits, "eng")
    for k, v in result.items():
        if k != "evidence" and k != "all_candidates_count":
            print(f"  {k}: {v}")
