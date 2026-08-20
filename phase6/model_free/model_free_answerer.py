import time
from typing import Dict, Any, List, Optional
from phase6.model_free.candidate_extractor import CandidateExtractor
from phase6.model_free.query_classifier import QueryClassifier
from phase6.model_free.mathematical_ranker import MathematicalRanker
from phase6.model_free.confidence_estimator import ConfidenceEstimator
from phase5.generation.fallback_generator import FallbackGenerator

class ModelFreeAnswerer:
    def __init__(self, confidence_threshold: float = 0.35):
        self.extractor = CandidateExtractor()
        self.classifier = QueryClassifier()
        self.ranker = MathematicalRanker()
        self.confidence_estimator = ConfidenceEstimator()
        self.fallback_gen = FallbackGenerator()
        self.confidence_threshold = confidence_threshold

    def answer_query(
        self,
        query: str,
        target_lang: str,
        passages: List[Dict[str, Any]],
        dense_hits: List[Dict[str, Any]],
        bm25_hits: List[Dict[str, Any]],
        weights: Optional[Dict[str, float]] = None
    ) -> Dict[str, Any]:
        t_start = time.time()
        latencies = {}

        # 1. Question Type Routing / Classification
        t0 = time.time()
        class_res = self.classifier.classify(query)
        q_type = class_res["query_type"]
        latencies["classification_ms"] = (time.time() - t0) * 1000

        # 2. Candidate Extraction
        t0 = time.time()
        all_candidates = []
        for p in passages:
            cands = self.extractor.extract_candidates(
                passage_text=p["text"],
                passage_id=p["passage_id"],
                query=query,
                query_type=q_type,
                lang=target_lang
            )
            all_candidates.extend(cands)
        latencies["extraction_ms"] = (time.time() - t0) * 1000

        # Refusal check for empty candidate set
        if not all_candidates:
            refusal_ans = self.fallback_gen.get_low_confidence_fallback(target_lang)
            total_latency = (time.time() - t_start) * 1000
            latencies["total_ms"] = total_latency
            return {
                "answer": refusal_ans,
                "supporting_passage": "",
                "confidence_score": 0.0,
                "answer_type": "refusal",
                "evidence_id": "None",
                "latencies_ms": latencies,
                "rejected": True,
                "ranked_candidates": []
            }

        # 3. Mathematical Ranking (No Neural Model)
        t0 = time.time()
        ranked_cands = self.ranker.score_candidates(
            query=query,
            query_type=q_type,
            candidates=all_candidates,
            passages=passages,
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            weights=weights
        )
        latencies["ranking_ms"] = (time.time() - t0) * 1000

        # 4. Probabilistic Confidence Scorer
        t0 = time.time()
        confidence = self.confidence_estimator.predict_probability(ranked_cands)
        latencies["confidence_ms"] = (time.time() - t0) * 1000

        # Top candidate selection
        top_cand = ranked_cands[0]
        ans_text = top_cand["candidate"]
        evidence_id = top_cand["passage_id"]

        supporting_passage = ""
        for p in passages:
            if p["passage_id"] == evidence_id:
                supporting_passage = p["text"]
                break

        # 5. Abstention Threshold Check
        rejected = False
        if confidence < self.confidence_threshold:
            ans_text = self.fallback_gen.get_low_confidence_fallback(target_lang)
            rejected = True

        total_latency = (time.time() - t_start) * 1000
        latencies["total_ms"] = total_latency

        return {
            "answer": ans_text,
            "supporting_passage": supporting_passage,
            "confidence_score": confidence,
            "answer_type": "refusal" if rejected else top_cand["type"],
            "evidence_id": evidence_id,
            "latencies_ms": latencies,
            "rejected": rejected,
            "ranked_candidates": ranked_cands
        }

if __name__ == "__main__":
    answerer = ModelFreeAnswerer()
    passages = [{"passage_id": "p1", "score": 0.85, "text": "Demolition cost is $50,000."}]
    res = answerer.answer_query("demolition cost", "eng", passages, [{"passage_id": "p1", "score": 0.8}], [{"passage_id": "p1", "score": 0.9}])
    print(res)
