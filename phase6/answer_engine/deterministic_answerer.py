import time
from typing import Dict, Any, List, Optional
from phase6.answer_engine.candidate_extractor import CandidateExtractor
from phase6.answer_engine.query_classifier import QueryClassifier
from phase6.answer_engine.candidate_ranker import CandidateRanker
from phase6.answer_engine.confidence_model import ConfidenceModel
from phase5.generation.fallback_generator import FallbackGenerator

class DeterministicAnswerer:
    def __init__(self, sentence_transformer_model=None, confidence_threshold: float = 0.35):
        self.extractor = CandidateExtractor()
        self.classifier = QueryClassifier()
        self.ranker = CandidateRanker(sentence_transformer_model)
        self.confidence_model = ConfidenceModel()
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
        
        # 1. Query type classification
        t0 = time.time()
        class_res = self.classifier.classify(query)
        q_type = class_res["query_type"]
        latencies["classification_ms"] = (time.time() - t0) * 1000
        
        # 2. Extract Candidates
        t0 = time.time()
        all_candidates = []
        for p in passages:
            cands = self.extractor.extract_candidates(p["text"], p["passage_id"], query, target_lang)
            all_candidates.extend(cands)
        latencies["extraction_ms"] = (time.time() - t0) * 1000
        
        # Handle case with no candidates found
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
                "rejected": True
            }
            
        # 3. Score and Rank candidates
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
        
        # 4. Confidence Estimation
        t0 = time.time()
        confidence = self.confidence_model.predict_confidence(ranked_cands)
        latencies["confidence_ms"] = (time.time() - t0) * 1000
        
        # Get top candidate
        top_cand = ranked_cands[0]
        ans_text = top_cand["candidate"]
        evidence_id = top_cand["passage_id"]
        
        # Find supporting passage text
        supporting_passage = ""
        for p in passages:
            if p["passage_id"] == evidence_id:
                supporting_passage = p["text"]
                break
                
        # 5. Threshold Refusal Check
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
            "ranked_candidates": [{
                "candidate": r["candidate"],
                "type": r["type"],
                "score": r["final_score"]
            } for r in ranked_cands[:5]]
        }

if __name__ == "__main__":
    answerer = DeterministicAnswerer()
    passages = [
        {"passage_id": "p1", "score": 0.85, "text": "14 x 20 x 10' कंक्रीट स्तंभ विध्वंस की लागत ₹50,000 है। यह कार्य 15-08-2026 को 5 घंटे में पूरा होगा।"}
    ]
    hits = [{"passage_id": "p1", "score": 0.85}]
    
    res = answerer.answer_query(
        query="विध्वंस की लागत कितनी है",
        target_lang="hin",
        passages=passages,
        dense_hits=hits,
        bm25_hits=hits
    )
    print("Answer response:")
    print(res)
