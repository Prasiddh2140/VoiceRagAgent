from typing import List, Dict, Any, Tuple, Optional
import re

class MathematicalRanker:
    def __init__(self):
        # Default manually selected weights
        self.default_weights = {
            "w1_dense": 1.0,
            "w2_bm25": 0.8,
            "w3_coverage": 1.2,
            "w4_entity_overlap": 1.0,
            "w5_numeric_overlap": 1.0,
            "w6_retrieval_score": 1.5,
            "w7_length_penalty": 0.3
        }

        # Query type to candidate type compatibility matching scores
        self.type_compatibility = {
            "NUMERIC": {"currency": 1.0, "percentage": 1.0, "date": 0.6, "time": 0.8, "measurement": 1.0, "number": 0.8},
            "PERSON": {"entity": 1.0, "noun_phrase": 0.6, "query_span": 0.5},
            "ENTITY": {"entity": 1.0, "noun_phrase": 0.7, "query_span": 0.5},
            "LOCATION": {"location": 1.0, "noun_phrase": 0.6},
            "DEFINITION": {"sentence": 1.0, "clause": 0.8},
            "DESCRIPTION": {"sentence": 1.0, "clause": 0.8, "query_span": 0.6},
            "LIST": {"list_item": 1.0, "sentence": 0.7, "clause": 0.6},
            "COMPARISON": {"sentence": 1.0, "clause": 0.8},
            "OTHER": {"sentence": 1.0, "clause": 0.8, "query_span": 0.7, "noun_phrase": 0.6}
        }

    def tokenize(self, text: str) -> List[str]:
        return [w.lower() for w in re.findall(r"[a-zA-Z0-9\u0900-\u0D7F]+", text) if w]

    def score_candidates(
        self,
        query: str,
        query_type: str,
        candidates: List[Dict[str, Any]],
        passages: List[Dict[str, Any]],
        dense_hits: List[Dict[str, Any]],
        bm25_hits: List[Dict[str, Any]],
        weights: Optional[Dict[str, float]] = None
    ) -> List[Dict[str, Any]]:
        if not candidates:
            return []

        w = weights if weights is not None else self.default_weights

        # Create quick maps for fast retrieval lookup
        dense_scores = {h["passage_id"]: h["score"] for h in dense_hits}
        bm25_scores = {h["passage_id"]: h["score"] for h in bm25_hits}
        passage_fused = {p["passage_id"]: p["score"] for p in passages}
        passage_texts = {p["passage_id"]: p["text"] for p in passages}

        query_tokens = set(self.tokenize(query))

        scored_candidates = []
        for c in candidates:
            pid = c["passage_id"]
            c_text = c["text"]
            c_type = c["type"]
            p_text = passage_texts.get(pid, "")

            # Tokenize candidate
            cand_tokens = set(self.tokenize(c_text))

            # 1. Parent sentence finder (lexical sentence boundary split)
            parent_sentence = c_text
            for s in re.split(r'(?:\.|\?|!।|\n)+', p_text):
                if c_text in s:
                    parent_sentence = s.strip()
                    break
            sent_tokens = set(self.tokenize(parent_sentence))

            # Feature 1: Dense score of parent passage
            f_dense = dense_scores.get(pid, 0.0)

            # Feature 2: BM25 score of parent passage
            f_bm25 = bm25_scores.get(pid, 0.0)

            # Feature 3: Query term coverage (fraction of query words in candidate sentence)
            overlap_words = query_tokens & sent_tokens
            f_coverage = len(overlap_words) / len(query_tokens) if len(query_tokens) > 0 else 0.0

            # Feature 4: Jaccard overlap between candidate and query
            common_overlap = len(cand_tokens & query_tokens)
            union_overlap = len(cand_tokens | query_tokens)
            f_overlap = common_overlap / union_overlap if union_overlap > 0 else 0.0

            # Feature 5: Entity overlap (capitalized tokens or location markers fraction in candidate)
            entity_count = sum(1 for tok in cand_tokens if tok.istitle() or any(loc in tok for loc in ["pur", "nagar", "city", "state", "দেশ", "ভারত"]))
            f_entity_overlap = entity_count / len(cand_tokens) if len(cand_tokens) > 0 else 0.0

            # Feature 6: Numeric overlap (fraction of digits / numeric characters in candidate)
            numeric_count = sum(1 for tok in cand_tokens if re.search(r'\d|[\u0966-\u096F\u09E6-\u09EF]', tok))
            f_numeric_overlap = numeric_count / len(cand_tokens) if len(cand_tokens) > 0 else 0.0

            # Feature 7: Sentence Position in passage
            all_sents = [s.strip() for s in re.split(r'(?:\.|\?|!|।|\n)+', p_text) if s.strip()]
            try:
                sent_idx = next(idx for idx, s in enumerate(all_sents) if parent_sentence in s or s in parent_sentence)
                f_position = 1.0 - (sent_idx / len(all_sents)) if len(all_sents) > 0 else 0.5
            except StopIteration:
                f_position = 0.5

            # Feature 8: Fused passage retrieval score
            f_retrieval_score = passage_fused.get(pid, 0.0)

            # Feature 9: Candidate length penalty
            f_length_penalty = min(1.0, len(cand_tokens) / 25.0)

            # Feature 10: Question-type compatibility
            compat = self.type_compatibility.get(query_type, {})
            f_compatibility = compat.get(c_type, 0.0)

            # Compute linear combination score
            final_score = (
                w["w1_dense"] * f_dense +
                w["w2_bm25"] * f_bm25 +
                w["w3_coverage"] * f_coverage +
                w["w4_entity_overlap"] * f_entity_overlap +
                w["w5_numeric_overlap"] * f_numeric_overlap +
                w["w6_retrieval_score"] * f_retrieval_score -
                w["w7_length_penalty"] * f_length_penalty
            )

            features = {
                "dense": f_dense,
                "bm25": f_bm25,
                "coverage": f_coverage,
                "overlap": f_overlap,
                "entity_overlap": f_entity_overlap,
                "numeric_overlap": f_numeric_overlap,
                "position": f_position,
                "retrieval_score": f_retrieval_score,
                "length_penalty": f_length_penalty,
                "compatibility": f_compatibility
            }

            scored_candidates.append({
                "candidate": c_text,
                "type": c_type,
                "passage_id": pid,
                "parent_sentence": parent_sentence,
                "final_score": float(final_score),
                "features": features
            })

        # Sort descending
        scored_candidates = sorted(scored_candidates, key=lambda x: x["final_score"], reverse=True)
        return scored_candidates

if __name__ == "__main__":
    ranker = MathematicalRanker()
    cands = [{"text": "$50,000", "type": "currency", "passage_id": "p1"}]
    passages = [{"passage_id": "p1", "score": 0.85, "text": "Demolition cost is $50,000."}]
    res = ranker.score_candidates("demolition cost", "NUMERIC", cands, passages, [{"passage_id": "p1", "score": 0.8}], [{"passage_id": "p1", "score": 0.9}])
    print(res)
