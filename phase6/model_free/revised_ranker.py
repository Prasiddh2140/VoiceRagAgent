from typing import List, Dict, Any, Tuple, Optional
import re
import numpy as np

class RevisedRanker:
    def __init__(self):
        # Optimized manually calibrated weights
        self.default_weights = {
            "dense": 1.0,
            "bm25": 0.8,
            "coverage": 1.2,
            "overlap_token": 1.0,
            "overlap_char": 0.5,
            "jaccard": 1.0,
            "entity_consistency": 1.0,
            "numeric_consistency": 1.0,
            "reciprocal_rank": 1.2,
            "position": 0.5,
            "retrieval_score": 1.5,
            "length_penalty": -0.3,
            "compatibility": 1.0,
            "evidence_agreement": 0.8,
            "cross_lang_agreement": 0.6
        }

        self.type_compatibility = {
            "NUMERIC": {"currency": 1.0, "percentage": 1.0, "date": 0.6, "time": 0.8, "measurement": 1.0, "number": 0.8},
            "PERSON": {"entity": 1.0, "noun_phrase": 0.6, "query_span": 0.5},
            "ENTITY": {"entity": 1.0, "noun_phrase": 0.7, "query_span": 0.5},
            "LOCATION": {"location": 1.0, "noun_phrase": 0.6},
            "DEFINITION": {"sentence": 1.0, "clause": 0.8},
            "DESCRIPTION": {"sentence": 1.0, "clause": 0.8, "query_span": 0.6},
            "LIST": {"list_item": 1.0, "sentence": 0.7, "clause": 0.6},
            "COMPARISON": {"sentence": 1.0, "clause": 0.8},
            "OTHER": {"sentence": 1.0, "clause": 0.8, "query_span": 0.7}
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

        # Maps for quick lookup
        dense_scores = {h["passage_id"]: h["score"] for h in dense_hits}
        bm25_scores = {h["passage_id"]: h["score"] for h in bm25_hits}
        passage_fused = {p["passage_id"]: p["score"] for p in passages}
        passage_texts = {p["passage_id"]: p["text"] for p in passages}
        passage_ranks = {p["passage_id"]: idx + 1 for idx, p in enumerate(passages)}

        query_tokens = set(self.tokenize(query))
        query_char_set = set(query.lower())

        # Count occurrences of candidate text across all retrieved passages (Feature 14: Evidence agreement)
        cand_counts = {}
        for c in candidates:
            c_text_norm = c["text"].lower().strip()
            if c_text_norm not in cand_counts:
                count = sum(1 for p in passages if c_text_norm in p["text"].lower())
                cand_counts[c_text_norm] = count / len(passages) if len(passages) > 0 else 0.0

        # Count occurrences of canonical IDs (Feature 15: Cross-language evidence agreement)
        canonical_counts = {}
        for c in candidates:
            pid = c["passage_id"]
            parts = pid.split("_")
            if len(parts) >= 3:
                canon_id = parts[0]
                if canon_id not in canonical_counts:
                    count = sum(1 for p in passages if p["passage_id"].split("_")[0] == canon_id)
                    canonical_counts[canon_id] = count / len(passages) if len(passages) > 0 else 0.0

        scored_candidates = []
        for c in candidates:
            pid = c["passage_id"]
            c_text = c["text"]
            c_type = c["type"]
            p_text = passage_texts.get(pid, "")

            # Tokenize candidate
            cand_tokens = set(self.tokenize(c_text))
            cand_char_set = set(c_text.lower())

            # Find parent sentence
            parent_sentence = c_text
            for s in re.split(r'(?:\.|\?|!।|\n)+', p_text):
                if c_text in s:
                    parent_sentence = s.strip()
                    break
            sent_tokens = set(self.tokenize(parent_sentence))

            # Feature 1: Dense score
            f_dense = dense_scores.get(pid, 0.0)

            # Feature 2: BM25 score
            f_bm25 = bm25_scores.get(pid, 0.0)

            # Feature 3: Query coverage
            overlap_words = query_tokens & sent_tokens
            f_coverage = len(overlap_words) / len(query_tokens) if len(query_tokens) > 0 else 0.0

            # Feature 4: Token overlap
            f_overlap_token = len(cand_tokens & query_tokens) / len(query_tokens) if len(query_tokens) > 0 else 0.0

            # Feature 5: Character overlap
            f_overlap_char = len(cand_char_set & query_char_set) / len(query_char_set) if len(query_char_set) > 0 else 0.0

            # Feature 6: Jaccard similarity
            union_tokens = len(cand_tokens | query_tokens)
            f_jaccard = len(cand_tokens & query_tokens) / union_tokens if union_tokens > 0 else 0.0

            # Feature 7: Entity consistency
            has_entity = any(tok.istitle() or any(loc in tok for loc in ["pur", "nagar", "city", "state", "देश"]) for tok in cand_tokens)
            f_entity_consistency = 1.0 if (has_entity and query_type in ["ENTITY", "PERSON", "LOCATION"]) else 0.0

            # Feature 8: Numeric consistency
            has_number = any(re.search(r'\d|[\u0966-\u096F]', tok) for tok in cand_tokens)
            f_numeric_consistency = 1.0 if (has_number and query_type == "NUMERIC") else 0.0

            # Feature 9: Reciprocal rank of passage
            p_rank = passage_ranks.get(pid, 10)
            f_reciprocal_rank = 1.0 / p_rank

            # Feature 10: Sentence position in passage
            all_sents = [s.strip() for s in re.split(r'(?:\.|\?|!|।|\n)+', p_text) if s.strip()]
            try:
                sent_idx = next(idx for idx, s in enumerate(all_sents) if parent_sentence in s or s in parent_sentence)
                f_position = 1.0 - (sent_idx / len(all_sents)) if len(all_sents) > 0 else 0.5
            except StopIteration:
                f_position = 0.5

            # Feature 11: Retrieval fused score
            f_retrieval_score = passage_fused.get(pid, 0.0)

            # Feature 12: Candidate length penalty
            f_length_penalty = min(1.0, len(cand_tokens) / 25.0)

            # Feature 13: Query type compatibility
            compat = self.type_compatibility.get(query_type, {})
            f_compatibility = compat.get(c_type, 0.0)

            # Feature 14: Evidence agreement
            f_evidence_agreement = cand_counts.get(c_text.lower().strip(), 0.0)

            # Feature 15: Cross-language evidence agreement
            parts = pid.split("_")
            canon_id = parts[0] if len(parts) >= 3 else "None"
            f_cross_lang_agreement = canonical_counts.get(canon_id, 0.0)

            # Compute linear combination score
            final_score = (
                w.get("dense", 0.0) * f_dense +
                w.get("bm25", 0.0) * f_bm25 +
                w.get("coverage", 0.0) * f_coverage +
                w.get("overlap_token", 0.0) * f_overlap_token +
                w.get("overlap_char", 0.0) * f_overlap_char +
                w.get("jaccard", 0.0) * f_jaccard +
                w.get("entity_consistency", 0.0) * f_entity_consistency +
                w.get("numeric_consistency", 0.0) * f_numeric_consistency +
                w.get("reciprocal_rank", 0.0) * f_reciprocal_rank +
                w.get("position", 0.0) * f_position +
                w.get("retrieval_score", 0.0) * f_retrieval_score +
                w.get("length_penalty", 0.0) * f_length_penalty +
                w.get("compatibility", 0.0) * f_compatibility +
                w.get("evidence_agreement", 0.0) * f_evidence_agreement +
                w.get("cross_lang_agreement", 0.0) * f_cross_lang_agreement
            )

            features = {
                "dense": f_dense,
                "bm25": f_bm25,
                "coverage": f_coverage,
                "overlap_token": f_overlap_token,
                "overlap_char": f_overlap_char,
                "jaccard": f_jaccard,
                "entity_consistency": f_entity_consistency,
                "numeric_consistency": f_numeric_consistency,
                "reciprocal_rank": f_reciprocal_rank,
                "position": f_position,
                "retrieval_score": f_retrieval_score,
                "length_penalty": f_length_penalty,
                "compatibility": f_compatibility,
                "evidence_agreement": f_evidence_agreement,
                "cross_lang_agreement": f_cross_lang_agreement
            }

            scored_candidates.append({
                "candidate": c_text,
                "type": c_type,
                "passage_id": pid,
                "parent_sentence": parent_sentence,
                "final_score": float(final_score),
                "features": features
            })

        scored_candidates = sorted(scored_candidates, key=lambda x: x["final_score"], reverse=True)
        return scored_candidates
