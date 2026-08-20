from typing import List, Dict, Any, Tuple, Optional
import numpy as np
import re

class CandidateRanker:
    def __init__(self, sentence_transformer_model=None):
        self.model = sentence_transformer_model
        
        # Default manually-selected weights
        self.default_weights = {
            "w1_retrieval": 1.0,
            "w2_semantic": 1.5,
            "w3_lexical": 0.8,
            "w4_query_type": 1.2,
            "w5_candidate_type": 0.5,
            "w6_sentence_pos": 0.4,
            "w7_evidence_density": 0.6,
            "w8_agreement": 1.0,
            "w9_length_penalty": 0.3
        }
        
        # Mapping from query type to candidate type suitability weights
        self.query_type_suitability = {
            "percentage": {"percentage": 1.0, "number": 0.6},
            "numeric/currency": {"currency": 1.0, "measurement": 0.8, "number": 0.6},
            "date/time": {"date": 1.0, "time": 0.8, "number": 0.4},
            "person/entity": {"entity": 1.0, "noun_phrase": 0.6},
            "location": {"location": 1.0, "noun_phrase": 0.6},
            "definition": {"sentence": 1.0, "clause": 0.8, "noun_phrase": 0.6},
            "explanation": {"sentence": 1.0, "clause": 0.8},
            "comparison": {"sentence": 1.0, "clause": 0.8},
            "description": {"sentence": 1.0, "clause": 0.8, "noun_phrase": 0.6, "query_span": 0.7}
        }
        
        self.candidate_type_prior = {
            "currency": 1.0,
            "percentage": 1.0,
            "date": 1.0,
            "time": 1.0,
            "measurement": 1.0,
            "location": 1.0,
            "entity": 1.0,
            "number": 0.8,
            "noun_phrase": 0.7,
            "query_span": 0.6,
            "clause": 0.5,
            "sentence": 0.4
        }

    def tokenize(self, text: str) -> List[str]:
        # Simple lowercase words tokenization
        return [w.lower() for w in re.findall(r"[a-zA-Z0-9\u0900-\u0D7F]+", text) if w]

    def compute_semantic_similarities(self, query: str, sentences: List[str]) -> Dict[str, float]:
        """Computes cosine similarity between query and candidate sentences in a batch"""
        if not self.model or not sentences:
            return {s: 0.0 for s in sentences}
            
        try:
            # Clean duplicate sentences to save encoding time
            unique_sentences = list(set(sentences))
            
            # Encode query and sentences
            q_emb = self.model.encode(query, convert_to_numpy=True, show_progress_bar=False)
            q_norm = np.linalg.norm(q_emb)
            if q_norm > 0:
                q_emb = q_emb / q_norm
                
            s_embs = self.model.encode(unique_sentences, convert_to_numpy=True, show_progress_bar=False)
            s_norms = np.linalg.norm(s_embs, axis=1, keepdims=True)
            s_embs = np.divide(s_embs, s_norms, out=np.zeros_like(s_embs), where=s_norms>0)
            
            similarities = np.dot(s_embs, q_emb)
            # Map back
            sim_map = {}
            for idx, s in enumerate(unique_sentences):
                # Cosine similarity is usually in [-1, 1], let's clip to [0, 1] for normalization
                sim_map[s] = float(max(0.0, similarities[idx]))
            
            return sim_map
        except Exception as e:
            # Fallback
            return {s: 0.0 for s in sentences}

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
        
        # Precompute lists/maps
        dense_pids = {h["passage_id"] for h in dense_hits}
        bm25_pids = {h["passage_id"] for h in bm25_hits}
        agreement_pids = dense_pids & bm25_pids
        
        passage_score_map = {p["passage_id"]: p["score"] for p in passages}
        passage_text_map = {p["passage_id"]: p["text"] for p in passages}
        
        # Helper to tokenize query
        query_tokens = set(self.tokenize(query))
        
        # Helper to extract parent sentences of candidates
        cand_sentences = []
        for c in candidates:
            pid = c["passage_id"]
            p_text = passage_text_map.get(pid, "")
            # Find the sentence containing this candidate
            c_text = c["text"]
            # Fallback: if we can't find exact sentence, use the candidate itself
            parent_sentence = c_text
            
            # Simple sentence finder: split passage and find where the candidate lies
            for s in re.split(r'(?:\.|\?|!।|\n)+', p_text):
                if c_text in s:
                    parent_sentence = s.strip()
                    break
            c["parent_sentence"] = parent_sentence
            cand_sentences.append(parent_sentence)

        # Batch compute semantic similarity
        sim_map = self.compute_semantic_similarities(query, cand_sentences)
        
        scored_candidates = []
        for c in candidates:
            pid = c["passage_id"]
            c_text = c["text"]
            c_type = c["type"]
            parent_sent = c["parent_sentence"]
            
            # 1. Retrieval Score (0 to 1)
            ret_score = passage_score_map.get(pid, 0.0)
            
            # 2. Semantic Similarity (0 to 1)
            sem_sim = sim_map.get(parent_sent, 0.0)
            
            # 3. Lexical Overlap (Jaccard similarity between candidate/sentence and query)
            sent_tokens = set(self.tokenize(parent_sent))
            overlap_count = len(query_tokens & sent_tokens)
            union_count = len(query_tokens | sent_tokens)
            lexical_overlap = (overlap_count / union_count) if union_count > 0 else 0.0
            
            # 4. Query Type Match
            suitability = self.query_type_suitability.get(query_type, {})
            q_match = suitability.get(c_type, 0.0)
            
            # 5. Candidate Type prior match
            c_match = self.candidate_type_prior.get(c_type, 0.0)
            
            # 6. Sentence Position
            p_text = passage_text_map.get(pid, "")
            all_sents = [s.strip() for s in re.split(r'(?:\.|\?|!|।|\n)+', p_text) if s.strip()]
            try:
                sent_idx = next(idx for idx, s in enumerate(all_sents) if parent_sent in s or s in parent_sent)
                sent_pos = 1.0 - (sent_idx / len(all_sents)) if len(all_sents) > 0 else 0.5
            except StopIteration:
                sent_pos = 0.5
                
            # 7. Evidence Density
            density = overlap_count / len(query_tokens) if len(query_tokens) > 0 else 0.0
            
            # 8. Cross-Retriever Agreement
            agreement = 1.0 if pid in agreement_pids else 0.0
            
            # 9. Candidate Length Penalty (longer answers penalized slightly)
            words = self.tokenize(c_text)
            len_penalty = min(1.0, len(words) / 25.0)
            
            # Calculate final score
            final_score = (
                w["w1_retrieval"] * ret_score +
                w["w2_semantic"] * sem_sim +
                w["w3_lexical"] * lexical_overlap +
                w["w4_query_type"] * q_match +
                w["w5_candidate_type"] * c_match +
                w["w6_sentence_pos"] * sent_pos +
                w["w7_evidence_density"] * density +
                w["w8_agreement"] * agreement -
                w["w9_length_penalty"] * len_penalty
            )
            
            features = {
                "retrieval_score": ret_score,
                "semantic_similarity": sem_sim,
                "lexical_overlap": lexical_overlap,
                "query_type_match": q_match,
                "candidate_type_match": c_match,
                "sentence_position": sent_pos,
                "evidence_density": density,
                "cross_retriever_agreement": agreement,
                "length_penalty": len_penalty
            }
            
            scored_candidates.append({
                "candidate": c_text,
                "type": c_type,
                "passage_id": pid,
                "parent_sentence": parent_sent,
                "final_score": float(final_score),
                "features": features
            })
            
        # Sort candidates descending
        scored_candidates = sorted(scored_candidates, key=lambda x: x["final_score"], reverse=True)
        return scored_candidates

if __name__ == "__main__":
    ranker = CandidateRanker()
    cands = [
        {"text": "₹50,000", "type": "currency", "passage_id": "p1"},
        {"text": "15-08-2026", "type": "date", "passage_id": "p1"},
        {"text": "कंक्रीट स्तंभ विध्वंस की लागत", "type": "noun_phrase", "passage_id": "p1"}
    ]
    passages = [
        {"passage_id": "p1", "score": 0.85, "text": "14 x 20 x 10' कंक्रीट स्तंभ विध्वंस की लागत ₹50,000 है। यह कार्य 15-08-2026 को 5 घंटे में पूरा होगा."}
    ]
    hits = [{"passage_id": "p1", "score": 0.85}]
    res = ranker.score_candidates(
        query="विध्वंस की लागत क्या है",
        query_type="numeric/currency",
        candidates=cands,
        passages=passages,
        dense_hits=hits,
        bm25_hits=hits
    )
    for r in res:
        print(f"Cand: '{r['candidate']}' -> Score: {r['final_score']:.4f}")
