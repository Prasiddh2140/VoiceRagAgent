import time
from pathlib import Path
import sys

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

class HybridRetriever:
    def __init__(self, dense_retriever, bm25_retriever):
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever

    def retrieve_rrf(self, query, target_lang, top_k=10, k_rrf=60, depth=100):
        t_start = time.time()
        
        # 1. Retrieve candidates from both sources
        dense_hits, dense_latencies = self.dense_retriever.retrieve(query, target_lang, top_k=depth)
        bm25_hits = self.bm25_retriever.retrieve(query, target_lang, top_k=depth)
        
        t_fusion_start = time.time()
        
        # Maps for ranks
        dense_ranks = {h["passage_id"]: h["rank"] for h in dense_hits}
        bm25_ranks = {h["passage_id"]: h["rank"] for h in bm25_hits}
        
        # Get passage texts and metadata mapping for candidates in union
        doc_details = {}
        for h in dense_hits:
            doc_details[h["passage_id"]] = h
        for h in bm25_hits:
            doc_details[h["passage_id"]] = h
            
        # 2. Compute RRF Scores
        all_candidates = set(dense_ranks.keys()) | set(bm25_ranks.keys())
        rrf_scores = {}
        
        for pid in all_candidates:
            score = 0.0
            if pid in dense_ranks:
                score += 1.0 / (k_rrf + dense_ranks[pid])
            if pid in bm25_ranks:
                score += 1.0 / (k_rrf + bm25_ranks[pid])
            rrf_scores[pid] = score
            
        # 3. Sort candidates
        sorted_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        retrieved = []
        for rank, (pid, rrf_score) in enumerate(sorted_candidates, 1):
            detail = doc_details[pid]
            retrieved.append({
                "passage_id": pid,
                "score": rrf_score,
                "rank": rank,
                "language": detail["language"],
                "text": detail["text"],
                "source_ranks": {
                    "dense": dense_ranks.get(pid, None),
                    "bm25": bm25_ranks.get(pid, None)
                }
            })
            
        fusion_latency_ms = (time.time() - t_fusion_start) * 1000
        total_latency_ms = (time.time() - t_start) * 1000
        
        latency_info = {
            "embedding_ms": dense_latencies["embedding_ms"],
            "faiss_ms": dense_latencies["faiss_ms"],
            "dense_retrieval_ms": dense_latencies["total_dense_ms"],
            "fusion_ms": fusion_latency_ms,
            "total_hybrid_ms": total_latency_ms
        }
        
        return retrieved, latency_info

    def retrieve_linear(self, query, target_lang, top_k=10, alpha=0.5, depth=100):
        t_start = time.time()
        
        # 1. Retrieve candidates from both sources
        dense_hits, dense_latencies = self.dense_retriever.retrieve(query, target_lang, top_k=depth)
        bm25_hits = self.bm25_retriever.retrieve(query, target_lang, top_k=depth)
        
        t_fusion_start = time.time()
        
        # Maps for original scores
        dense_scores = {h["passage_id"]: h["score"] for h in dense_hits}
        bm25_scores = {h["passage_id"]: h["score"] for h in bm25_hits}
        
        # Get passage metadata mapping for candidates in union
        doc_details = {}
        for h in dense_hits:
            doc_details[h["passage_id"]] = h
        for h in bm25_hits:
            doc_details[h["passage_id"]] = h
            
        # Helper: Min-Max Normalizer
        def normalize_scores(score_map):
            if not score_map:
                return {}
            vals = list(score_map.values())
            min_val = min(vals)
            max_val = max(vals)
            diff = max_val - min_val
            
            norm_map = {}
            for pid, val in score_map.items():
                if diff > 1e-9:
                    norm_map[pid] = (val - min_val) / diff
                else:
                    norm_map[pid] = 1.0  # Or 0.0, fallback if all scores are identical
            return norm_map
            
        # 2. Normalize score spaces to [0, 1]
        norm_dense = normalize_scores(dense_scores)
        norm_bm25 = normalize_scores(bm25_scores)
        
        # 3. Compute Linear Fusion Score
        all_candidates = set(dense_scores.keys()) | set(bm25_scores.keys())
        linear_scores = {}
        
        for pid in all_candidates:
            d_score = norm_dense.get(pid, 0.0)
            b_score = norm_bm25.get(pid, 0.0)
            linear_scores[pid] = alpha * d_score + (1.0 - alpha) * b_score
            
        # 4. Sort candidates
        sorted_candidates = sorted(linear_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        retrieved = []
        for rank, (pid, score) in enumerate(sorted_candidates, 1):
            detail = doc_details[pid]
            retrieved.append({
                "passage_id": pid,
                "score": score,
                "rank": rank,
                "language": detail["language"],
                "text": detail["text"],
                "source_scores": {
                    "dense": dense_scores.get(pid, None),
                    "bm25": bm25_scores.get(pid, None)
                }
            })
            
        fusion_latency_ms = (time.time() - t_fusion_start) * 1000
        total_latency_ms = (time.time() - t_start) * 1000
        
        latency_info = {
            "embedding_ms": dense_latencies["embedding_ms"],
            "faiss_ms": dense_latencies["faiss_ms"],
            "dense_retrieval_ms": dense_latencies["total_dense_ms"],
            "fusion_ms": fusion_latency_ms,
            "total_hybrid_ms": total_latency_ms
        }
        
        return retrieved, latency_info

if __name__ == "__main__":
    # Test block
    print("HybridRetriever loaded successfully.")
