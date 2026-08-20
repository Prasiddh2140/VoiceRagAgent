import time
from typing import Dict, Any, List, Optional
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache

class RetrievalPipeline:
    def __init__(self, parallel_retriever: ParallelRetriever, context_builder: ContextBuilder, retrieval_cache: RetrievalCache, alpha: float = 0.5):
        self.parallel_retriever = parallel_retriever
        self.context_builder = context_builder
        self.retrieval_cache = retrieval_cache
        self.alpha = alpha

    def linear_fuse(self, dense_hits: List[Dict[str, Any]], bm25_hits: List[Dict[str, Any]], top_k: int = 20) -> List[Dict[str, Any]]:
        if not dense_hits and not bm25_hits:
            return []
            
        dense_scores = {h["passage_id"]: h["score"] for h in dense_hits}
        bm25_scores = {h["passage_id"]: h["score"] for h in bm25_hits}
        
        # Get details for candidates in the union
        doc_details = {}
        for h in dense_hits:
            doc_details[h["passage_id"]] = h
        for h in bm25_hits:
            doc_details[h["passage_id"]] = h
            
        # Min-Max Normalization helper
        def norm_scores(score_map):
            if not score_map:
                return {}
            vals = list(score_map.values())
            min_v = min(vals)
            max_v = max(vals)
            diff = max_v - min_v
            return {pid: ((v - min_v) / diff if diff > 1e-9 else 1.0) for pid, v in score_map.items()}
            
        norm_d = norm_scores(dense_scores)
        norm_b = norm_scores(bm25_scores)
        
        linear_scores = {}
        all_candidates = set(dense_scores.keys()) | set(bm25_scores.keys())
        
        for pid in all_candidates:
            d_val = norm_d.get(pid, 0.0)
            b_val = norm_b.get(pid, 0.0)
            linear_scores[pid] = self.alpha * d_val + (1.0 - self.alpha) * b_val
            
        sorted_candidates = sorted(linear_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        retrieved = []
        for rank, (pid, score) in enumerate(sorted_candidates, 1):
            detail = doc_details[pid]
            retrieved.append({
                "passage_id": pid,
                "score": score,
                "rank": rank,
                "language": detail["language"],
                "text": detail["text"]
            })
        return retrieved

    def retrieve_evidence(self, query: str, target_lang: str, use_cache: bool = True) -> Dict[str, Any]:
        t_start = time.time()
        
        # 1. Cache lookup
        if use_cache:
            cached_res = self.retrieval_cache.get(query, target_lang)
            if cached_res:
                total_latency = (time.time() - t_start) * 1000
                cached_res["retrieval_latency_ms"] = total_latency
                cached_res["cache_hit"] = True
                return cached_res

        # 2. Concurrency search
        dense_hits, bm25_hits, latencies = self.parallel_retriever.retrieve_parallel(query, target_lang, depth=100)
        
        # 3. Fusion
        t_fusion = time.time()
        fused_hits = self.linear_fuse(dense_hits, bm25_hits, top_k=20)
        fusion_ms = (time.time() - t_fusion) * 1000
        
        # 4. Context Builder
        t_ctx = time.time()
        ctx_result = self.context_builder.build_context(fused_hits, query)
        ctx_ms = (time.time() - t_ctx) * 1000
        
        total_latency = (time.time() - t_start) * 1000
        
        result = {
            "query": query,
            "target_language": target_lang,
            "passages": ctx_result["selected_passages"],
            "fused_passages": fused_hits,
            "context_text": ctx_result["context_text"],
            "retrieval_latency_ms": total_latency,
            "retrieval_complete": True,
            "cache_hit": False,
            "latencies_ms": {
                "dense_latency_ms": latencies["dense_time_ms"],
                "bm25_latency_ms": latencies["bm25_time_ms"],
                "parallel_retrieval_time_ms": latencies["parallel_retrieval_time_ms"],
                "embedding_ms": latencies["embedding_ms"],
                "faiss_ms": latencies["faiss_ms"],
                "fusion_latency_ms": fusion_ms,
                "context_latency_ms": ctx_ms
            },
            "stats": ctx_result["stats"]
        }
        
        # 5. Write to Cache
        if use_cache:
            self.retrieval_cache.set(query, target_lang, result)
            
        return result
