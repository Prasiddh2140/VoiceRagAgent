"""
Production Hybrid retriever for MSMARCO-XI.

Combines Production BM25 + Production Dense retrieval via RRF fusion.
Uses k=60 (standard RRF constant) and depth=100 (retrieval depth per source).

Rank convention: 1-based ranks from each source.
RRF formula: score(d) = sum of 1/(k + rank_source(d)) for each source.
"""

import time


class ProductionHybridRetriever:
    """Hybrid retriever combining BM25 + Dense via RRF."""

    def __init__(self, bm25_retriever, dense_retriever):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever

    def retrieve(self, query, target_lang, top_k=10, k_rrf=60, depth=100):
        """
        Run BM25 + Dense retrieval, fuse with RRF, return top-K.

        BM25 is language-filtered (retrieves in target_lang).
        Dense is NOT language-filtered (retrieves from full multilingual index).
        This is the correct design: BM25 provides same-language lexical matches,
        Dense provides cross-language semantic matches.
        """
        t_start = time.time()

        bm25_hits = self.bm25.retrieve(query, target_lang, top_k=depth)
        dense_hits, dense_latencies = self.dense.retrieve(query, top_k=depth)

        t_fusion_start = time.time()

        bm25_ranks = {h["passage_id"]: h["rank"] for h in bm25_hits}
        dense_ranks = {h["passage_id"]: h["rank"] for h in dense_hits}

        doc_details = {}
        for h in bm25_hits:
            doc_details[h["passage_id"]] = h
        for h in dense_hits:
            if h["passage_id"] not in doc_details:
                doc_details[h["passage_id"]] = h

        all_candidates = set(bm25_ranks.keys()) | set(dense_ranks.keys())
        rrf_scores = {}
        for pid in all_candidates:
            score = 0.0
            if pid in bm25_ranks:
                score += 1.0 / (k_rrf + bm25_ranks[pid])
            if pid in dense_ranks:
                score += 1.0 / (k_rrf + dense_ranks[pid])
            rrf_scores[pid] = score

        sorted_candidates = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        retrieved = []
        for rank, (pid, rrf_score) in enumerate(sorted_candidates, 1):
            detail = doc_details[pid]
            retrieved.append({
                "passage_id": pid,
                "score": rrf_score,
                "rank": rank,
                "language": detail.get("language", "unknown"),
                "text": detail.get("text", ""),
                "source_ranks": {
                    "dense": dense_ranks.get(pid),
                    "bm25": bm25_ranks.get(pid),
                },
            })

        fusion_ms = (time.time() - t_fusion_start) * 1000
        total_ms = (time.time() - t_start) * 1000

        latency_info = {
            "bm25_ms": total_ms - fusion_ms - dense_latencies["total_dense_ms"],
            "embedding_ms": dense_latencies["embedding_ms"],
            "faiss_ms": dense_latencies["faiss_ms"],
            "dense_retrieval_ms": dense_latencies["total_dense_ms"],
            "fusion_ms": fusion_ms,
            "total_hybrid_ms": total_ms,
            "bm25_candidates": len(bm25_hits),
            "dense_candidates": len(dense_hits),
            "total_unique_candidates": len(all_candidates),
            "overlap": len(set(bm25_ranks.keys()) & set(dense_ranks.keys())),
        }
        return retrieved, latency_info
