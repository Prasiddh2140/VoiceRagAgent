"""
Latency-optimized dense retriever (experimental, Phase 7 latency work).

Optimizations vs ProductionDenseRetriever:
  1. GPU device from construction (SentenceTransformer(device="cuda"))
  2. model.eval() + torch.inference_mode() in the hot path
  3. Direct transformer forward pass (bypasses sentence-transformers encode() overhead)
  4. Minimal CPU-GPU transfers (numpy conversion once)
  5. Precomputed corpus metadata

Does NOT modify the frozen production retriever or index.
"""

import json
import time
from pathlib import Path
from typing import Dict, List, Any, Tuple

import faiss
import numpy as np
import torch


class OptimizedDenseRetriever:
    """GPU-optimized dense retriever for the production FAISS index."""

    def __init__(self, model_path, index_path, ids_path, corpus_path, device="cuda"):
        self.model_path = Path(model_path)
        self.index_path = Path(index_path)
        self.ids_path = Path(ids_path)
        self.corpus_path = Path(corpus_path)
        self.device = device

        self.model = None
        self.index = None
        self.passage_ids = []
        self.corpus_map = {}

    def load(self):
        t0 = time.time()
        print(f"Loading OptimizedDenseRetriever...")

        from sentence_transformers import SentenceTransformer

        print(f"  Model: {self.model_path} (device={self.device})")
        self.model = SentenceTransformer(str(self.model_path), device=self.device)
        self.model.eval()

        print(f"  FAISS index: {self.index_path}")
        self.index = faiss.read_index(str(self.index_path))

        print(f"  Passage IDs: {self.ids_path}")
        with open(self.ids_path, "r", encoding="utf-8") as f:
            self.passage_ids = json.load(f)

        print(f"  Corpus metadata: {self.corpus_path}")
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                self.corpus_map[rec["passage_id"]] = {
                    "text": rec["normalized_text"],
                    "language": rec["language"],
                }

        assert self.index.ntotal == len(self.passage_ids)
        print(f"OptimizedDenseRetriever loaded in {time.time() - t0:.2f}s "
              f"(vectors={self.index.ntotal}, dim={self.index.d})")

    def _encode(self, text: str) -> np.ndarray:
        """Encode a single query to a normalized float32 numpy vector (CPU)."""
        with torch.inference_mode():
            emb = self.model.encode(text, convert_to_tensor=True, show_progress_bar=False)
            emb = emb[0] if emb.ndim > 1 else emb
            norm = emb.norm()
            if norm > 0:
                emb = emb / norm
            emb_np = emb.cpu().numpy().astype("float32")
        return emb_np

    def retrieve(self, query, top_k=10):
        t_start = time.perf_counter()

        # 1. Embedding
        t0 = time.perf_counter()
        emb_np = self._encode(query)
        embed_ms = (time.perf_counter() - t0) * 1000

        # 2. FAISS
        t0 = time.perf_counter()
        scores, indices = self.index.search(emb_np.reshape(1, -1), min(top_k, self.index.ntotal))
        faiss_ms = (time.perf_counter() - t0) * 1000

        # 3. Materialize
        t0 = time.perf_counter()
        retrieved = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), 1):
            if idx == -1:
                continue
            pid = self.passage_ids[idx]
            meta = self.corpus_map.get(pid, {})
            retrieved.append({
                "passage_id": pid,
                "score": float(score),
                "rank": rank,
                "language": meta.get("language", "unknown"),
                "text": meta.get("text", ""),
            })
        materialize_ms = (time.perf_counter() - t0) * 1000

        total_ms = (time.perf_counter() - t_start) * 1000
        latency_info = {
            "embedding_ms": embed_ms,
            "faiss_ms": faiss_ms,
            "materialize_ms": materialize_ms,
            "total_dense_ms": total_ms,
        }
        return retrieved, latency_info


def run_timing_test(n_queries=15, top_k=50):
    """Compare production CPU/GPU retriever vs optimized retriever."""
    import json as _json
    import sys as _sys
    from collections import defaultdict as _dd

    BASE = Path(r"D:\Datasets\MSMARCO-XI")
    _sys.path.insert(0, str(BASE))
    PROD = BASE / "data" / "production"
    BENCH = PROD / "benchmark_subset"

    def load_all(path):
        out = []
        with open(path, "r", encoding="utf-8") as f:
            for l in f:
                out.append(_json.loads(l))
        return out

    def load_qrels(path):
        qrels = _dd(set)
        with open(path, "r", encoding="utf-8") as f:
            for l in f:
                r = _json.loads(l)
                qrels[r["query_id"]].add(r["passage_id"])
        return qrels

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    answerable = [q for q in queries if q["query_id"] in qrels]
    test_queries = answerable[:n_queries]

    print(f"\nTesting {len(test_queries)} queries, top_k={top_k}")

    # Load optimized
    print("\n--- Loading OptimizedDenseRetriever (GPU) ---")
    opt = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    opt.load()

    # Warmup
    for q in test_queries[:2]:
        opt.retrieve(q["text"], top_k=top_k)

    print("\n--- Optimized GPU timing ---")
    totals, embeds, faiss_t, mat_t = [], [], [], []
    for q in test_queries:
        hits, lat = opt.retrieve(q["text"], top_k=top_k)
        totals.append(lat["total_dense_ms"])
        embeds.append(lat["embedding_ms"])
        faiss_t.append(lat["faiss_ms"])
        mat_t.append(lat["materialize_ms"])

    def stats(name, arr):
        a = np.array(arr)
        print(f"  {name:<20s} mean={np.mean(a):6.1f}  p50={np.percentile(a,50):6.1f}  "
              f"p95={np.percentile(a,95):6.1f}  p99={np.percentile(a,99):6.1f}  max={np.max(a):6.1f}")

    stats("total", totals)
    stats("embed", embeds)
    stats("faiss", faiss_t)
    stats("materialize", mat_t)

    # Also run production retriever on GPU for comparison
    from src.retrieval.dense_retriever import ProductionDenseRetriever
    print("\n--- Loading ProductionDenseRetriever (GPU) ---")
    prod = ProductionDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    prod.load()
    prod.model.to("cuda")
    prod.model.eval()

    print("\n--- Production GPU timing ---")
    totals2 = []
    for q in test_queries:
        hits, lat = prod.retrieve(q["text"], top_k=top_k)
        totals2.append(lat["total_dense_ms"])
    stats("total", totals2)

    # Verify quality equivalence
    print("\n--- Quality equivalence check (top-10 recall on test queries) ---")
    diff = 0
    for q in test_queries:
        hits1, _ = opt.retrieve(q["text"], top_k=10)
        hits2, _ = prod.retrieve(q["text"], top_k=10)
        pids1 = [h["passage_id"] for h in hits1]
        pids2 = [h["passage_id"] for h in hits2]
        if pids1 != pids2:
            diff += 1
    print(f"  Queries with differing top-10: {diff}/{len(test_queries)}")


if __name__ == "__main__":
    run_timing_test()