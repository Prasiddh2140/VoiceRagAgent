"""
Production Dense retriever for MSMARCO-XI.

Loads the aligned FAISS index from data/production/indexes/dense/.
Uses the fine-tuned multilingual model from data/models/multilingual_retriever/full_train.

This does NOT apply language filtering during search - it returns the top-K
from the full multilingual index, which is what we need for cross-language evaluation.
"""

import json
import time
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class ProductionDenseRetriever:
    """Dense retriever for the aligned production FAISS index."""

    def __init__(self, model_path, index_path, ids_path, corpus_path, device="cpu"):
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
        print(f"Loading DenseRetriever resources...")

        print(f"  Model: {self.model_path}")
        self.model = SentenceTransformer(str(self.model_path), device=self.device)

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

        assert self.index.ntotal == len(self.passage_ids), \
            f"FAISS ntotal={self.index.ntotal} != len(passage_ids)={len(self.passage_ids)}"

        print(f"DenseRetriever loaded in {time.time() - t0:.2f}s "
              f"(vectors={self.index.ntotal}, dim={self.index.d})")

    def retrieve(self, query, top_k=10):
        """
        Retrieve top-K passages from the full multilingual index.
        No language filtering - returns raw FAISS results.
        """
        t_emb_start = time.time()
        emb = self.model.encode(query, convert_to_numpy=True, show_progress_bar=False)
        norm = np.linalg.norm(emb)
        emb = emb / norm if norm > 0 else emb
        emb_query = emb.reshape(1, -1).astype("float32")
        emb_ms = (time.time() - t_emb_start) * 1000

        t_faiss_start = time.time()
        scores, indices = self.index.search(emb_query, min(top_k, self.index.ntotal))
        faiss_ms = (time.time() - t_faiss_start) * 1000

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

        total_ms = emb_ms + faiss_ms
        latency_info = {
            "embedding_ms": emb_ms,
            "faiss_ms": faiss_ms,
            "total_dense_ms": total_ms,
        }
        return retrieved, latency_info
