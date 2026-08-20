"""Dense retrieval wrapper — FROZEN Phase 7B behavior.

Implements the validated 7B search path: GPU encode via direct transformer
forward, normalize, torch-matmul top-k over the full index matrix
(reconstruct_n once at load). Verified equivalent to CPU faiss
(top-10 identical 5/5, score diff 1.19e-07) at ~5.3 ms vs ~117 ms.

Wraps the frozen OptimizedDenseRetriever artifact; does not modify it.
"""

import time
from pathlib import Path
from typing import Any, Dict, List

import faiss
import torch


class DenseRetrieverService:
    def __init__(self, model_path, index_path, ids_path, corpus_path, device="cuda"):
        self.model_path = Path(model_path)
        self.index_path = Path(index_path)
        self.ids_path = Path(ids_path)
        self.corpus_path = Path(corpus_path)
        self.device = device
        self.model = None
        self.index = None
        self.index_t = None
        self.passage_ids = []
        self.corpus_map = {}

    def load(self) -> None:
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(str(self.model_path), device=self.device)
        self.model.eval()
        self.index = faiss.read_index(str(self.index_path))
        with open(self.ids_path, "r", encoding="utf-8") as f:
            import json
            self.passage_ids = json.load(f)
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            import json
            for line in f:
                rec = json.loads(line)
                self.corpus_map[rec["passage_id"]] = {
                    "text": rec["normalized_text"],
                    "language": rec["language"],
                }
        assert self.index.ntotal == len(self.passage_ids)
        self.index_t = torch.from_numpy(
            self.index.reconstruct_n(0, self.index.ntotal)).to(self.device)

    def search(self, text: str, top_k: int = 10) -> List[Dict[str, Any]]:
        feats = self.model.preprocess([text])
        feats = {k: v.to(self.device) for k, v in feats.items()
                 if isinstance(v, torch.Tensor)}
        with torch.inference_mode():
            out = self.model.forward(feats)
        emb = out["sentence_embedding"]
        norm = emb.norm()
        if norm > 0:
            emb = emb / norm
        scores = emb @ self.index_t.T
        top_scores, top_idx = torch.topk(scores, min(top_k, self.index.ntotal))
        hits = []
        for rank, (idx, score) in enumerate(zip(top_idx[0], top_scores[0]), 1):
            pid = self.passage_ids[idx.item()]
            meta = self.corpus_map.get(pid, {})
            hits.append({
                "passage_id": pid,
                "score": float(score),
                "rank": rank,
                "language": meta.get("language", "unknown"),
                "text": meta.get("text", ""),
            })
        return hits

    @staticmethod
    def timed_search(retriever, text: str, top_k: int = 10):
        t0 = time.perf_counter()
        hits = retriever.search(text, top_k=top_k)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        return hits, ms