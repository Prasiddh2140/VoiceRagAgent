import json
import time
from pathlib import Path
import sys
import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

class DenseRetriever:
    def __init__(self, checkpoint_dir, index_file, ids_file, corpus_file, device="cpu"):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.index_file = Path(index_file)
        self.ids_file = Path(ids_file)
        self.corpus_file = Path(corpus_file)
        self.device = device
        
        self.model = None
        self.index = None
        self.passage_ids = []
        self.corpus_map = {}
        
        self.load_resources()

    def load_resources(self):
        t0 = time.time()
        print("Loading DenseRetriever resources...")
        
        # 1. Load Model
        print(f"  Loading model from {self.checkpoint_dir} on {self.device}...")
        self.model = SentenceTransformer(str(self.checkpoint_dir), device=self.device)
        
        # 2. Load FAISS index
        print(f"  Loading FAISS index from {self.index_file}...")
        self.index = faiss.read_index(str(self.index_file))
        
        # 3. Load Passage IDs list
        print(f"  Loading passage IDs from {self.ids_file}...")
        with open(self.ids_file, "r", encoding="utf-8") as f:
            self.passage_ids = json.load(f)
            
        # 4. Load Corpus metadata map (id -> text, lang)
        print(f"  Loading corpus metadata from {self.corpus_file}...")
        with open(self.corpus_file, "r", encoding="utf-8") as f:
            for line in f:
                data = json.loads(line)
                pid = data["passage_id"]
                self.corpus_map[pid] = {
                    "text": data["normalized_text"],
                    "language": data["language"]
                }
                
        print(f"DenseRetriever resources loaded in {time.time() - t0:.2f} seconds.")

    def retrieve(self, query, target_lang, top_k=10):
        t_total_start = time.time()
        
        # 1. Query embedding generation
        t_emb_start = time.time()
        emb = self.model.encode(query, convert_to_numpy=True, show_progress_bar=False)
        # Normalize
        norm = np.linalg.norm(emb)
        emb = emb / norm if norm > 0 else emb
        emb_query = np.expand_dims(emb.astype('float32'), axis=0)
        emb_latency_ms = (time.time() - t_emb_start) * 1000
        
        # 2. FAISS Exact Search
        # We retrieve a larger candidate pool to filter by language
        # 1000 is a safe pool size; search latency remains sub-millisecond
        t_faiss_start = time.time()
        top_k_search = min(1000, self.index.ntotal)
        scores, indices = self.index.search(emb_query, top_k_search)
        faiss_latency_ms = (time.time() - t_faiss_start) * 1000
        
        # 3. Language Filtering
        retrieved = []
        rank = 1
        for idx_in_search, doc_idx in enumerate(indices[0]):
            if doc_idx == -1:
                continue
            pid = self.passage_ids[doc_idx]
            metadata = self.corpus_map.get(pid)
            if not metadata:
                continue
                
            if metadata["language"] == target_lang:
                score = float(scores[0][idx_in_search])
                retrieved.append({
                    "passage_id": pid,
                    "score": score,
                    "rank": rank,
                    "language": metadata["language"],
                    "text": metadata["text"]
                })
                rank += 1
                if len(retrieved) == top_k:
                    break
                    
        total_latency_ms = (time.time() - t_total_start) * 1000
        
        # Return results along with latency statistics
        latency_info = {
            "embedding_ms": emb_latency_ms,
            "faiss_ms": faiss_latency_ms,
            "total_dense_ms": total_latency_ms
        }
        
        return retrieved, latency_info

if __name__ == "__main__":
    BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
    CHECKPOINT_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"
    INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "passage_flat.index"
    IDS_FILE = BASE_DIR / "phase4" / "indexes" / "passage_ids.json"
    CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"
    
    if not INDEX_FILE.exists() or not IDS_FILE.exists() or not CORPUS_FILE.exists():
        print("ERROR: Indexes or corpus not built yet. Run build_dense_index.py and build_faiss_index.py first.")
        sys.exit(1)
        
    retriever = DenseRetriever(CHECKPOINT_DIR, INDEX_FILE, IDS_FILE, CORPUS_FILE, device="cpu")
    results, latency = retriever.retrieve("৫ ফুট ৬ ইঞ্চি সেমি", "eng", top_k=5)
    print("\nTest Retrieval Results:")
    for r in results:
        print(f"Rank {r['rank']} | ID: {r['passage_id']} | Score: {r['score']:.4f} | Text: {r['text'][:60]}...")
    print(f"Latencies: {latency}")
