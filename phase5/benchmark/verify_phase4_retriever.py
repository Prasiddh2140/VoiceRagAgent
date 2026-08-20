import json
import sys
from pathlib import Path
import numpy as np
import torch
import faiss
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
PHASE4_DIR = BASE_DIR / "phase4"
CHECKPOINT_DIR = BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"
INDEX_FILE = PHASE4_DIR / "indexes" / "passage_flat.index"
IDS_FILE = PHASE4_DIR / "indexes" / "passage_ids.json"
BM25_INDEX_FILE = PHASE4_DIR / "indexes" / "bm25_index.pkl"
CORPUS_FILE = PHASE4_DIR / "data" / "production_corpus.jsonl"

print("=" * 90)
print("MSMARCO-XI PHASE 5A — VERIFY PHASE 4 RETRIEVAL INTEGRITY")
print("=" * 90)

# Check paths existence
required_paths = [CHECKPOINT_DIR, INDEX_FILE, IDS_FILE, BM25_INDEX_FILE, CORPUS_FILE]
for p in required_paths:
    if not p.exists():
        print(f"ERROR: Frozen retrieval artifact missing: {p}")
        sys.exit(1)
print("  Pass: All index and model directories exist.")

# 1. Load dense model
try:
    model = SentenceTransformer(str(CHECKPOINT_DIR), device="cpu")
    emb_dim = model.get_embedding_dimension()
    print(f"  Pass: Loaded SentenceTransformer. Embedding dimension: {emb_dim}")
    if emb_dim != 768:
        print(f"ERROR: Expected embedding dimension 768, got {emb_dim}")
        sys.exit(1)
except Exception as e:
    print(f"ERROR: Failed to load SentenceTransformer: {e}")
    sys.exit(1)

# 2. Load FAISS Index
try:
    index = faiss.read_index(str(INDEX_FILE))
    print(f"  Pass: Loaded FAISS index. Total vectors: {index.ntotal}")
except Exception as e:
    print(f"ERROR: Failed to load FAISS index: {e}")
    sys.exit(1)

# 3. Load BM25 Index & mappings
try:
    sys.path.append(str(BASE_DIR))
    from phase4.bm25_retriever import BM25Retriever
    from phase4.dense_retriever import DenseRetriever
    from phase4.hybrid_retriever import HybridRetriever
    
    bm25 = BM25Retriever(BM25_INDEX_FILE)
    print("  Pass: Loaded BM25 postings index.")
except Exception as e:
    print(f"ERROR: Failed to load BM25 index: {e}")
    sys.exit(1)

# 4. Load Hybrid Retriever
try:
    dense_ret = DenseRetriever(CHECKPOINT_DIR, INDEX_FILE, IDS_FILE, CORPUS_FILE, device="cpu")
    hybrid_ret = HybridRetriever(dense_ret, bm25)
    print("  Pass: Initialized HybridRetriever successfully.")
except Exception as e:
    print(f"ERROR: Failed to initialize hybrid retriever: {e}")
    sys.exit(1)

# 5. Verify deterministic retrieval results
print("Verifying deterministic retrieval on sample query...")
query = "৫ फुट ६ इंच सेमी"
hits, latencies = dense_ret.retrieve(query, "eng", top_k=3)
if not hits:
    print("ERROR: Retrieval returned empty results.")
    sys.exit(1)
    
expected_id = "1480_eng_p6"
actual_top_id = hits[0]["passage_id"]
print(f"  Top retrieved ID: {actual_top_id} (Expected: {expected_id})")

if actual_top_id != expected_id:
    print(f"ERROR: Retrieval results are not deterministic! Got {actual_top_id}, expected {expected_id}")
    sys.exit(1)
print("  Pass: Retrieval results are deterministic.")

print("\n" + "=" * 90)
print("PHASE 4 RETRIEVER FREEZE VALIDATION: PASSED")
print("=" * 90)
sys.exit(0)
