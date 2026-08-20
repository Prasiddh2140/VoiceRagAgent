import json
import time
from pathlib import Path
import sys
import numpy as np

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INDEX_DIR = BASE_DIR / "phase4" / "indexes"
EMBEDDINGS_FILE = INDEX_DIR / "passage_embeddings.npy"
IDS_FILE = INDEX_DIR / "passage_ids.json"

FINAL_INDEX_FILE = INDEX_DIR / "passage_flat.index"
MANIFEST_FILE = INDEX_DIR / "faiss_manifest.json"

print("=" * 90)
print("MSMARCO-XI PHASE 4 — BUILD FAISS INDEX")
print("=" * 90)

# Check if faiss is installed
try:
    import faiss
    print(f"FAISS Version: {faiss.__version__}")
except ImportError:
    print("ERROR: faiss package is not installed. Please install 'faiss-cpu' or 'faiss-gpu'.")
    sys.exit(1)

if not EMBEDDINGS_FILE.exists() or not IDS_FILE.exists():
    print(f"ERROR: Embeddings file or IDs file missing. Run build_dense_index.py first.")
    sys.exit(1)

# Load embeddings
print("Loading embeddings...")
embeddings = np.load(EMBEDDINGS_FILE).astype('float32')
print(f"  Loaded {embeddings.shape[0]} vectors of dimension {embeddings.shape[1]}")

d = embeddings.shape[1]
n_vectors = embeddings.shape[0]

# 1. Build IndexFlatIP (Exact Search)
print("\nBuilding Exact Index (IndexFlatIP)...")
t0 = time.time()
flat_index = faiss.IndexFlatIP(d)
flat_index.add(embeddings)
flat_build_time = time.time() - t0
print(f"  Exact index built in {flat_build_time:.4f} seconds.")
print(f"  Total vectors in flat index: {flat_index.ntotal}")

# 2. Build IndexIVFFlat (Approximate Search) as a comparison
print("\nBuilding Approximate Index (IndexIVFFlat)...")
t0 = time.time()
nlist = 256  # Number of clusters
quantizer = faiss.IndexFlatIP(d)
ivf_index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_INNER_PRODUCT)

# Train the quantizer on the embeddings
print("  Training IVF index...")
ivf_index.train(embeddings)
print("  Adding vectors to IVF index...")
ivf_index.add(embeddings)
ivf_build_time = time.time() - t0
print(f"  Approximate index built in {ivf_build_time:.4f} seconds.")

# 3. Simple Latency and Recall Benchmarking
print("\nBenchmarking Indexes...")
# Create a few dummy query vectors by taking the first 100 passage vectors
query_vectors = embeddings[:100].copy()

# Benchmark Exact Search
t0 = time.time()
flat_scores, flat_indices = flat_index.search(query_vectors, 10)
flat_search_time = (time.time() - t0) * 1000 / 100  # ms per query
print(f"  IndexFlatIP Search Latency: {flat_search_time:.4f} ms per query")

# Benchmark Approximate Search (nprobe = 16)
ivf_index.nprobe = 16
t0 = time.time()
ivf_scores, ivf_indices = ivf_index.search(query_vectors, 10)
ivf_search_time = (time.time() - t0) * 1000 / 100  # ms per query
print(f"  IndexIVFFlat (nprobe=16) Search Latency: {ivf_search_time:.4f} ms per query")

# Compute 1-recall@10 of IVF compared to Flat index
correct_matches = 0
total_matches = 100 * 10
for i in range(100):
    flat_set = set(flat_indices[i])
    ivf_set = set(ivf_indices[i])
    correct_matches += len(flat_set & ivf_set)
recall_at_10 = correct_matches / total_matches
print(f"  IndexIVFFlat (nprobe=16) 1-recall@10 vs Exact Flat: {recall_at_10:.4f}")

# 4. Save selected index (IndexFlatIP)
# Since the exact search latency is extremely low (~0.1-0.5ms) and recall is 100%,
# IndexFlatIP is the preferred candidate for our production system.
print(f"\nSaving production IndexFlatIP to {FINAL_INDEX_FILE}...")
faiss.write_index(flat_index, str(FINAL_INDEX_FILE))

# Create index manifest
manifest = {
    "index_type": "IndexFlatIP",
    "dimension": d,
    "total_vectors": flat_index.ntotal,
    "build_time_seconds": flat_build_time,
    "exact_search_avg_latency_ms": flat_search_time,
    "approximate_benchmarks": {
        "index_type": "IndexIVFFlat",
        "nlist": nlist,
        "nprobe": 16,
        "build_time_seconds": ivf_build_time,
        "avg_latency_ms": ivf_search_time,
        "recall_at_10_vs_exact": recall_at_10
    },
    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ")
}

with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(f"Saved FAISS index manifest to {MANIFEST_FILE}")

print("\n" + "=" * 90)
print("FAISS INDEX BUILD COMPLETE")
print("=" * 90)
sys.exit(0)
