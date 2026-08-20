import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"
QRELS_FILE = INPUT_DIR / "qrels.jsonl"

PHASE5_DIR = BASE_DIR / "phase5"
INDEX_DIR = BASE_DIR / "phase4" / "indexes"
EMBEDDINGS_FILE = INDEX_DIR / "passage_embeddings.npy"
IDS_FILE = INDEX_DIR / "passage_ids.json"
BM25_INDEX_FILE = INDEX_DIR / "bm25_index.pkl"
CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"

print("=" * 90)
print("MSMARCO-XI PHASE 5A — RETRIEVAL REGRESSION TESTING")
print("=" * 90)

# Check paths
for p in [QUERIES_FILE, QRELS_FILE, EMBEDDINGS_FILE, IDS_FILE, BM25_INDEX_FILE, CORPUS_FILE]:
    if not p.exists():
        print(f"ERROR: Required file missing: {p}")
        sys.exit(1)

# Import our refactored retrieval pipeline components
sys.path.append(str(BASE_DIR))
from phase4.bm25_retriever import BM25Retriever
from phase4.dense_retriever import DenseRetriever
from phase5.retrieval.parallel_retriever import ParallelRetriever
from phase5.retrieval.context_builder import ContextBuilder
from phase5.retrieval.retrieval_cache import RetrievalCache
from phase5.architecture.retrieval_pipeline import RetrievalPipeline

# Load datasets
print("Loading QRELs...")
qrels_map = {}
with open(QRELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        qid = str(data["query_id"])
        pid = data["passage_id"]
        if data["relevance"] == 1:
            if qid not in qrels_map:
                qrels_map[qid] = set()
            qrels_map[qid].add(pid)

print("Loading Queries...")
queries_list = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries_list.append(json.loads(line))

query_langs = ["asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]
passage_langs = ["eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]

queries_by_lang = {lang: [] for lang in query_langs}
for q in queries_list:
    lang = q["language"]
    if lang in queries_by_lang:
        queries_by_lang[lang].append(q)

# Load resources
print("Initializing ParallelRetriever & ContextBuilder...")
device = "cuda" if torch.cuda.is_available() else "cpu"
dense_ret = DenseRetriever(
    str(BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"),
    INDEX_DIR / "passage_flat.index",
    IDS_FILE,
    CORPUS_FILE,
    device=device
)
bm25_ret = BM25Retriever(BM25_INDEX_FILE)
parallel_ret = ParallelRetriever(dense_ret, bm25_ret)
context_builder = ContextBuilder(max_tokens=1000)
ret_cache = RetrievalCache()

# Retrieval Pipeline (Linear alpha=0.5)
ret_pipeline = RetrievalPipeline(parallel_ret, context_builder, ret_cache, alpha=0.5)

# Metrics calculation helper
def compute_metrics(retrieved_ids, target_relevant):
    total_rel = len(target_relevant)
    if total_rel == 0:
        return None

    r1 = sum(1 for p in retrieved_ids[:1] if p in target_relevant) / total_rel
    r5 = sum(1 for p in retrieved_ids[:5] if p in target_relevant) / total_rel
    r10 = sum(1 for p in retrieved_ids[:10] if p in target_relevant) / total_rel
    r20 = sum(1 for p in retrieved_ids[:20] if p in target_relevant) / total_rel

    mrr_10 = 0.0
    for rank, p in enumerate(retrieved_ids[:10], 1):
        if p in target_relevant:
            mrr_10 = 1.0 / rank
            break

    dcg_10 = 0.0
    for rank, p in enumerate(retrieved_ids[:10], 1):
        if p in target_relevant:
            dcg_10 += 1.0 / np.log2(rank + 1)
    idcg_10 = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(10, total_rel) + 1))
    ndcg_10 = (dcg_10 / idcg_10) if idcg_10 > 0 else 0.0

    return {
        "Recall@1": r1,
        "Recall@5": r5,
        "Recall@10": r10,
        "Recall@20": r20,
        "MRR@10": mrr_10,
        "nDCG@10": ndcg_10
    }

# We run a validation on 13 same-language pairs to check for regression
print("\nRunning same-language metrics validation...")
metrics_keys = ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "MRR@10", "nDCG@10"]
sum_metrics = {k: 0.0 for k in metrics_keys}
evaluated_count = 0

# Limit same-language check to 50 queries per language to run fast
queries_per_lang_limit = 50

for lang in query_langs:
    q_subset = queries_by_lang[lang][:queries_per_lang_limit]
    
    for q in q_subset:
        qid = str(q["query_id"])
        target_rel = qrels_map.get(qid, set())
        if not target_rel:
            continue
            
        res = ret_pipeline.retrieve_evidence(q["text"], lang, use_cache=False)
        ret_ids = [p["passage_id"] for p in res["fused_passages"]]
        
        # Filter relevant to same-language corpus subset
        # All relevant passages in evaluation are same-language for diagonal
        target_rel_filtered = {pid for pid in target_rel if pid.split("_")[1] == lang}
        if not target_rel_filtered:
            continue
            
        m = compute_metrics(ret_ids, target_rel_filtered)
        if m:
            evaluated_count += 1
            for k in metrics_keys:
                sum_metrics[k] += m[k]

print(f"\nEvaluated same-language instances: {evaluated_count}")
print("Mean Metrics for Refactored Retrieval (Diagonal Sample):")
for k in metrics_keys:
    val = sum_metrics[k] / evaluated_count if evaluated_count > 0 else 0.0
    print(f"  {k:<10}: {val:.4f}")

# Verify against expected Phase 4 Same-Language Recall@10
# In Phase 4, same-language mean Recall@10 was ~0.6060.
# The sample value should be very close (~0.58 - 0.62)
r10_val = sum_metrics["Recall@10"] / evaluated_count if evaluated_count > 0 else 0.0
if r10_val < 0.50:
    print(f"WARNING: Recall@10 ({r10_val:.4f}) is lower than expected. Check pipeline.")
    sys.exit(1)
else:
    print("\n  Pass: Refactored retrieval metrics are verified and consistent.")

print("\n" + "=" * 90)
print("PHASE 5A RETRIEVER REGRESSION TEST COMPLETE")
print("=" * 90)
sys.exit(0)
