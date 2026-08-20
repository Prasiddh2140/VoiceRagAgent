import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"
CORPUS_FILE = INPUT_DIR / "corpus.jsonl"
QRELS_FILE = INPUT_DIR / "qrels.jsonl"

CHECKPOINT_PATH = BASE_DIR / "data" / "models" / "multilingual_retriever" / "full_train"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "finetuned_full" / "robustness_results.json"

print("=" * 90)
print("MSMARCO-XI STAGE 4 — RETRIEVER ROBUSTNESS EVALUATION")
print("=" * 90)

if not CHECKPOINT_PATH.exists():
    print(f"ERROR: Checkpoint not found at {CHECKPOINT_PATH}")
    sys.exit(1)

# Device detection
cuda_available = torch.cuda.is_available()
device = "cuda" if cuda_available else "cpu"
print(f"Device Selected  : {device}")

# Load datasets
print("Loading datasets...")
qrels_map = {}
with open(QRELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        qid = data["query_id"]
        pid = data["passage_id"]
        rel = data["relevance"]
        if rel == 1:
            if qid not in qrels_map:
                qrels_map[qid] = set()
            qrels_map[qid].add(pid)

queries_list = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries_list.append(json.loads(line))

corpus_list = []
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        corpus_list.append(json.loads(line))

query_langs = ["asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]
passage_langs = ["eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"]

# Grouping
queries_by_lang = {lang: [] for lang in query_langs}
query_ids_by_lang = {lang: [] for lang in query_langs}
for q in queries_list:
    lang = q["language"]
    if lang in queries_by_lang:
        queries_by_lang[lang].append(q["text"])
        query_ids_by_lang[lang].append(q["query_id"])

corpus_by_lang = {lang: [] for lang in passage_langs}
passage_ids_by_lang = {lang: [] for lang in passage_langs}
for c in corpus_list:
    lang = c["language"]
    if lang in corpus_by_lang:
        corpus_by_lang[lang].append(c["text"])
        passage_ids_by_lang[lang].append(c["passage_id"])

print(f"Loaded {sum(len(v) for v in queries_by_lang.values())} queries and {sum(len(v) for v in corpus_by_lang.values())} passages.")

# Load model & encode
start_time = time.time()
print(f"Loading SentenceTransformer model from {CHECKPOINT_PATH}...")
model = SentenceTransformer(str(CHECKPOINT_PATH), device=device)

print("Generating query embeddings...")
query_embeddings = {}
for lang in query_langs:
    embs = model.encode(queries_by_lang[lang], batch_size=128, show_progress_bar=False, convert_to_numpy=True)
    norm = np.linalg.norm(embs, axis=1, keepdims=True)
    query_embeddings[lang] = embs / np.where(norm > 0, norm, 1e-9)

print("Generating corpus embeddings...")
passage_embeddings = {}
for lang in passage_langs:
    embs = model.encode(corpus_by_lang[lang], batch_size=128, show_progress_bar=False, convert_to_numpy=True)
    norm = np.linalg.norm(embs, axis=1, keepdims=True)
    passage_embeddings[lang] = embs / np.where(norm > 0, norm, 1e-9)

encoding_time = time.time() - start_time
print(f"Encoding complete in {encoding_time:.2f} seconds.")

# Metric calculation helper
def compute_metrics_at_k(retrieved_ids, target_relevant):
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

# Evaluation Loop
retrieval_start = time.time()
results = []

for q_lang in query_langs:
    q_embs = query_embeddings[q_lang]
    q_ids = query_ids_by_lang[q_lang]
    q_tensor = torch.from_numpy(q_embs).to(device) if cuda_available else q_embs

    for p_lang in passage_langs:
        p_embs = passage_embeddings[p_lang]
        p_ids = passage_ids_by_lang[p_lang]

        if cuda_available:
            p_tensor = torch.from_numpy(p_embs).to(device)
            scores = torch.matmul(q_tensor, p_tensor.t()).cpu().numpy()
        else:
            scores = np.dot(q_tensor, p_embs.T)

        sums = {
            "Recall@1": 0.0, "Recall@5": 0.0, "Recall@10": 0.0, "Recall@20": 0.0,
            "MRR@10": 0.0, "nDCG@10": 0.0
        }
        evaluated_queries = 0

        for i in range(len(q_ids)):
            qid = q_ids[i]
            target_rel = qrels_map.get(qid, set())
            target_rel_in_lang = target_rel & set(p_ids)

            if len(target_rel_in_lang) == 0:
                continue

            evaluated_queries += 1
            scores_q = scores[i]
            
            # Optimized top-20 retrieve
            top_indices = np.argsort(scores_q)[::-1][:20]
            retrieved_pids = [p_ids[idx] for idx in top_indices]

            metrics = compute_metrics_at_k(retrieved_pids, target_rel_in_lang)
            if metrics:
                for k in sums:
                    sums[k] += metrics[k]

        avg_metrics = {}
        if evaluated_queries > 0:
            for k in sums:
                avg_metrics[k] = sums[k] / evaluated_queries
        else:
            avg_metrics = {k: 0.0 for k in sums}

        results.append({
            "query_language": q_lang,
            "passage_language": p_lang,
            "evaluated_queries": evaluated_queries,
            "metrics": avg_metrics
        })

retrieval_time = time.time() - retrieval_start
total_time = time.time() - start_time

gpu_memory_allocated = 0
if cuda_available:
    gpu_memory_allocated = torch.cuda.max_memory_allocated(device) / (1024 * 1024 * 1024)

# Calculate Aggregates
def compute_subset_means(pairs):
    subset_sums = {
        "Recall@1": 0.0, "Recall@5": 0.0, "Recall@10": 0.0, "Recall@20": 0.0,
        "MRR@10": 0.0, "nDCG@10": 0.0
    }
    for p in pairs:
        for k in subset_sums:
            subset_sums[k] += p["metrics"][k]
    return {k: subset_sums[k] / len(pairs) for k in subset_sums}

overall_means = compute_subset_means(results)
same_lang_pairs = [p for p in results if p["query_language"] == p["passage_language"]]
same_lang_means = compute_subset_means(same_lang_pairs)
cross_lang_pairs = [p for p in results if p["query_language"] != p["passage_language"]]
cross_lang_means = compute_subset_means(cross_lang_pairs)

manifest = {
    "retrieval_depth": 20,
    "number_of_language_pairs": len(results),
    "query_count": sum(len(ids) for ids in query_ids_by_lang.values()),
    "total_runtime_seconds": total_time,
    "retrieval_runtime_seconds": retrieval_time,
    "gpu_usage_gb": f"{gpu_memory_allocated:.2f} GB" if cuda_available else "N/A",
    "subset_aggregates": {
        "overall": overall_means,
        "same_language": same_lang_means,
        "cross_language": cross_lang_means
    },
    "pair_results": results
}

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"Saved robustness evaluation results to {OUTPUT_FILE}")
print(f"Overall aggregates: Recall@1={overall_means['Recall@1']:.4f}, Recall@5={overall_means['Recall@5']:.4f}, Recall@10={overall_means['Recall@10']:.4f}, Recall@20={overall_means['Recall@20']:.4f}")
print(f"Total Runtime: {total_time:.2f} seconds.")
print("\n" + "=" * 90)
print("MSMARCO-XI ROBUSTNESS EVALUATION COMPLETED")
print("=" * 90)
sys.exit(0)
