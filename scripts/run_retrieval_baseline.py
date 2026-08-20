import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys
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
MANIFEST_FILE = INPUT_DIR / "manifest.json"

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MODEL_SAFE_NAME = "paraphrase-multilingual-mpnet-base-v2"

# ============================================================
# MAIN ARGUMENT PARSING
# ============================================================

parser = argparse.ArgumentParser(description="Multilingual Dense Retrieval Baseline")
parser.add_argument("--smoke-test", action="store_true", help="Run a quick smoke test")
parser.add_argument("--batch-size", type=int, default=128, help="Batch size for embedding generation")
args = parser.parse_args()

print("=" * 90)
print("MSMARCO-XI DENSE MULTILINGUAL RETRIEVAL BASELINE")
print("=" * 90)
print(f"Smoke Test Mode : {args.smoke_test}")
print(f"Batch Size      : {args.batch_size}")

# ============================================================
# DEVICE DETECTION
# ============================================================

print("\n--- DEVICE DETECTION ---")
cuda_available = torch.cuda.is_available()
print(f"CUDA Available: {cuda_available}")

if cuda_available:
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    total_mem_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    print(f"GPU Name      : {gpu_name}")
    print(f"Total VRAM    : {total_mem_gb:.2f} GB")
    print(f"Selected      : {device}")
else:
    device = "cpu"
    print("GPU NOT Available. Falling back to CPU.")
    print(f"Selected      : {device}")

# ============================================================
# LOAD DATASETS
# ============================================================

print("\nLoading datasets...")
if not QUERIES_FILE.exists() or not CORPUS_FILE.exists() or not QRELS_FILE.exists():
    print("ERROR: Missing one or more input retrieval files.")
    sys.exit(1)

# Read Qrels
print("Loading QRELs...")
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

# Load queries and corpus depending on mode
if args.smoke_test:
    # Smoke test: 20 canonical queries, 2 query languages, 3 passage languages
    SMOKE_CANONICAL_COUNT = 20
    SMOKE_QUERY_LANGS = ["asm", "ben"]
    SMOKE_PASSAGE_LANGS = ["eng", "asm", "ben"]

    # Let's read the manifest to get the canonical query order, or just collect from first records
    # We will load queries and keep the first 20 canonical query IDs we encounter
    temp_queries = []
    canonical_set = []
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            q = json.loads(line)
            temp_queries.append(q)
            cid = q["canonical_query_id"]
            if cid not in canonical_set:
                canonical_set.append(cid)
            
    smoke_canonical_ids = set(canonical_set[:SMOKE_CANONICAL_COUNT])
    print(f"Smoke Test: Using {len(smoke_canonical_ids)} canonical IDs: {sorted(list(smoke_canonical_ids))}")

    queries_list = [
        q for q in temp_queries 
        if q["canonical_query_id"] in smoke_canonical_ids and q["language"] in SMOKE_QUERY_LANGS
    ]

    corpus_list = []
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            c = json.loads(line)
            if c["canonical_query_id"] in smoke_canonical_ids and c["language"] in SMOKE_PASSAGE_LANGS:
                corpus_list.append(c)

    query_langs = SMOKE_QUERY_LANGS
    passage_langs = SMOKE_PASSAGE_LANGS
    results_dir = INPUT_DIR / "results" / "smoke_test"
    embed_suffix = "_smoke"
else:
    # Full experiment
    queries_list = []
    with open(QUERIES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            queries_list.append(json.loads(line))

    corpus_list = []
    with open(CORPUS_FILE, "r", encoding="utf-8") as f:
        for line in f:
            corpus_list.append(json.loads(line))

    query_langs = [
        "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
    ]
    passage_langs = [
        "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
    ]
    results_dir = INPUT_DIR / "results"
    embed_suffix = ""

# Organize queries and corpus by language
queries_by_lang = {lang: [] for lang in query_langs}
query_ids_by_lang = {lang: [] for lang in query_langs}

for q in queries_list:
    lang = q["language"]
    if lang in queries_by_lang:
        queries_by_lang[lang].append(q["text"])
        query_ids_by_lang[lang].append(q["query_id"])

corpus_by_lang = {lang: [] for lang in passage_langs}
passage_ids_by_lang = {lang: [] for lang in passage_langs}
passage_texts_by_lang = {lang: [] for lang in passage_langs}

for c in corpus_list:
    lang = c["language"]
    if lang in corpus_by_lang:
        corpus_by_lang[lang].append(c["text"])
        passage_ids_by_lang[lang].append(c["passage_id"])
        passage_texts_by_lang[lang].append(c["text"])

results_dir.mkdir(parents=True, exist_ok=True)
embed_cache_dir = INPUT_DIR / "embeddings" / MODEL_SAFE_NAME
embed_cache_dir.mkdir(parents=True, exist_ok=True)

print(f"Loaded {sum(len(v) for v in queries_by_lang.values())} queries across {len(query_langs)} languages.")
print(f"Loaded {sum(len(v) for v in corpus_by_lang.values())} corpus passages across {len(passage_langs)} languages.")

# ============================================================
# LOAD EMBEDDING MODEL
# ============================================================

print(f"\nLoading sentence-transformer: {MODEL_NAME} on device: {device}...")
model = SentenceTransformer(MODEL_NAME, device=device)

# ============================================================
# EMBEDDINGS GENERATION / CACHING
# ============================================================

print("\n--- GENERATING EMBEDDINGS ---")
query_embeddings = {}
passage_embeddings = {}

# Embed queries
for lang in query_langs:
    cache_path = embed_cache_dir / f"query_{lang}{embed_suffix}.npy"
    if cache_path.exists():
        print(f"Loading query embeddings for {lang} from cache...")
        query_embeddings[lang] = np.load(cache_path)
    else:
        print(f"Encoding queries for {lang} ({len(queries_by_lang[lang])} records)...")
        embs = model.encode(
            queries_by_lang[lang],
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        # Normalize
        norm = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.where(norm > 0, norm, 1e-9)
        np.save(cache_path, embs)
        query_embeddings[lang] = embs

# Embed corpus passages
for lang in passage_langs:
    cache_path = embed_cache_dir / f"corpus_{lang}{embed_suffix}.npy"
    if cache_path.exists():
        print(f"Loading corpus embeddings for {lang} from cache...")
        passage_embeddings[lang] = np.load(cache_path)
    else:
        print(f"Encoding corpus for {lang} ({len(corpus_by_lang[lang])} records)...")
        embs = model.encode(
            corpus_by_lang[lang],
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        # Normalize
        norm = np.linalg.norm(embs, axis=1, keepdims=True)
        embs = embs / np.where(norm > 0, norm, 1e-9)
        np.save(cache_path, embs)
        passage_embeddings[lang] = embs

# ============================================================
# METRICS COMPUTATION HELPER
# ============================================================


def compute_metrics(retrieved_ids, target_relevant):
    total_rel = len(target_relevant)
    if total_rel == 0:
        return None  # Skip from stats computation

    recall_1 = sum(1 for p in retrieved_ids[:1] if p in target_relevant) / total_rel
    recall_5 = sum(1 for p in retrieved_ids[:5] if p in target_relevant) / total_rel
    recall_10 = sum(1 for p in retrieved_ids[:10] if p in target_relevant) / total_rel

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
        "recall@1": recall_1,
        "recall@5": recall_5,
        "recall@10": recall_10,
        "mrr@10": mrr_10,
        "ndcg@10": ndcg_10,
    }


# ============================================================
# EVALUATION LOOP
# ============================================================

print("\n--- RUNNING BASELINE RETRIEVAL ---")
results = []
diagnostic_examples = []
diagnostic_counts = {
    ("hin", "hin"): 0,
    ("hin", "eng"): 0,
    ("hin", "ben"): 0,
}
diagnostic_other = 0

for q_lang in query_langs:
    q_embs = query_embeddings[q_lang]
    q_ids = query_ids_by_lang[q_lang]
    q_texts = queries_by_lang[q_lang]

    # Convert to PyTorch tensor for GPU matrix multiplication if CUDA is available
    if cuda_available:
        q_tensor = torch.from_numpy(q_embs).to(device)
    else:
        q_tensor = q_embs

    for p_lang in passage_langs:
        p_embs = passage_embeddings[p_lang]
        p_ids = passage_ids_by_lang[p_lang]
        p_texts = passage_texts_by_lang[p_lang]

        if cuda_available:
            p_tensor = torch.from_numpy(p_embs).to(device)
            # Scores shape: Q x P
            scores = torch.matmul(q_tensor, p_tensor.t()).cpu().numpy()
        else:
            scores = np.dot(q_tensor, p_tensor.T)

        # Loop through queries and compute metrics
        recall1_sum = 0
        recall5_sum = 0
        recall10_sum = 0
        mrr10_sum = 0
        ndcg10_sum = 0
        
        evaluated_queries = 0
        skipped_queries = 0

        for i in range(len(q_ids)):
            qid = q_ids[i]
            target_rel = qrels_map.get(qid, set())
            
            # Restrict target_rel to current passage language set
            target_rel_in_lang = target_rel & set(p_ids)

            if len(target_rel_in_lang) == 0:
                skipped_queries += 1
                continue

            evaluated_queries += 1

            # Retrieve top 10
            scores_q = scores[i]
            top_indices = np.argsort(scores_q)[::-1][:10]
            retrieved_pids = [p_ids[idx] for idx in top_indices]

            metrics = compute_metrics(retrieved_pids, target_rel_in_lang)
            if metrics:
                recall1_sum += metrics["recall@1"]
                recall5_sum += metrics["recall@5"]
                recall10_sum += metrics["recall@10"]
                mrr10_sum += metrics["mrr@10"]
                ndcg10_sum += metrics["ndcg@10"]

            # Save diagnostics
            pair = (q_lang, p_lang)
            is_candidate_diag = False
            if pair in diagnostic_counts and diagnostic_counts[pair] < 2:
                diagnostic_counts[pair] += 1
                is_candidate_diag = True
            elif q_lang != p_lang and diagnostic_other < 4:
                # Store cross-lingual diagnostic examples
                diagnostic_other += 1
                is_candidate_diag = True

            if is_candidate_diag:
                diagnostic_examples.append({
                    "query_id": qid,
                    "query_language": q_lang,
                    "query_text": q_texts[i],
                    "target_passage_language": p_lang,
                    "retrieved_passage_ids": retrieved_pids,
                    "retrieved_texts": [p_texts[idx] for idx in top_indices],
                    "relevance_labels": [int(pid in target_rel_in_lang) for pid in retrieved_pids],
                    "scores": [float(scores_q[idx]) for idx in top_indices],
                    "ranks": list(range(1, 11))
                })

        # Calculate averages
        if evaluated_queries > 0:
            avg_recall1 = recall1_sum / evaluated_queries
            avg_recall5 = recall5_sum / evaluated_queries
            avg_recall10 = recall10_sum / evaluated_queries
            avg_mrr10 = mrr10_sum / evaluated_queries
            avg_ndcg10 = ndcg10_sum / evaluated_queries
        else:
            avg_recall1 = avg_recall5 = avg_recall10 = avg_mrr10 = avg_ndcg10 = 0.0

        results.append({
            "query_language": q_lang,
            "passage_language": p_lang,
            "evaluated_queries": evaluated_queries,
            "skipped_queries": skipped_queries,
            "Recall@1": avg_recall1,
            "Recall@5": avg_recall5,
            "Recall@10": avg_recall10,
            "MRR@10": avg_mrr10,
            "nDCG@10": avg_ndcg10
        })

print(f"Evaluated all {len(results)} query-passage language pairs.")

# ============================================================
# SAVE RESULTS
# ============================================================

# JSON
results_json_path = results_dir / "dense_results.json"
print(f"Saving JSON results to {results_json_path}...")
with open(results_json_path, "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)

# CSV
results_csv_path = results_dir / "dense_results.csv"
print(f"Saving CSV results to {results_csv_path}...")
with open(results_csv_path, "w", encoding="utf-8") as f:
    f.write("query_language,passage_language,evaluated_queries,skipped_queries,Recall@1,Recall@5,Recall@10,MRR@10,nDCG@10\n")
    for r in results:
        line = (
            f"{r['query_language']},{r['passage_language']},{r['evaluated_queries']},"
            f"{r['skipped_queries']},{r['Recall@1']:.6f},{r['Recall@5']:.6f},"
            f"{r['Recall@10']:.6f},{r['MRR@10']:.6f},{r['nDCG@10']:.6f}\n"
        )
        f.write(line)

# Diagnostic Examples
examples_path = results_dir / "examples.jsonl"
print(f"Saving diagnostic examples to {examples_path}...")
with open(examples_path, "w", encoding="utf-8") as f:
    for ex in diagnostic_examples:
        f.write(json.dumps(ex, ensure_ascii=False) + "\n")

# Matrices (only for full run, not smoke-test)
if not args.smoke_test:
    metrics_to_matrix = ["Recall@10", "MRR@10", "nDCG@10"]
    for m in metrics_to_matrix:
        matrix_path = results_dir / f"retrieval_matrix_{m.lower().replace('@', '')}.csv"
        print(f"Generating matrix for {m} at {matrix_path}...")
        
        # Build matrix
        matrix = {ql: {pl: 0.0 for pl in passage_langs} for ql in query_langs}
        for r in results:
            matrix[r["query_language"]][r["passage_language"]] = r[m]

        with open(matrix_path, "w", encoding="utf-8") as f:
            f.write("query_lang," + ",".join(passage_langs) + "\n")
            for ql in query_langs:
                row_vals = [f"{matrix[ql][pl]:.6f}" for pl in passage_langs]
                f.write(f"{ql}," + ",".join(row_vals) + "\n")

print("\n" + "=" * 90)
print("DENSE RETRIEVAL RUN COMPLETED")
print("=" * 90)
print(f"Results directory: {results_dir}")
print("=" * 90)
