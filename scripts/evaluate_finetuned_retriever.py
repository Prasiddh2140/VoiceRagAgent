import argparse
import json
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

# ============================================================
# MAIN ARGUMENT PARSING
# ============================================================

parser = argparse.ArgumentParser(description="Evaluate Fine-Tuned Multilingual Retriever")
parser.add_argument("--smoke-test", action="store_true", help="Run a quick validation subset evaluation")
parser.add_argument("--checkpoint-path", type=str, default="data/models/multilingual_retriever/smoke_test", help="Path to model checkpoint")
parser.add_argument("--batch-size", type=int, default=128, help="Batch size for embedding generation")
args = parser.parse_args()

CHECKPOINT_PATH = BASE_DIR / args.checkpoint_path
if args.smoke_test:
    OUTPUT_FILE = BASE_DIR / "data" / "models" / "multilingual_retriever" / "smoke_test_results.json"
else:
    OUTPUT_FILE = CHECKPOINT_PATH / "dense_results.json"

# Ensure output directory exists
OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("MSMARCO-XI EVALUATE FINE-TUNED RETRIEVER")
print("=" * 90)
print(f"Smoke Test Mode : {args.smoke_test}")
print(f"Checkpoint Path : {CHECKPOINT_PATH}")
print(f"Output File     : {OUTPUT_FILE}")

if not CHECKPOINT_PATH.exists():
    print(f"ERROR: Model checkpoint does not exist at {CHECKPOINT_PATH}")
    sys.exit(1)

# ============================================================
# DEVICE DETECTION
# ============================================================

cuda_available = torch.cuda.is_available()
device = "cuda" if cuda_available else "cpu"
print(f"Selected Device  : {device}")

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

    # Load same canonical ID set as the baseline smoke test (first 20 unique canonical IDs)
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
    print(f"Smoke Test: Using {len(smoke_canonical_ids)} canonical IDs.")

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

for c in corpus_list:
    lang = c["language"]
    if lang in corpus_by_lang:
        corpus_by_lang[lang].append(c["text"])
        passage_ids_by_lang[lang].append(c["passage_id"])

print(f"Loaded {sum(len(v) for v in queries_by_lang.values())} queries across {len(query_langs)} languages.")
print(f"Loaded {sum(len(v) for v in corpus_by_lang.values())} corpus passages across {len(passage_langs)} languages.")

# ============================================================
# LOAD MODEL & ENCODE EMBEDDINGS
# ============================================================

print(f"\nLoading fine-tuned model checkpoint from {CHECKPOINT_PATH}...")
model = SentenceTransformer(str(CHECKPOINT_PATH), device=device)

print("\nGenerating embeddings...")
query_embeddings = {}
passage_embeddings = {}

# Embed queries
for lang in query_langs:
    print(f"Encoding queries for {lang}...")
    embs = model.encode(
        queries_by_lang[lang],
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    # Normalize
    norm = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.where(norm > 0, norm, 1e-9)
    query_embeddings[lang] = embs

# Embed corpus passages
for lang in passage_langs:
    print(f"Encoding corpus for {lang}...")
    embs = model.encode(
        corpus_by_lang[lang],
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    # Normalize
    norm = np.linalg.norm(embs, axis=1, keepdims=True)
    embs = embs / np.where(norm > 0, norm, 1e-9)
    passage_embeddings[lang] = embs

# ============================================================
# METRICS COMPUTATION HELPER
# ============================================================


def compute_metrics(retrieved_ids, target_relevant):
    total_rel = len(target_relevant)
    if total_rel == 0:
        return None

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

for q_lang in query_langs:
    q_embs = query_embeddings[q_lang]
    q_ids = query_ids_by_lang[q_lang]

    if cuda_available:
        q_tensor = torch.from_numpy(q_embs).to(device)
    else:
        q_tensor = q_embs

    for p_lang in passage_langs:
        p_embs = passage_embeddings[p_lang]
        p_ids = passage_ids_by_lang[p_lang]

        if cuda_available:
            p_tensor = torch.from_numpy(p_embs).to(device)
            scores = torch.matmul(q_tensor, p_tensor.t()).cpu().numpy()
        else:
            scores = np.dot(q_tensor, p_tensor.T)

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
            target_rel_in_lang = target_rel & set(p_ids)

            if len(target_rel_in_lang) == 0:
                skipped_queries += 1
                continue

            evaluated_queries += 1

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

# Save output
manifest_results = {
    "is_smoke_test": args.smoke_test,
    "checkpoint": str(CHECKPOINT_PATH.name),
    "results": results
}

print(f"Saving evaluation results to {OUTPUT_FILE}...")
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest_results, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 90)
print("RETRIEVAL EVALUATION COMPLETED")
print("=" * 90)
sys.exit(0)
