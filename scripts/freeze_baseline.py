import json
from pathlib import Path
import shutil
import sys
from datetime import datetime

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
RESULTS_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results"
SNAPSHOT_DIR = RESULTS_DIR / "baseline_snapshot"

print("=" * 90)
print("MSMARCO-XI FREEZE BASELINE REFERENCE SNAPSHOT")
print("=" * 90)

# Create snapshot directory
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

# List of files to copy
files_to_copy = [
    "dense_results.json",
    "dense_results.csv",
    "bm25_results.json",
    "baseline_manifest.json",
    "retrieval_matrix_recall10.csv",
    "retrieval_matrix_mrr10.csv",
    "retrieval_matrix_ndcg10.csv",
    "examples.jsonl",
]

# Copy files
print("\nCopying baseline result files...")
for file_name in files_to_copy:
    src = RESULTS_DIR / file_name
    dst = SNAPSHOT_DIR / file_name
    if src.exists():
        shutil.copy2(src, dst)
        print(f"  Copied {file_name} to baseline_snapshot/")
    else:
        print(f"  Warning: {file_name} does not exist at {src}, skipping.")

# Copy plots directory if it exists
plots_src = RESULTS_DIR / "plots"
plots_dst = SNAPSHOT_DIR / "plots"
if plots_src.exists():
    if plots_dst.exists():
        shutil.rmtree(plots_dst)
    shutil.copytree(plots_src, plots_dst)
    print("  Copied plots/ directory to baseline_snapshot/plots/")
else:
    print("  Warning: plots/ directory does not exist, skipping.")

# Generate baseline_snapshot.json
print("\nGenerating baseline_snapshot.json...")
snapshot_metadata = {
    "snapshot_timestamp": datetime.utcnow().isoformat() + "Z",
    "dataset": {
        "name": "MSMARCO-XI retrieval_sample",
        "version": "1.0",
        "canonical_queries": 1000,
        "query_languages": [
            "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
        ],
        "passage_languages": [
            "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
        ],
        "total_query_records": 13000,
        "total_passage_records": 139804,
        "total_qrel_records": 119392,
        "total_selected_passages": 656,
        "queries_sample_file": "data/processed/queries/queries_sample.jsonl",
        "corpus_sample_file": "data/processed/corpus/corpus_sample.jsonl",
        "qrels_file": "data/processed/retrieval_sample/qrels.jsonl"
    },
    "dense_model": {
        "model_name": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
        "embedding_dimension": 768,
        "similarity_metric": "cosine similarity",
        "batch_size": 128,
        "device": "cuda (NVIDIA GeForce RTX 3050 Laptop GPU, 6 GB VRAM)"
    },
    "bm25": {
        "parameters": {
            "k1": 1.5,
            "b": 0.75
        },
        "tokenizer": "lowercase, regex split on non-alphanumeric \\W+"
    },
    "metrics_evaluated": [
        "Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"
    ],
    "number_of_language_pairs": {
        "dense": 182,
        "bm25": 13
    },
    "snapshot_artifacts": {
        "dense_results_json": "dense_results.json",
        "dense_results_csv": "dense_results.csv",
        "bm25_results_json": "bm25_results.json",
        "baseline_manifest_json": "baseline_manifest.json",
        "matrix_recall10": "retrieval_matrix_recall10.csv",
        "matrix_mrr10": "retrieval_matrix_mrr10.csv",
        "matrix_ndcg10": "retrieval_matrix_ndcg10.csv",
        "examples_jsonl": "examples.jsonl",
        "plots_dir": "plots/"
    }
}

snapshot_metadata_path = SNAPSHOT_DIR / "baseline_snapshot.json"
with open(snapshot_metadata_path, "w", encoding="utf-8") as f:
    json.dump(snapshot_metadata, f, ensure_ascii=False, indent=2)
print(f"Created snapshot metadata file at {snapshot_metadata_path}")

print("\n" + "=" * 90)
print("SNAPSHOT CREATION COMPLETED SUCCESSFULLY")
print("=" * 90)
sys.exit(0)
