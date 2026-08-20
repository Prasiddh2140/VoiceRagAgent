from datetime import datetime
import json
from pathlib import Path
import sys
import torch

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
RESULTS_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results"

DENSE_FILE = RESULTS_DIR / "dense_results.json"
BM25_FILE = RESULTS_DIR / "bm25_results.json"
MANIFEST_FILE = RESULTS_DIR / "baseline_manifest.json"

QUERY_LANGUAGES = [
    "asm",
    "ben",
    "guj",
    "hin",
    "kan",
    "mal",
    "mar",
    "nep",
    "ori",
    "pan",
    "san",
    "tam",
    "urd",
]

PASSAGE_LANGUAGES = [
    "eng",
    "asm",
    "ben",
    "guj",
    "hin",
    "kan",
    "mal",
    "mar",
    "nep",
    "ori",
    "pan",
    "san",
    "tam",
    "urd",
]

print("=" * 90)
print("MSMARCO-XI RETRIEVAL RESULTS ANALYSIS")
print("=" * 90)

# Check existence
if not DENSE_FILE.exists() or not BM25_FILE.exists():
    print("ERROR: Missing results files. Run run_retrieval_baseline.py and run_bm25_baseline.py first.")
    sys.exit(1)

# Load data
with open(DENSE_FILE, "r", encoding="utf-8") as f:
    dense_results = json.load(f)

with open(BM25_FILE, "r", encoding="utf-8") as f:
    bm25_manifest = json.load(f)
bm25_results = bm25_manifest["results"]

# Map BM25 for easy lookup
bm25_map = {r["query_language"]: r for r in bm25_results}

# ============================================================
# 1. OVERALL AVERAGES
# ============================================================

# We will collect metrics for different splits
dense_all = []
dense_same = []
dense_cross = []

for r in dense_results:
    ql = r["query_language"]
    pl = r["passage_language"]
    dense_all.append(r)
    if ql == pl:
        dense_same.append(r)
    else:
        dense_cross.append(r)


def average_metrics(results_list):
    count = len(results_list)
    if count == 0:
        return {}
    return {
        "Recall@1": sum(r["Recall@1"] for r in results_list) / count,
        "Recall@5": sum(r["Recall@5"] for r in results_list) / count,
        "Recall@10": sum(r["Recall@10"] for r in results_list) / count,
        "MRR@10": sum(r["MRR@10"] for r in results_list) / count,
        "nDCG@10": sum(r["nDCG@10"] for r in results_list) / count,
    }


avg_all = average_metrics(dense_all)
avg_same = average_metrics(dense_same)
avg_cross = average_metrics(dense_cross)

print("\n--- DENSE BASELINE PERFORMANCE AVERAGES ---")
print(
    f"{'Split':<25} | {'Recall@1':<10} | {'Recall@5':<10} | "
    f"{'Recall@10':<10} | {'MRR@10':<10} | {'nDCG@10':<10}"
)
print("-" * 87)
print(
    f"{'Overall Averages (182 pairs)':<25} | {avg_all['Recall@1']:<10.4f} | "
    f"{avg_all['Recall@5']:<10.4f} | {avg_all['Recall@10']:<10.4f} | "
    f"{avg_all['MRR@10']:<10.4f} | {avg_all['nDCG@10']:<10.4f}"
)
print(
    f"{'Same-Language (13 pairs)':<25} | {avg_same['Recall@1']:<10.4f} | "
    f"{avg_same['Recall@5']:<10.4f} | {avg_same['Recall@10']:<10.4f} | "
    f"{avg_same['MRR@10']:<10.4f} | {avg_same['nDCG@10']:<10.4f}"
)
print(
    f"{'Cross-Language (169 pairs)':<25} | {avg_cross['Recall@1']:<10.4f} | "
    f"{avg_cross['Recall@5']:<10.4f} | {avg_cross['Recall@10']:<10.4f} | "
    f"{avg_cross['MRR@10']:<10.4f} | {avg_cross['nDCG@10']:<10.4f}"
)

# ============================================================
# 2. BEST/WORST CROSS-LANGUAGE PAIRS
# ============================================================

# Sort cross-language by Recall@10
sorted_cross = sorted(dense_cross, key=lambda x: x["Recall@10"], reverse=True)

print("\n--- TOP 10 STRONGEST CROSS-LANGUAGE PAIRS ---")
for idx, r in enumerate(sorted_cross[:10], 1):
    print(
        f" {idx:2}. {r['query_language']:<5} -> {r['passage_language']:<5} | "
        f"Recall@10={r['Recall@10']:.4f} | MRR@10={r['MRR@10']:.4f} | nDCG@10={r['nDCG@10']:.4f}"
    )

print("\n--- BOTTOM 10 WEAKEST CROSS-LANGUAGE PAIRS ---")
for idx, r in enumerate(reversed(sorted_cross[-10:]), 1):
    print(
        f" {idx:2}. {r['query_language']:<5} -> {r['passage_language']:<5} | "
        f"Recall@10={r['Recall@10']:.4f} | MRR@10={r['MRR@10']:.4f} | nDCG@10={r['nDCG@10']:.4f}"
    )

# ============================================================
# 3. BEST/WORST SAME-LANGUAGE PAIRS
# ============================================================

sorted_same = sorted(dense_same, key=lambda x: x["Recall@10"], reverse=True)
best_same = sorted_same[0]
worst_same = sorted_same[-1]

print("\n--- SAME-LANGUAGE EXTREMES ---")
print(
    f"  Best  Same-Language: {best_same['query_language']} -> {best_same['passage_language']} | "
    f"Recall@10={best_same['Recall@10']:.4f} | MRR@10={best_same['MRR@10']:.4f}"
)
print(
    f"  Worst Same-Language: {worst_same['query_language']} -> {worst_same['passage_language']} | "
    f"Recall@10={worst_same['Recall@10']:.4f} | MRR@10={worst_same['MRR@10']:.4f}"
)

# ============================================================
# 4. DENSE VS BM25 SAME-LANGUAGE COMPARISON
# ============================================================

print("\n--- SAME-LANGUAGE COMPARISON: DENSE VS BM25 ---")
print(
    f"{'Language':<12} | {'Dense Recall@10':<16} | {'BM25 Recall@10':<16} | "
    f"{'Dense MRR@10':<14} | {'BM25 MRR@10':<14}"
)
print("-" * 79)
for lang in QUERY_LANGUAGES:
    dense_r = next(
        r for r in dense_results if r["query_language"] == lang and r["passage_language"] == lang
    )
    bm25_r = bm25_map[lang]
    print(
        f"{lang:<12} | {dense_r['Recall@10']:<16.4f} | {bm25_r['Recall@10']:<16.4f} | "
        f"{dense_r['MRR@10']:<14.4f} | {bm25_r['MRR@10']:<14.4f}"
    )

# ============================================================
# 5. PER-QUERY-LANGUAGE PERFORMANCE
# ============================================================

print("\n--- PER-QUERY-LANGUAGE AGGREGATE STATS (Recall@10) ---")
print(f"{'Source Query':<14} | {'Average Recall@10':<20} | {'Best Target':<15} | {'Worst Target':<15}")
print("-" * 72)
for ql in QUERY_LANGUAGES:
    ql_results = [r for r in dense_results if r["query_language"] == ql]
    avg_r10 = sum(r["Recall@10"] for r in ql_results) / len(ql_results)
    
    sorted_ql = sorted(ql_results, key=lambda x: x["Recall@10"])
    best_target = f"{sorted_ql[-1]['passage_language']} ({sorted_ql[-1]['Recall@10']:.3f})"
    worst_target = f"{sorted_ql[0]['passage_language']} ({sorted_ql[0]['Recall@10']:.3f})"
    
    print(f"{ql:<14} | {avg_r10:<20.4f} | {best_target:<15} | {worst_target:<15}")

# ============================================================
# 6. PER-PASSAGE-LANGUAGE PERFORMANCE
# ============================================================

print("\n--- PER-PASSAGE-LANGUAGE AGGREGATE STATS (Recall@10) ---")
print(f"{'Target Passage':<14} | {'Average Recall@10':<20} | {'Best Source':<15} | {'Worst Source':<15}")
print("-" * 72)
for pl in PASSAGE_LANGUAGES:
    pl_results = [r for r in dense_results if r["passage_language"] == pl]
    avg_r10 = sum(r["Recall@10"] for r in pl_results) / len(pl_results)
    
    sorted_pl = sorted(pl_results, key=lambda x: x["Recall@10"])
    best_source = f"{sorted_pl[-1]['query_language']} ({sorted_pl[-1]['Recall@10']:.3f})"
    worst_source = f"{sorted_pl[0]['query_language']} ({sorted_pl[0]['Recall@10']:.3f})"
    
    print(f"{pl:<14} | {avg_r10:<20.4f} | {best_source:<15} | {worst_source:<15}")

# ============================================================
# 7. GENERATE BASELINE MANIFEST
# ============================================================

print(f"\nGenerating manifest summary to {MANIFEST_FILE}...")

# Read qrels record count and other metadata from output dir
# Wait, let's load queries and corpus files to count actually evaluated items
manifest_summary = {
    "dataset_version": "MSMARCO-XI retrieval_sample v1.0",
    "generation_timestamp": datetime.utcnow().isoformat() + "Z",
    "embedding_model": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
    "embedding_dimension": 768,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "similarity_metric": "cosine similarity",
    "dense_batch_size": 128,
    "BM25_parameters": bm25_manifest["parameters"],
    "metrics_calculated": ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"],
    "overall_averages": {
        "Recall@1": avg_all["Recall@1"],
        "Recall@5": avg_all["Recall@5"],
        "Recall@10": avg_all["Recall@10"],
        "MRR@10": avg_all["MRR@10"],
        "nDCG@10": avg_all["nDCG@10"]
    },
    "same_language_averages": {
        "Recall@1": avg_same["Recall@1"],
        "Recall@5": avg_same["Recall@5"],
        "Recall@10": avg_same["Recall@10"],
        "MRR@10": avg_same["MRR@10"],
        "nDCG@10": avg_same["nDCG@10"]
    },
    "cross_language_averages": {
        "Recall@1": avg_cross["Recall@1"],
        "Recall@5": avg_cross["Recall@5"],
        "Recall@10": avg_cross["Recall@10"],
        "MRR@10": avg_cross["MRR@10"],
        "nDCG@10": avg_cross["nDCG@10"]
    },
    "dense_results_file": str(DENSE_FILE.name),
    "bm25_results_file": str(BM25_FILE.name),
    "script_names": {
        "inspect": "inspect_retrieval_baseline_input.py",
        "run_dense": "run_retrieval_baseline.py",
        "run_bm25": "run_bm25_baseline.py",
        "validate": "validate_retrieval_baseline.py",
        "analyze": "analyze_retrieval_results.py",
        "plot": "plot_retrieval_matrices.py"
    }
}

with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest_summary, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 90)
print("ANALYSIS AND MANIFEST SUMMARY GENERATION COMPLETED")
print("=" * 90)
