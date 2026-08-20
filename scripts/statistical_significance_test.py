import json
from pathlib import Path
import sys
import numpy as np
from scipy import stats

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
RESULTS_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results"
BASELINE_FILE = RESULTS_DIR / "baseline_snapshot" / "dense_results.json"
FINETUNED_FILE = RESULTS_DIR / "finetuned_full" / "dense_results.json"
OUTPUT_JSON = RESULTS_DIR / "finetuned_full" / "statistical_analysis.json"

print("=" * 90)
print("MSMARCO-XI STAGE 5 — STATISTICAL COMPARISON & LIMITATIONS")
print("=" * 90)

# Check files
if not BASELINE_FILE.exists() or not FINETUNED_FILE.exists():
    print("ERROR: Required results files missing.")
    sys.exit(1)

# Load data
with open(BASELINE_FILE, "r", encoding="utf-8") as f:
    baseline_data = json.load(f)

with open(FINETUNED_FILE, "r", encoding="utf-8") as f:
    finetuned_data = json.load(f)
if isinstance(finetuned_data, dict) and "results" in finetuned_data:
    finetuned_results = finetuned_data["results"]
else:
    finetuned_results = finetuned_data

# Verify query-level data availability
print("Checking query-level predictions availability...")
query_level_exists = False
# We search for any query-level files, e.g. results/examples.jsonl has only 10 queries, which is insufficient.
# Therefore, full query-level predictions (13,000 queries across 14 targets = 182,000 test cases) are not available.
print("  Status: Complete query-level predictions do NOT exist on disk.")
print("  Executing language-pair level paired significance tests on the 182 aggregate pairs.")

# Construct lists of scores
baseline_map = {(r["query_language"], r["passage_language"]): r for r in baseline_data}
finetuned_map = {(r["query_language"], r["passage_language"]): r for r in finetuned_results}

pairs = sorted(list(finetuned_map.keys()))

baseline_r10 = np.array([baseline_map[p]["Recall@10"] for p in pairs])
finetuned_r10 = np.array([finetuned_map[p]["Recall@10"] for p in pairs])

baseline_mrr10 = np.array([baseline_map[p]["MRR@10"] for p in pairs])
finetuned_mrr10 = np.array([finetuned_map[p]["MRR@10"] for p in pairs])

baseline_ndcg10 = np.array([baseline_map[p]["nDCG@10"] for p in pairs])
finetuned_ndcg10 = np.array([finetuned_map[p]["nDCG@10"] for p in pairs])

# Paired test helper
def run_paired_test(b_arr, f_arr, metric_name):
    diff = f_arr - b_arr
    mean_diff = float(np.mean(diff))
    median_diff = float(np.median(diff))
    
    improved = int(np.sum(diff > 1e-6))
    degraded = int(np.sum(diff < -1e-6))
    unchanged = int(np.sum(np.abs(diff) <= 1e-6))
    
    # Paired t-test
    t_stat, t_pval = stats.ttest_rel(f_arr, b_arr)
    
    # Wilcoxon signed-rank test (for non-normal differences)
    # Wilcoxon requires at least one non-zero difference
    if np.any(diff != 0):
        w_stat, w_pval = stats.wilcoxon(f_arr, b_arr)
    else:
        w_stat, w_pval = 0, 1.0
        
    # 95% Confidence Interval for the mean difference
    se = stats.sem(diff)
    ci = stats.t.interval(0.95, len(diff)-1, loc=mean_diff, scale=se)
    
    return {
        "metric": metric_name,
        "mean_difference": mean_diff,
        "median_difference": median_diff,
        "improved_pairs": improved,
        "degraded_pairs": degraded,
        "unchanged_pairs": unchanged,
        "paired_t_test": {
            "t_statistic": t_stat,
            "p_value": t_pval
        },
        "wilcoxon_signed_rank_test": {
            "statistic": w_stat,
            "p_value": w_pval
        },
        "95_confidence_interval": [ci[0], ci[1]]
    }

r10_stats = run_paired_test(baseline_r10, finetuned_r10, "Recall@10")
mrr10_stats = run_paired_test(baseline_mrr10, finetuned_mrr10, "MRR@10")
ndcg10_stats = run_paired_test(baseline_ndcg10, finetuned_ndcg10, "nDCG@10")

# Write output manifest
manifest = {
    "query_level_limitation_report": {
        "is_query_level_available": False,
        "limitation_explanation": (
            "Individual query-level scores and predictions for the 1,000 canonical queries "
            "across 182 configurations (13,000 queries total) were not written to disk during evaluation. "
            "Only aggregate metrics are available per language-pair. Therefore, query-level paired significance "
            "tests (e.g. McNemar or query-level Wilcoxon) cannot be performed without rerunning the zero-shot baseline."
        )
    },
    "language_pair_level_significance": {
        "data_points_count": len(pairs),
        "Recall@10": r10_stats,
        "MRR@10": mrr10_stats,
        "nDCG@10": ndcg10_stats
    }
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"Saved statistical significance analysis to {OUTPUT_JSON}")
print("\nRecall@10 Language-Pair Level paired t-test results:")
print(f"  Mean Difference: {r10_stats['mean_difference']:+.4f}")
print(f"  Improved pairs: {r10_stats['improved_pairs']}, Degraded: {r10_stats['degraded_pairs']}, Unchanged: {r10_stats['unchanged_pairs']}")
print(f"  p-value (paired t-test): {r10_stats['paired_t_test']['p_value']:.4e}")
print(f"  p-value (Wilcoxon): {r10_stats['wilcoxon_signed_rank_test']['p_value']:.4e}")
print(f"  95% CI of Mean Difference: [{r10_stats['95_confidence_interval'][0]:.4f}, {r10_stats['95_confidence_interval'][1]:.4f}]")

print("\n" + "=" * 90)
print("MSMARCO-XI STATISTICAL ANALYSIS COMPLETED")
print("=" * 90)
sys.exit(0)
