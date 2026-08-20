import json
import csv
from pathlib import Path
import sys

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
BASELINE_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "baseline_snapshot"
BASELINE_FILE = BASELINE_DIR / "dense_results.json"
BM25_FILE = BASELINE_DIR / "bm25_results.json"

FINETUNED_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "finetuned_full"
FINETUNED_FILE = FINETUNED_DIR / "dense_results.json"

OUTPUT_JSON = FINETUNED_DIR / "full_finetuned_vs_baseline.json"
OUTPUT_CSV = FINETUNED_DIR / "full_finetuned_vs_baseline.csv"

# Language and script groups
DEVANAGARI = {"hin", "mar", "nep", "san"}
BENGALI = {"asm", "ben"}
# Other languages each have their own unique script: guj, kan, mal, pan, ori, tam, urd

def get_script(lang):
    if lang in DEVANAGARI:
        return "Devanagari"
    elif lang in BENGALI:
        return "Bengali"
    else:
        return lang + "_script"

print("=" * 90)
print("MSMARCO-XI FULL FINE-TUNED VS BASELINE COMPARISON")
print("=" * 90)

# Check existence
for p in [BASELINE_FILE, BM25_FILE, FINETUNED_FILE]:
    if not p.exists():
        print(f"ERROR: Required file missing: {p}")
        sys.exit(1)

# Load data
with open(BASELINE_FILE, "r", encoding="utf-8") as f:
    baseline_data = json.load(f)

with open(BM25_FILE, "r", encoding="utf-8") as f:
    bm25_data = json.load(f)
bm25_results = bm25_data["results"]

with open(FINETUNED_FILE, "r", encoding="utf-8") as f:
    finetuned_data = json.load(f)
if isinstance(finetuned_data, dict) and "results" in finetuned_data:
    finetuned_results = finetuned_data["results"]
else:
    finetuned_results = finetuned_data

# Create lookups
baseline_map = {
    (r["query_language"], r["passage_language"]): r for r in baseline_data
}
bm25_map = {
    r["query_language"]: r for r in bm25_results
}
finetuned_map = {
    (r["query_language"], r["passage_language"]): r for r in finetuned_results
}

metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]

# Calculate per-pair changes
pair_comparisons = []
for ql, pl in sorted(finetuned_map.keys()):
    base_r = baseline_map.get((ql, pl))
    ft_r = finetuned_map[(ql, pl)]
    
    if not base_r:
        print(f"Warning: Pair {ql} -> {pl} not found in baseline dense results.")
        continue
        
    comp = {
        "query_language": ql,
        "passage_language": pl,
        "evaluated_queries": ft_r["evaluated_queries"],
        "skipped_queries": ft_r["skipped_queries"],
    }
    
    for m in metrics:
        b_val = base_r[m]
        f_val = ft_r[m]
        abs_delta = f_val - b_val
        rel_change = (abs_delta / b_val * 100) if b_val > 0.0 else (0.0 if abs_delta == 0.0 else float('inf'))
        
        comp[f"{m}_baseline"] = b_val
        comp[f"{m}_finetuned"] = f_val
        comp[f"{m}_abs_delta"] = abs_delta
        comp[f"{m}_rel_change"] = rel_change
        
    # Categorize script relationship
    if ql == pl:
        rel_type = "same_language"
    elif pl == "eng":
        rel_type = "query_to_english"
    else:
        q_script = get_script(ql)
        p_script = get_script(pl)
        if q_script == p_script:
            rel_type = "cross_language_same_script"
        else:
            rel_type = "cross_script"
            
    comp["relation_type"] = rel_type
    pair_comparisons.append(comp)

# Compute aggregates
def compute_means(pairs):
    agg = {}
    if not pairs:
        return {f"{m}_mean_baseline": 0.0 for m in metrics}
    for m in metrics:
        b_sum = sum(p[f"{m}_baseline"] for p in pairs)
        f_sum = sum(p[f"{m}_finetuned"] for p in pairs)
        b_mean = b_sum / len(pairs)
        f_mean = f_sum / len(pairs)
        abs_delta = f_mean - b_mean
        rel_change = (abs_delta / b_mean * 100) if b_mean > 0.0 else (0.0 if abs_delta == 0.0 else float('inf'))
        
        agg[f"{m}_mean_baseline"] = b_mean
        agg[f"{m}_mean_finetuned"] = f_mean
        agg[f"{m}_mean_abs_delta"] = abs_delta
        agg[f"{m}_mean_rel_change"] = rel_change
    agg["count"] = len(pairs)
    return agg

overall_means = compute_means(pair_comparisons)
same_lang_pairs = [p for p in pair_comparisons if p["relation_type"] == "same_language"]
same_lang_means = compute_means(same_lang_pairs)
cross_lang_pairs = [p for p in pair_comparisons if p["relation_type"] != "same_language"]
cross_lang_means = compute_means(cross_lang_pairs)
english_target_pairs = [p for p in pair_comparisons if p["passage_language"] == "eng"]
english_target_means = compute_means(english_target_pairs)
cross_script_pairs = [p for p in pair_comparisons if p["relation_type"] == "cross_script"]
cross_script_means = compute_means(cross_script_pairs)

# BM25 same-language comparison
bm25_comp_results = {}
bm25_classification_counts = {
    "beats_bm25": 0,
    "closes_entire_gap": 0,
    "closes_part_of_gap": 0,
    "still_substantially_trails": 0,
    "regresses_below_dense": 0
}

for ql in sorted(bm25_map.keys()):
    pair_comp = next((p for p in same_lang_pairs if p["query_language"] == ql), None)
    if not pair_comp:
        continue
        
    bm_r10 = bm25_map[ql]["Recall@10"]
    bs_r10 = pair_comp["Recall@10_baseline"]
    ft_r10 = pair_comp["Recall@10_finetuned"]
    
    baseline_gap = bm_r10 - bs_r10
    finetuned_gap = bm_r10 - ft_r10
    gap_closed = baseline_gap - finetuned_gap # Equals ft_r10 - bs_r10
    
    # Classification logic
    if ft_r10 < bs_r10:
        classification = "Fine-tuned regresses below original dense"
        bm25_classification_counts["regresses_below_dense"] += 1
    elif ft_r10 > bm_r10:
        classification = "Fine-tuned beats BM25"
        bm25_classification_counts["beats_bm25"] += 1
    elif ft_r10 == bm_r10:
        classification = "Fine-tuned closes the entire BM25 gap"
        bm25_classification_counts["closes_entire_gap"] += 1
    else: # ft_r10 is between bs_r10 and bm_r10, or bs_r10 was already >= bm_r10
        if bs_r10 >= bm_r10:
            classification = "Fine-tuned beats BM25" # Already better than BM25 in baseline
            bm25_classification_counts["beats_bm25"] += 1
        else:
            # bs_r10 < ft_r10 < bm_r10
            # If gap closed is positive, we closed part of the gap.
            # If the remaining gap (finetuned_gap) is > 0.05, we say it still trails substantially.
            # Otherwise we say it closed part of the gap (and closed most of it).
            # The prompt asks us to classify as one of:
            # 1. Fine-tuned beats BM25
            # 2. Fine-tuned closes part of the BM25 gap
            # 3. Fine-tuned closes the entire BM25 gap
            # 4. Fine-tuned still substantially trails BM25
            # 5. Fine-tuned regresses below original dense
            if finetuned_gap > 0.05:
                classification = "Fine-tuned still substantially trails BM25"
                bm25_classification_counts["still_substantially_trails"] += 1
            else:
                classification = "Fine-tuned closes part of the BM25 gap"
                bm25_classification_counts["closes_part_of_gap"] += 1

    bm25_comp_results[ql] = {
        "BM25_Recall@10": bm_r10,
        "Baseline_Recall@10": bs_r10,
        "Finetuned_Recall@10": ft_r10,
        "baseline_gap_to_bm25": baseline_gap,
        "finetuned_gap_to_bm25": finetuned_gap,
        "gap_closed": gap_closed,
        "classification": classification
    }

# Save JSON comparison output
comparison_manifest = {
    "overall_means": overall_means,
    "same_language_means": same_lang_means,
    "cross_language_means": cross_lang_means,
    "english_target_means": english_target_means,
    "cross_script_means": cross_script_means,
    "bm25_same_language_comparison": bm25_comp_results,
    "bm25_classification_summary": bm25_classification_counts,
    "pair_comparisons": pair_comparisons
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(comparison_manifest, f, ensure_ascii=False, indent=2)
print(f"Saved JSON comparison to {OUTPUT_JSON}")

# Save CSV comparison output
csv_headers = [
    "query_language", "passage_language", "relation_type", "evaluated_queries", "skipped_queries"
]
for m in metrics:
    csv_headers.extend([f"{m}_baseline", f"{m}_finetuned", f"{m}_abs_delta", f"{m}_rel_change"])

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(csv_headers)
    for p in pair_comparisons:
        row = [
            p["query_language"], p["passage_language"], p["relation_type"],
            p["evaluated_queries"], p["skipped_queries"]
        ]
        for m in metrics:
            row.extend([
                p[f"{m}_baseline"], p[f"{m}_finetuned"],
                p[f"{m}_abs_delta"], p[f"{m}_rel_change"]
            ])
        writer.writerow(row)
print(f"Saved CSV comparison to {OUTPUT_CSV}")

print("\n" + "=" * 90)
print("MSMARCO-XI COMPARISON COMPLETED")
print("=" * 90)
sys.exit(0)
