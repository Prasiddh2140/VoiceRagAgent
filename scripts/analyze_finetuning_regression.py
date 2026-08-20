import json
from pathlib import Path
import sys

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
COMPARISON_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "finetuned_full" / "full_finetuned_vs_baseline.json"

print("=" * 90)
print("MSMARCO-XI FINE-TUNING REGRESSION & CROSS-LANGUAGE ANALYSIS")
print("=" * 90)

if not COMPARISON_FILE.exists():
    print(f"ERROR: Comparison file not found: {COMPARISON_FILE}")
    sys.exit(1)

with open(COMPARISON_FILE, "r", encoding="utf-8") as f:
    comp_data = json.load(f)

pair_comps = comp_data["pair_comparisons"]
bm25_comps = comp_data["bm25_same_language_comparison"]
overall_means = comp_data["overall_means"]
same_lang_means = comp_data["same_language_means"]
cross_lang_means = comp_data["cross_language_means"]

# Sort pairs by Recall@10 absolute delta
sorted_by_r10 = sorted(pair_comps, key=lambda x: x["Recall@10_abs_delta"], reverse=True)

# ------------------------------------------------------------
# 1. OVERALL IMPROVEMENTS AND REGRESSIONS (Recall@10)
# ------------------------------------------------------------
top_10_impr = sorted_by_r10[:10]
# Regressions are sorted in ascending order (most negative first)
sorted_by_r10_asc = sorted(pair_comps, key=lambda x: x["Recall@10_abs_delta"])
top_10_regr = sorted_by_r10_asc[:10]

print("\n--- TOP 10 OVERALL RECALL@10 IMPROVEMENTS ---")
for idx, p in enumerate(top_10_impr, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Baseline={p['Recall@10_baseline']:.4f}, Finetuned={p['Recall@10_finetuned']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f} ({p['Recall@10_rel_change']:+.1f}%)")

print("\n--- TOP 10 OVERALL RECALL@10 REGRESSIONS ---")
for idx, p in enumerate(top_10_regr, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Baseline={p['Recall@10_baseline']:.4f}, Finetuned={p['Recall@10_finetuned']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f} ({p['Recall@10_rel_change']:+.1f}%)")

# ------------------------------------------------------------
# 2. SAME-LANGUAGE AND CROSS-LANGUAGE IMPROVEMENTS & REGRESSIONS (Recall@10)
# ------------------------------------------------------------
same_lang_pairs = [p for p in pair_comps if p["relation_type"] == "same_language"]
cross_lang_pairs = [p for p in pair_comps if p["relation_type"] != "same_language"]

same_lang_impr = sorted(same_lang_pairs, key=lambda x: x["Recall@10_abs_delta"], reverse=True)[:5]
same_lang_regr = sorted(same_lang_pairs, key=lambda x: x["Recall@10_abs_delta"])[:5]

cross_lang_impr = sorted(cross_lang_pairs, key=lambda x: x["Recall@10_abs_delta"], reverse=True)[:5]
cross_lang_regr = sorted(cross_lang_pairs, key=lambda x: x["Recall@10_abs_delta"])[:5]

print("\n--- TOP 5 SAME-LANGUAGE RECALL@10 IMPROVEMENTS ---")
for idx, p in enumerate(same_lang_impr, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']}: "
          f"Baseline={p['Recall@10_baseline']:.4f}, Finetuned={p['Recall@10_finetuned']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f}")

print("\n--- TOP 5 SAME-LANGUAGE RECALL@10 REGRESSIONS ---")
for idx, p in enumerate(same_lang_regr, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']}: "
          f"Baseline={p['Recall@10_baseline']:.4f}, Finetuned={p['Recall@10_finetuned']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f}")

print("\n--- TOP 5 CROSS-LANGUAGE RECALL@10 IMPROVEMENTS ---")
for idx, p in enumerate(cross_lang_impr, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Baseline={p['Recall@10_baseline']:.4f}, Finetuned={p['Recall@10_finetuned']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f}")

print("\n--- TOP 5 CROSS-LANGUAGE RECALL@10 REGRESSIONS ---")
for idx, p in enumerate(cross_lang_regr, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Baseline={p['Recall@10_baseline']:.4f}, Finetuned={p['Recall@10_finetuned']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f}")

# ------------------------------------------------------------
# 3. LARGEST MRR@10 & nDCG@10 IMPROVEMENTS
# ------------------------------------------------------------
sorted_by_mrr10 = sorted(pair_comps, key=lambda x: x["MRR@10_abs_delta"], reverse=True)
sorted_by_ndcg10 = sorted(pair_comps, key=lambda x: x["nDCG@10_abs_delta"], reverse=True)

print("\n--- TOP 5 MRR@10 IMPROVEMENTS ---")
for idx, p in enumerate(sorted_by_mrr10[:5], 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Baseline={p['MRR@10_baseline']:.4f}, Finetuned={p['MRR@10_finetuned']:.4f}, "
          f"Delta={p['MRR@10_abs_delta']:+.4f}")

print("\n--- TOP 5 nDCG@10 IMPROVEMENTS ---")
for idx, p in enumerate(sorted_by_ndcg10[:5], 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Baseline={p['nDCG@10_baseline']:.4f}, Finetuned={p['nDCG@10_finetuned']:.4f}, "
          f"Delta={p['nDCG@10_abs_delta']:+.4f}")

# ------------------------------------------------------------
# 4. LARGEST IMPROVEMENTS PER LANGUAGE (SAME-LANGUAGE)
# ------------------------------------------------------------
print("\n--- SAME-LANGUAGE PERFORMANCE PER LANGUAGE (Recall@10) ---")
print(f"{'Lang':<6} | {'Baseline':<10} | {'Finetuned':<10} | {'Delta':<10} | {'BM25':<10} | {'Classification':<30}")
print("-" * 88)
for ql in sorted(bm25_comps.keys()):
    c = bm25_comps[ql]
    print(f"{ql:<6} | {c['Baseline_Recall@10']:<10.4f} | {c['Finetuned_Recall@10']:<10.4f} | "
          f"{c['gap_closed']:<+10.4f} | {c['BM25_Recall@10']:<10.4f} | {c['classification']:<30}")

# ------------------------------------------------------------
# 5. SPECIFIC CROSS-LANGUAGE TO ENGLISH ANALYSIS
# ------------------------------------------------------------
target_pairs = ["hin", "asm", "ben", "guj", "mal", "pan", "tam"]
print("\n--- SPECIFIC QUERY TO ENGLISH ALIGNMENT (Recall@10) ---")
print(f"{'Pair':<12} | {'Baseline':<10} | {'Finetuned':<10} | {'Delta':<10}")
print("-" * 48)
for ql in target_pairs:
    pair_comp = next((p for p in pair_comps if p["query_language"] == ql and p["passage_language"] == "eng"), None)
    if pair_comp:
        print(f"{ql} -> eng    | {pair_comp['Recall@10_baseline']:<10.4f} | {pair_comp['Recall@10_finetuned']:<10.4f} | "
              f"{pair_comp['Recall@10_abs_delta']:<+10.4f}")

# ------------------------------------------------------------
# 6. STRONGEST AND WEAKEST CROSS-LANGUAGE PAIRS (POST-FINETUNING)
# ------------------------------------------------------------
cross_lang_post = sorted(cross_lang_pairs, key=lambda x: x["Recall@10_finetuned"], reverse=True)
strongest_cl = cross_lang_post[:5]
weakest_cl = cross_lang_post[-5:]

print("\n--- STRONGEST CROSS-LANGUAGE PAIRS POST-FINETUNING (Recall@10) ---")
for idx, p in enumerate(strongest_cl, 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Finetuned={p['Recall@10_finetuned']:.4f}, Baseline={p['Recall@10_baseline']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f}")

print("\n--- WEAKEST CROSS-LANGUAGE PAIRS POST-FINETUNING (Recall@10) ---")
for idx, p in enumerate(reversed(weakest_cl), 1):
    print(f"{idx:2d}. {p['query_language']} -> {p['passage_language']} ({p['relation_type']}): "
          f"Finetuned={p['Recall@10_finetuned']:.4f}, Baseline={p['Recall@10_baseline']:.4f}, "
          f"Delta={p['Recall@10_abs_delta']:+.4f}")

# ------------------------------------------------------------
# 7. IMPACT ANALYSIS
# ------------------------------------------------------------
print("\n--- IMPACT ANALYSIS SUMMARY ---")
print(f"Overall Mean Recall@10: Baseline={overall_means['Recall@10_mean_baseline']:.4f}, "
      f"Finetuned={overall_means['Recall@10_mean_finetuned']:.4f}, "
      f"Delta={overall_means['Recall@10_mean_abs_delta']:+.4f}")

print(f"Same-Language Mean Recall@10: Baseline={same_lang_means['Recall@10_mean_baseline']:.4f}, "
      f"Finetuned={same_lang_means['Recall@10_mean_finetuned']:.4f}, "
      f"Delta={same_lang_means['Recall@10_mean_abs_delta']:+.4f}")

print(f"Cross-Language Mean Recall@10: Baseline={cross_lang_means['Recall@10_mean_baseline']:.4f}, "
      f"Finetuned={cross_lang_means['Recall@10_mean_finetuned']:.4f}, "
      f"Delta={cross_lang_means['Recall@10_mean_abs_delta']:+.4f}")

print("\nConclusion: Fine-tuning primarily improves same-language, cross-language, both, or neither?")
# We determine it from the delta numbers
sl_delta = same_lang_means['Recall@10_mean_abs_delta']
cl_delta = cross_lang_means['Recall@10_mean_abs_delta']
if sl_delta > 0.05 and cl_delta > 0.05:
    conclusion = "Both same-language and cross-language retrieval improved significantly (both)."
elif sl_delta > 0.05:
    conclusion = "Primarily same-language retrieval improved, cross-language is relatively flat."
elif cl_delta > 0.05:
    conclusion = "Primarily cross-language retrieval improved, same-language is relatively flat."
else:
    conclusion = "Neither same-language nor cross-language retrieval improved substantially."
print(conclusion)

print("\n" + "=" * 90)
print("MSMARCO-XI REGRESSION ANALYSIS COMPLETED")
print("=" * 90)
sys.exit(0)
