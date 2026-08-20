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
RESULTS_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results"
BASELINE_FILE = RESULTS_DIR / "baseline_snapshot" / "dense_results.json"
BM25_FILE = RESULTS_DIR / "baseline_snapshot" / "bm25_results.json"
FINETUNED_FILE = RESULTS_DIR / "finetuned_full" / "dense_results.json"

OUTPUT_JSON = RESULTS_DIR / "finetuned_full" / "language_analysis.json"
OUTPUT_MD = RESULTS_DIR / "finetuned_full" / "language_analysis.md"

QUERY_LANGUAGES = [
    "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

PASSAGE_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]

print("=" * 90)
print("MSMARCO-XI STAGE 2 — DETAILED LANGUAGE ANALYSIS")
print("=" * 90)

# Check existence
for p in [BASELINE_FILE, BM25_FILE, FINETUNED_FILE]:
    if not p.exists():
        print(f"ERROR: Required file missing: {p}")
        sys.exit(1)

# Load datasets
with open(BASELINE_FILE, "r", encoding="utf-8") as f:
    baseline_data = json.load(f)

with open(BM25_FILE, "r", encoding="utf-8") as f:
    bm25_manifest = json.load(f)
bm25_results = bm25_manifest["results"]

with open(FINETUNED_FILE, "r", encoding="utf-8") as f:
    finetuned_manifest = json.load(f)
if isinstance(finetuned_manifest, dict) and "results" in finetuned_manifest:
    finetuned_results = finetuned_manifest["results"]
else:
    finetuned_results = finetuned_manifest

# Create lookup maps
baseline_map = {(r["query_language"], r["passage_language"]): r for r in baseline_data}
bm25_map = {r["query_language"]: r for r in bm25_results}
finetuned_map = {(r["query_language"], r["passage_language"]): r for r in finetuned_results}

# 1. Compute Pair differences and values
pairs_analysis = []
for ql in QUERY_LANGUAGES:
    for pl in PASSAGE_LANGUAGES:
        base_r = baseline_map.get((ql, pl))
        ft_r = finetuned_map.get((ql, pl))
        
        if not base_r or not ft_r:
            continue
            
        diff = {}
        for m in metrics:
            b_val = base_r[m]
            f_val = ft_r[m]
            abs_delta = f_val - b_val
            rel_change = (abs_delta / b_val * 100) if b_val > 0.0 else (0.0 if abs_delta == 0.0 else float('inf'))
            diff[m] = {
                "baseline": b_val,
                "finetuned": f_val,
                "abs_delta": abs_delta,
                "rel_change": rel_change
            }
            
        pairs_analysis.append({
            "query_language": ql,
            "passage_language": pl,
            "relation_type": "same_language" if ql == pl else "cross_language",
            "evaluated_queries": ft_r["evaluated_queries"],
            "skipped_queries": ft_r["skipped_queries"],
            "metrics": diff
        })

# 2. Overall, Same-language, Cross-language averages
def compute_average(pairs):
    avg = {}
    if not pairs:
        return avg
    for m in metrics:
        b_val = sum(p["metrics"][m]["baseline"] for p in pairs) / len(pairs)
        f_val = sum(p["metrics"][m]["finetuned"] for p in pairs) / len(pairs)
        abs_delta = f_val - b_val
        rel_change = (abs_delta / b_val * 100) if b_val > 0.0 else (0.0 if abs_delta == 0.0 else float('inf'))
        avg[m] = {
            "baseline": b_val,
            "finetuned": f_val,
            "abs_delta": abs_delta,
            "rel_change": rel_change
        }
    return avg

overall_avg = compute_average(pairs_analysis)
same_lang_pairs = [p for p in pairs_analysis if p["relation_type"] == "same_language"]
same_lang_avg = compute_average(same_lang_pairs)
cross_lang_pairs = [p for p in pairs_analysis if p["relation_type"] == "cross_language"]
cross_lang_avg = compute_average(cross_lang_pairs)

# 3. Per-Query-Language Averages
query_lang_avgs = {}
for ql in QUERY_LANGUAGES:
    ql_pairs = [p for p in pairs_analysis if p["query_language"] == ql]
    query_lang_avgs[ql] = compute_average(ql_pairs)

# 4. Per-Passage-Language Averages
passage_lang_avgs = {}
for pl in PASSAGE_LANGUAGES:
    pl_pairs = [p for p in pairs_analysis if p["passage_language"] == pl]
    passage_lang_avgs[pl] = compute_average(pl_pairs)

# 5. Best 10 Pairs (Recall@10 fine-tuned)
best_10_pairs = sorted(pairs_analysis, key=lambda x: x["metrics"]["Recall@10"]["finetuned"], reverse=True)[:10]

# 6. Worst 10 Pairs (Recall@10 fine-tuned)
worst_10_pairs = sorted(pairs_analysis, key=lambda x: x["metrics"]["Recall@10"]["finetuned"])[:10]

# 7. Largest improvements over baseline (Recall@10 abs_delta)
largest_improvements = sorted(pairs_analysis, key=lambda x: x["metrics"]["Recall@10"]["abs_delta"], reverse=True)[:10]

# 8. Smallest improvements (Recall@10 abs_delta >= 0, sorted ascending)
improvements_only = [p for p in pairs_analysis if p["metrics"]["Recall@10"]["abs_delta"] >= 0.0]
smallest_improvements = sorted(improvements_only, key=lambda x: x["metrics"]["Recall@10"]["abs_delta"])[:10]

# 9. Regressions (Recall@10 abs_delta < 0)
regressions = sorted([p for p in pairs_analysis if p["metrics"]["Recall@10"]["abs_delta"] < -1e-6], key=lambda x: x["metrics"]["Recall@10"]["abs_delta"])

# 10. BM25 same-language comparison
bm25_comparison = {}
for ql in QUERY_LANGUAGES:
    bm_r10 = bm25_map[ql]["Recall@10"]
    pair = next(p for p in same_lang_pairs if p["query_language"] == ql)
    ft_r10 = pair["metrics"]["Recall@10"]["finetuned"]
    base_r10 = pair["metrics"]["Recall@10"]["baseline"]
    
    bm25_comparison[ql] = {
        "BM25_Recall@10": bm_r10,
        "Baseline_Recall@10": base_r10,
        "Finetuned_Recall@10": ft_r10,
        "ft_vs_bm25_delta": ft_r10 - bm_r10,
        "beats_bm25": ft_r10 > bm_r10,
        "closes_gap": ft_r10 > base_r10 and ft_r10 <= bm_r10
    }

# 11. English-target performance for every query language
english_targets = {}
for ql in QUERY_LANGUAGES:
    pair = next(p for p in pairs_analysis if p["query_language"] == ql and p["passage_language"] == "eng")
    english_targets[ql] = {m: pair["metrics"][m] for m in metrics}

# 12. Language-Specific Diagonals
diagonals = {}
for ql in QUERY_LANGUAGES:
    pair = next(p for p in same_lang_pairs if p["query_language"] == ql)
    diagonals[ql] = {m: pair["metrics"][m] for m in metrics}

# JSON Structure
analysis_manifest = {
    "overall_averages": overall_avg,
    "same_language_averages": same_lang_avg,
    "cross_language_averages": cross_lang_avg,
    "per_query_language_averages": query_lang_avgs,
    "per_passage_language_averages": passage_lang_avgs,
    "best_10_pairs": best_10_pairs,
    "worst_10_pairs": worst_10_pairs,
    "largest_improvements": largest_improvements,
    "smallest_improvements": smallest_improvements,
    "regressions": regressions,
    "bm25_same_language_comparison": bm25_comparison,
    "english_target_performance": english_targets,
    "same_language_diagonals": diagonals,
    "pairs_analysis": pairs_analysis
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(analysis_manifest, f, ensure_ascii=False, indent=2)
print(f"Saved JSON performance analysis to {OUTPUT_JSON}")

# Generate Markdown Report
md_content = []
md_content.append("# Detailed Language Performance Analysis")
md_content.append("\nThis report provides a granular examination of the retriever metrics across all 182 language pairs.")

# 1. Overall Aggregates
md_content.append("\n## 1. Overall Metric Averages")
md_content.append("\n| Subset | Metric | Baseline | Fine-Tuned | Absolute Delta | Relative Change |")
md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
for name, dataset in [("Overall (182 pairs)", overall_avg), ("Same-Language (13 pairs)", same_lang_avg), ("Cross-Language (169 pairs)", cross_lang_avg)]:
    for m in metrics:
        b = dataset[m]["baseline"]
        f = dataset[m]["finetuned"]
        d = dataset[m]["abs_delta"]
        r = dataset[m]["rel_change"]
        md_content.append(f"| {name} | {m} | {b:.4f} | {f:.4f} | {d:+.4f} | {r:+.1f}% |")

# 2. Same-Language Diagonals
md_content.append("\n## 2. Same-Language Diagonals (Recall@10)")
md_content.append("\n| Language | Baseline R@10 | Fine-Tuned R@10 | Delta | BM25 R@10 | Beats BM25? |")
md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
for ql in QUERY_LANGUAGES:
    c = bm25_comparison[ql]
    md_content.append(
        f"| {ql.upper()} | {c['Baseline_Recall@10']:.4f} | {c['Finetuned_Recall@10']:.4f} | "
        f"{c['ft_vs_bm25_delta']:+.4f} (vs BM25) | {c['BM25_Recall@10']:.4f} | {'Yes' if c['beats_bm25'] else 'No'} |"
    )

# 3. Best 10 Pairs
md_content.append("\n## 3. Best 10 Language Pairs (Recall@10)")
md_content.append("\n| Rank | Query Lang | Passage Lang | Relation Type | Baseline R@10 | Fine-Tuned R@10 | Delta |")
md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
for idx, p in enumerate(best_10_pairs, 1):
    m_r10 = p["metrics"]["Recall@10"]
    md_content.append(
        f"| {idx} | {p['query_language'].upper()} | {p['passage_language'].upper()} | "
        f"{p['relation_type']} | {m_r10['baseline']:.4f} | {m_r10['finetuned']:.4f} | {m_r10['abs_delta']:+.4f} |"
    )

# 4. Worst 10 Pairs
md_content.append("\n## 4. Worst 10 Language Pairs (Recall@10)")
md_content.append("\n| Rank | Query Lang | Passage Lang | Relation Type | Baseline R@10 | Fine-Tuned R@10 | Delta |")
md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
for idx, p in enumerate(worst_10_pairs, 1):
    m_r10 = p["metrics"]["Recall@10"]
    md_content.append(
        f"| {idx} | {p['query_language'].upper()} | {p['passage_language'].upper()} | "
        f"{p['relation_type']} | {m_r10['baseline']:.4f} | {m_r10['finetuned']:.4f} | {m_r10['abs_delta']:+.4f} |"
    )

# 5. Largest Improvements
md_content.append("\n## 5. Largest Improvements over Baseline (Recall@10)")
md_content.append("\n| Rank | Query Lang | Passage Lang | Relation Type | Baseline R@10 | Fine-Tuned R@10 | Delta |")
md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
for idx, p in enumerate(largest_improvements, 1):
    m_r10 = p["metrics"]["Recall@10"]
    md_content.append(
        f"| {idx} | {p['query_language'].upper()} | {p['passage_language'].upper()} | "
        f"{p['relation_type']} | {m_r10['baseline']:.4f} | {m_r10['finetuned']:.4f} | {m_r10['abs_delta']:+.4f} |"
    )

# 6. Regressions
md_content.append("\n## 6. Performance Regressions (Recall@10)")
if regressions:
    md_content.append("\n| Query Lang | Passage Lang | Relation Type | Baseline R@10 | Fine-Tuned R@10 | Delta |")
    md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
    for p in regressions:
        m_r10 = p["metrics"]["Recall@10"]
        md_content.append(
            f"| {p['query_language'].upper()} | {p['passage_language'].upper()} | "
            f"{p['relation_type']} | {m_r10['baseline']:.4f} | {m_r10['finetuned']:.4f} | {m_r10['abs_delta']:+.4f} |"
        )
else:
    md_content.append("\n*No performance regressions detected.*")

# 7. Query-to-English Alignment
md_content.append("\n## 7. Query-to-English Alignment (passage = eng)")
md_content.append("\n| Query Lang | Baseline R@10 | Fine-Tuned R@10 | Delta | Baseline nDCG@10 | Fine-Tuned nDCG@10 |")
md_content.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
for ql in QUERY_LANGUAGES:
    e = english_targets[ql]
    md_content.append(
        f"| {ql.upper()} | {e['Recall@10']['baseline']:.4f} | {e['Recall@10']['finetuned']:.4f} | "
        f"{e['Recall@10']['abs_delta']:+.4f} | {e['nDCG@10']['baseline']:.4f} | {e['nDCG@10']['finetuned']:.4f} |"
    )

# Save markdown output
with open(OUTPUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(md_content))
print(f"Saved Markdown performance analysis report to {OUTPUT_MD}")

print("\n" + "=" * 90)
print("MSMARCO-XI LANGUAGE PERFORMANCE ANALYSIS COMPLETED")
print("=" * 90)
sys.exit(0)
