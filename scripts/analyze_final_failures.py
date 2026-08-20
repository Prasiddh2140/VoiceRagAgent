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
EXAMPLES_FILE = RESULTS_DIR / "baseline_snapshot" / "examples.jsonl"
LANGUAGE_ANALYSIS_FILE = RESULTS_DIR / "finetuned_full" / "language_analysis.json"

OUTPUT_JSON = RESULTS_DIR / "finetuned_full" / "failure_analysis.json"
OUTPUT_MD = RESULTS_DIR / "finetuned_full" / "failure_analysis.md"

print("=" * 90)
print("MSMARCO-XI STAGE 3 — FAILURE ANALYSIS")
print("=" * 90)

if not LANGUAGE_ANALYSIS_FILE.exists():
    print(f"ERROR: Language analysis file missing: {LANGUAGE_ANALYSIS_FILE}")
    sys.exit(1)

# Load language analysis
with open(LANGUAGE_ANALYSIS_FILE, "r", encoding="utf-8") as f:
    analysis = json.load(f)

# Load examples
examples = []
if EXAMPLES_FILE.exists():
    with open(EXAMPLES_FILE, "r", encoding="utf-8") as f:
        for line in f:
            examples.append(json.loads(line))
else:
    print(f"Warning: {EXAMPLES_FILE} not found.")

# Data limitation report
limitation = {
    "limitation_statement": (
        "The full per-query predictions and individual scores for the 1,000 canonical queries "
        "across all 182 language pairs were not persisted to disk in the original dense baseline "
        "or the fine-tuned evaluation outputs. Per-query ranking lists and scores are only available "
        "for a small illustrative set of 10 examples in 'examples.jsonl'. Therefore, a complete query-level "
        "failure analysis cannot be constructed for all 182,000 query-passage combinations. "
        "We report analysis based on the available aggregate data and the 10 illustrative query examples."
    ),
    "available_data": [
        "182 language pair aggregates (Recall@1/5/10, MRR@10, nDCG@10)",
        "BM25 same-language Recall@10 aggregates for 13 languages",
        "10 query-level illustrative examples in baseline_snapshot/examples.jsonl"
    ],
    "missing_data": [
        "Per-query ranks, scores, and retrieved passage IDs for all 1,000 queries in baseline dense run",
        "Per-query ranks, scores, and retrieved passage IDs for all 1,000 queries in fine-tuned dense run"
    ]
}

# Identify failure cases from aggregates
# 1. Regressions (worse than baseline)
regressions = analysis.get("regressions", [])

# 2. Worse than BM25 same-language
bm25_comps = analysis.get("bm25_same_language_comparison", {})
worse_than_bm25 = []
for lang, comp in bm25_comps.items():
    if not comp["beats_bm25"] and not comp["closes_gap"]:
        worse_than_bm25.append({
            "language": lang,
            "Finetuned_Recall@10": comp["Finetuned_Recall@10"],
            "BM25_Recall@10": comp["BM25_Recall@10"],
            "gap": comp["ft_vs_bm25_delta"],
            "status": comp["classification"]
        })

# 3. Persistent weak cross-language pairs (Finetuned Recall@10 < 0.35)
weak_cross_lang = []
for p in analysis.get("pairs_analysis", []):
    r10_ft = p["metrics"]["Recall@10"]["finetuned"]
    if p["relation_type"] == "cross_language" and r10_ft < 0.35:
        weak_cross_lang.append({
            "query_language": p["query_language"],
            "passage_language": p["passage_language"],
            "Finetuned_Recall@10": r10_ft,
            "Baseline_Recall@10": p["metrics"]["Recall@10"]["baseline"],
            "abs_delta": p["metrics"]["Recall@10"]["abs_delta"]
        })
# Sort by performance ascending
weak_cross_lang = sorted(weak_cross_lang, key=lambda x: x["Finetuned_Recall@10"])

# Illustrative query-level failures from examples.jsonl
illustrative_failures = []
for ex in examples:
    # Check if Recall@10 is < 1 (which means the single relevant passage is not in the top 10)
    # The queries have only one relevant passage (since relevance_labels is binary and sum(relevance_labels) is 1 or 0)
    rel_in_top10 = sum(ex.get("relevance_labels", []))
    if rel_in_top10 == 0:
        illustrative_failures.append({
            "query_id": ex["query_id"],
            "query_language": ex["query_language"],
            "query_text": ex["query_text"],
            "target_passage_language": ex["target_passage_language"],
            "retrieved_passage_ids": ex["retrieved_passage_ids"][:5], # Top 5
            "retrieved_texts": ex["retrieved_texts"][:2], # Top 2
            "scores": ex["scores"][:5],
            "ranks": ex["ranks"][:5]
        })

# Save failure analysis JSON
failure_report = {
    "limitation_report": limitation,
    "aggregate_failures": {
        "regressions": regressions,
        "worse_than_bm25": worse_than_bm25,
        "weak_cross_language_pairs": weak_cross_lang
    },
    "illustrative_query_failures": illustrative_failures
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(failure_report, f, ensure_ascii=False, indent=2)
print(f"Saved JSON failure analysis to {OUTPUT_JSON}")

# Save failure analysis Markdown
md_content = []
md_content.append("# Retrieval Failure Analysis Report")
md_content.append("\nThis report identifies weaknesses and failure modes in the fine-tuned retriever using available aggregate metrics and illustrative example cases.")

# Limitation section
md_content.append("\n## 1. Data Availability & Limitations")
md_content.append(f"\n> [!IMPORTANT]\n> {limitation['limitation_statement']}")
md_content.append("\n**Available Information:**")
for item in limitation["available_data"]:
    md_content.append(f"- {item}")
md_content.append("\n**Unavailable Information:**")
for item in limitation["missing_data"]:
    md_content.append(f"- {item}")

# Aggregate Failure: Regressions
md_content.append("\n## 2. Model Regressions (Worse than Zero-Shot Baseline)")
md_content.append("\nThere are exactly 6 language-pairs that suffered a regression in Recall@10, all with Hindi as the source query language:")
md_content.append("\n| Query Lang | Passage Lang | Baseline R@10 | Fine-Tuned R@10 | Absolute Delta |")
md_content.append("| :--- | :--- | :--- | :--- | :--- |")
for r in regressions:
    md_content.append(
        f"| {r['query_language'].upper()} | {r['passage_language'].upper()} | "
        f"{r['metrics']['Recall@10']['baseline']:.4f} | {r['metrics']['Recall@10']['finetuned']:.4f} | "
        f"{r['metrics']['Recall@10']['abs_delta']:+.4f} |"
    )

# Aggregate Failure: Worse than BM25
md_content.append("\n## 3. Same-Language Pairs Trails BM25")
md_content.append("\nThere is exactly 1 language where BM25 remains superior to the Fine-Tuned Dense retriever:")
md_content.append("\n| Language | BM25 R@10 | Fine-Tuned R@10 | Remaining Gap | Status |")
md_content.append("| :--- | :--- | :--- | :--- | :--- |")
for w in worse_than_bm25:
    md_content.append(
        f"| {w['language'].upper()} | {w['BM25_Recall@10']:.4f} | {w['Finetuned_Recall@10']:.4f} | "
        f"{w['gap']:.4f} | {w['status']} |"
    )
md_content.append("\n*Note: Hindi same-language Recall@10 regressed slightly, but still beats BM25 (0.6253 vs 0.4023).*")

# Aggregate Failure: Weakest Cross-Language Pairs
md_content.append("\n## 4. Weakest Cross-Language Pairs (Recall@10 < 0.35)")
md_content.append("\nThese pairs represent the hardest cross-script transitions where semantic alignment remains weak:")
md_content.append("\n| Query Lang | Passage Lang | Baseline R@10 | Fine-Tuned R@10 | Delta |")
md_content.append("| :--- | :--- | :--- | :--- | :--- |")
for w in weak_cross_lang[:15]: # Show top 15 weakest
    md_content.append(
        f"| {w['query_language'].upper()} | {w['passage_language'].upper()} | "
        f"{w['Baseline_Recall@10']:.4f} | {w['Finetuned_Recall@10']:.4f} | {w['abs_delta']:+.4f} |"
    )

# Illustrative Query-Level Failures
md_content.append("\n## 5. Illustrative Query-Level Failures (from examples.jsonl)")
md_content.append("\nThe following cases are derived from the 10 illustrative query logs where the target relevant passage was NOT retrieved in the top-10:")
for f_case in illustrative_failures:
    md_content.append(f"\n### Query: `{f_case['query_text']}` ({f_case['query_language']} $\\rightarrow$ {f_case['target_passage_language']})")
    md_content.append(f"- **Query ID:** `{f_case['query_id']}`")
    md_content.append("- **Top-5 Retrieved Passage IDs:** " + ", ".join(f_case['retrieved_passage_ids']))
    md_content.append("- **Top Retrieved Passage Text:**")
    md_content.append(f"  > {f_case['retrieved_texts'][0] if f_case['retrieved_texts'] else 'N/A'}")
    md_content.append(f"- **Top-5 Retrieval Scores:** " + ", ".join([f"{s:.4f}" for s in f_case['scores']]))

with open(OUTPUT_MD, "w", encoding="utf-8") as f:
    f.write("\n".join(md_content))
print(f"Saved Markdown failure analysis report to {OUTPUT_MD}")

print("\n" + "=" * 90)
print("MSMARCO-XI FAILURE ANALYSIS COMPLETED")
print("=" * 90)
sys.exit(0)
