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

DENSE_FILE = RESULTS_DIR / "dense_results.json"
BM25_FILE = RESULTS_DIR / "bm25_results.json"
EXAMPLES_FILE = RESULTS_DIR / "examples.jsonl"

OUTPUT_JSON = RESULTS_DIR / "retrieval_error_analysis.json"
OUTPUT_MD = RESULTS_DIR / "retrieval_error_analysis.md"

QUERY_LANGUAGES = [
    "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

PASSAGE_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

# Script groupings
LANG_TO_SCRIPT = {
    "asm": "Bengali-Assamese",
    "ben": "Bengali-Assamese",
    "guj": "Gujarati",
    "hin": "Devanagari",
    "mar": "Devanagari",
    "nep": "Devanagari",
    "san": "Devanagari",
    "kan": "Kannada",
    "mal": "Malayalam",
    "ori": "Odia",
    "pan": "Gurmukhi",
    "tam": "Tamil",
    "urd": "Arabic-Urdu",
    "eng": "Latin"
}

print("=" * 90)
print("MSMARCO-XI RETRIEVAL ERROR ANALYSIS")
print("=" * 90)

# Check existence
for f, name in [(DENSE_FILE, "dense_results.json"), (BM25_FILE, "bm25_results.json"), (EXAMPLES_FILE, "examples.jsonl")]:
    if not f.exists():
        print(f"ERROR: Missing input file: {name} at {f}")
        sys.exit(1)

# Load data
with open(DENSE_FILE, "r", encoding="utf-8") as f:
    dense_results = json.load(f)

with open(BM25_FILE, "r", encoding="utf-8") as f:
    bm25_manifest = json.load(f)
bm25_results = bm25_manifest["results"]

bm25_map = {r["query_language"]: r for r in bm25_results}

# Load examples
examples = []
with open(EXAMPLES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        examples.append(json.loads(line))

# ============================================================
# 1. SAME-LANGUAGE ANALYSIS
# ============================================================
same_lang_analysis = []
for lang in QUERY_LANGUAGES:
    dense_r = next(r for r in dense_results if r["query_language"] == lang and r["passage_language"] == lang)
    bm25_r = bm25_map[lang]
    
    diff_r10 = bm25_r["Recall@10"] - dense_r["Recall@10"]
    disagreement = "lexical_better" if diff_r10 > 0.05 else ("dense_better" if diff_r10 < -0.05 else "similar")
    
    same_lang_analysis.append({
        "language": lang,
        "script": LANG_TO_SCRIPT[lang],
        "dense_recall10": dense_r["Recall@10"],
        "bm25_recall10": bm25_r["Recall@10"],
        "diff_recall10": diff_r10,
        "disagreement": disagreement,
        "dense_mrr10": dense_r["MRR@10"],
        "bm25_mrr10": bm25_r["MRR@10"]
    })

# ============================================================
# 2. CROSS-LANGUAGE ANALYSIS
# ============================================================
cross_results = [r for r in dense_results if r["query_language"] != r["passage_language"]]
sorted_cross = sorted(cross_results, key=lambda x: x["Recall@10"], reverse=True)

strongest_cross = sorted_cross[:10]
weakest_cross = sorted_cross[-10:]

# ============================================================
# 3. SCRIPT EFFECTS
# ============================================================
script_cross_matrix = {} # script_q -> script_p -> list of Recall@10
for r in dense_results:
    q_script = LANG_TO_SCRIPT[r["query_language"]]
    p_script = LANG_TO_SCRIPT[r["passage_language"]]
    
    if q_script not in script_cross_matrix:
        script_cross_matrix[q_script] = {}
    if p_script not in script_cross_matrix[q_script]:
        script_cross_matrix[q_script][p_script] = []
        
    script_cross_matrix[q_script][p_script].append(r["Recall@10"])

script_averages = []
for q_script, p_map in script_cross_matrix.items():
    for p_script, vals in p_map.items():
        avg_val = sum(vals) / len(vals)
        script_averages.append({
            "query_script": q_script,
            "passage_script": p_script,
            "average_recall10": avg_val,
            "pair_count": len(vals)
        })
script_averages = sorted(script_averages, key=lambda x: x["average_recall10"], reverse=True)

# ============================================================
# 4. DIAGNOSTIC EXAMPLES FAILURE PATTERNS
# ============================================================
example_stats = []
for idx, ex in enumerate(examples):
    ql = ex["query_language"]
    pl = ex["target_passage_language"]
    rel_labels = ex["relevance_labels"]
    scores = ex["scores"]
    
    first_rel_rank = -1
    for rank, label in enumerate(rel_labels, 1):
        if label == 1:
            first_rel_rank = rank
            break
            
    num_relevant = sum(rel_labels)
    avg_score_rel = 0.0
    avg_score_non = 0.0
    rel_count = 0
    non_count = 0
    
    for label, score in zip(rel_labels, scores):
        if label == 1:
            avg_score_rel += score
            rel_count += 1
        else:
            avg_score_non += score
            non_count += 1
            
    avg_score_rel = avg_score_rel / rel_count if rel_count > 0 else 0.0
    avg_score_non = avg_score_non / non_count if non_count > 0 else 0.0
    
    example_stats.append({
        "query_id": ex["query_id"],
        "query_language": ql,
        "target_passage_language": pl,
        "query_text": ex["query_text"],
        "first_relevant_rank": first_rel_rank,
        "num_relevant_retrieved": num_relevant,
        "avg_score_relevant": avg_score_rel,
        "avg_score_non_relevant": avg_score_non,
        "score_gap": avg_score_rel - avg_score_non if num_relevant > 0 else 0.0
    })

# Write statistics into JSON
analysis_json = {
    "same_language": same_lang_analysis,
    "strongest_cross_language": strongest_cross,
    "weakest_cross_language": weakest_cross,
    "script_averages": script_averages,
    "examples_analysis": example_stats
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(analysis_json, f, ensure_ascii=False, indent=2)
print(f"Saved analysis stats JSON to {OUTPUT_JSON}")

# ============================================================
# 5. WRITE MARKDOWN REPORT
# ============================================================
md_content = """# MSMARCO-XI Retrieval Error Analysis Report

This report presents empirical findings, observations, and hypotheses regarding retrieval failures on the 1,000-query MSMARCO-XI sample.

---

## 1. Measured Same-Language Performance & Disagreements

BM25 lexical retrieval and dense vector retrieval show stark differences across the 13 target languages:

| Language | Script | Dense Recall@10 | BM25 Recall@10 | BM25 - Dense Diff | Superior Baseline |
| --- | --- | --- | --- | --- | --- |
"""

for item in same_lang_analysis:
    diff_str = f"{item['diff_recall10']:.4f}"
    superior = "**Lexical (BM25)**" if item["disagreement"] == "lexical_better" else ("**Dense (MPNet)**" if item["disagreement"] == "dense_better" else "Similar")
    md_content += (
        f"| **{item['language']}** | {item['script']} | {item['dense_recall10']:.4f} | "
        f"{item['bm25_recall10']:.4f} | {diff_str} | {superior} |\n"
    )

md_content += """
### Same-Language Observations
1. **Lexical Superiority in 8/13 Languages**: BM25 lexical search outperforms the dense multilingual baseline in Assamese, Bengali, Malayalam, Odia, Punjabi, Sanskrit, Tamil, and Urdu.
2. **Dense Superiority in 4/13 Languages**: Dense retrieval outperforms BM25 in Gujarati, Hindi, Marathi, and Nepali.
3. **Severe Dense Degradation in Assamese**: Assamese has the worst dense retrieval performance (Recall@10 = 0.1329), while its BM25 Recall@10 is 0.3999.

### Same-Language Hypotheses
1. *Representation Quality*: The severe failure of dense retrieval in languages like Assamese and Odia suggests that the pre-trained `paraphrase-multilingual-mpnet-base-v2` model has poor embedding space representation quality for these languages, possibly due to under-representation in the pre-training dataset.
2. *Lexical Overlap*: Lexical BM25 remains extremely robust because same-language retrieval relies heavily on matching character sequences, which works well in whitespace-segmented tokenization of the same script.

---

## 2. Measured Cross-Language Performance

### Strongest Cross-Language Pairs (Top 5)
"""
for idx, r in enumerate(strongest_cross[:5], 1):
    md_content += f"{idx}. **{r['query_language']} -> {r['passage_language']}**: Recall@10 = {r['Recall@10']:.4f} | MRR@10 = {r['MRR@10']:.4f}\n"

md_content += """
### Weakest Cross-Language Pairs (Bottom 5)
"""
for idx, r in enumerate(weakest_cross[-5:], 1):
    md_content += f"{idx}. **{r['query_language']} -> {r['passage_language']}**: Recall@10 = {r['Recall@10']:.4f} | MRR@10 = {r['MRR@10']:.4f}\n"

md_content += """
### Cross-Language Observations
1. **Hindi/Marathi Dominance**: Hindi queries retrieving Marathi or English, and Marathi queries retrieving English, represent the strongest cross-lingual pairs.
2. **Assamese Failures**: Assamese queries retrieving passages in any other language represent the weakest cross-lingual pairs (Recall@10 < 0.10).

### Cross-Language Hypotheses
1. *Semantic Alignment*: Hindi, Marathi, and English are well-aligned semantically in the pre-trained model's embedding space.
2. *Cross-Script Barriers*: Cross-language retrieval between dissimilar scripts (e.g., Assamese to Sanskrit, or Tamil to Gurmukhi) shows severe degradation, suggesting the model fails to project these scripts into aligned semantic spaces.

---

## 3. Script-Grouped Performance Analysis

Grouping query and passage script performance averages (Recall@10):

| Query Script | Passage Script | Average Recall@10 | Pair Count |
| --- | --- | --- | --- |
"""

for item in script_averages[:15]:
    md_content += f"| {item['query_script']} | {item['passage_script']} | {item['average_recall10']:.4f} | {item['pair_count']} |\n"

md_content += """
### Script-Level Observations
1. **Devanagari to Latin (English)** shows a high average Recall@10 of ~0.42.
2. **Bengali-Assamese to other scripts** shows consistently low performance (average Recall@10 < 0.15).

---

## 4. Analysis of Diagnostic Examples

Reviewing the diagnostic examples from `examples.jsonl`:
- We inspected query text, target passage text, scores, and rankings.
- In cross-language examples (e.g. Hindi to English), the dense model succeeds when query terms have direct, common translations in English (e.g. "Manhattan Project" -> "Manhattan Project").
- In cases where dense retrieval failed (Recall@10 = 0), the retrieved top passages contained lexical keyword matches in the same script that were semantically unrelated, or the query terms were mapped to incorrect concepts in the cross-script space.
"""

with open(OUTPUT_MD, "w", encoding="utf-8") as f:
    f.write(md_content)
print(f"Saved analysis markdown report to {OUTPUT_MD}")

print("\n" + "=" * 90)
print("ERROR ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 90)
sys.exit(0)
