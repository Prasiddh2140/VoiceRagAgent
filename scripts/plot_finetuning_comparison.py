import json
from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np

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
PLOTS_DIR = RESULTS_DIR / "finetuned_full" / "plots"

QUERY_LANGUAGES = [
    "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

PASSAGE_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

print("=" * 90)
print("MSMARCO-XI FINE-TUNING COMPARISON PLOTTING")
print("=" * 90)

# Ensure plots directory exists
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Load data
if not BASELINE_FILE.exists() or not BM25_FILE.exists() or not FINETUNED_FILE.exists():
    print("ERROR: Missing result files.")
    sys.exit(1)

with open(BASELINE_FILE, "r", encoding="utf-8") as f:
    baseline_results = json.load(f)

with open(BM25_FILE, "r", encoding="utf-8") as f:
    bm25_manifest = json.load(f)
bm25_results = bm25_manifest["results"]
bm25_map = {r["query_language"]: r for r in bm25_results}

with open(FINETUNED_FILE, "r", encoding="utf-8") as f:
    finetuned_manifest = json.load(f)
if isinstance(finetuned_manifest, dict) and "results" in finetuned_manifest:
    finetuned_results = finetuned_manifest["results"]
else:
    finetuned_results = finetuned_manifest

# Set font sizes for clarity
plt.rcParams.update({"font.size": 10})

def make_heatmap(matrix_data, title, xlabel, ylabel, save_path, cmap="Blues", vmin=0.0, vmax=1.0, is_delta=False):
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(matrix_data, cmap=cmap, vmin=vmin, vmax=vmax)
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel(title.split("(")[-1].replace(")", "") if "(" in title else "Value", rotation=-90, va="bottom")

    ax.set_xticks(np.arange(len(PASSAGE_LANGUAGES)))
    ax.set_yticks(np.arange(len(QUERY_LANGUAGES)))
    ax.set_xticklabels(PASSAGE_LANGUAGES)
    ax.set_yticklabels(QUERY_LANGUAGES)

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate cell values
    for i in range(len(QUERY_LANGUAGES)):
        for j in range(len(PASSAGE_LANGUAGES)):
            val = matrix_data[i, j]
            # Select text color
            if is_delta:
                text_color = "white" if abs(val) > 0.15 else "black"
                text_val = f"{val:+.2f}"
            else:
                text_color = "white" if val > 0.55 else "black"
                text_val = f"{val:.2f}"
            ax.text(j, i, text_val, ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved heatmap to {save_path}")

# Construct matrices for heatmaps
baseline_matrices = {}
finetuned_matrices = {}
delta_matrices = {}

metrics_to_plot = ["Recall@10", "MRR@10", "nDCG@10"]

for m in metrics_to_plot:
    base_m = np.zeros((len(QUERY_LANGUAGES), len(PASSAGE_LANGUAGES)))
    ft_m = np.zeros((len(QUERY_LANGUAGES), len(PASSAGE_LANGUAGES)))
    
    # Map raw baseline and finetuned
    for r in baseline_results:
        ql = r["query_language"]
        pl = r["passage_language"]
        if ql in QUERY_LANGUAGES and pl in PASSAGE_LANGUAGES:
            base_m[QUERY_LANGUAGES.index(ql), PASSAGE_LANGUAGES.index(pl)] = r[m]
            
    for r in finetuned_results:
        ql = r["query_language"]
        pl = r["passage_language"]
        if ql in QUERY_LANGUAGES and pl in PASSAGE_LANGUAGES:
            ft_m[QUERY_LANGUAGES.index(ql), PASSAGE_LANGUAGES.index(pl)] = r[m]
            
    baseline_matrices[m] = base_m
    finetuned_matrices[m] = ft_m
    delta_matrices[m] = ft_m - base_m

# 1. Baseline Recall@10 Heatmap
make_heatmap(
    baseline_matrices["Recall@10"],
    "Baseline Dense Recall@10 Matrix",
    "Passage Language", "Query Language",
    PLOTS_DIR / "baseline_matrix_recall10.png",
    cmap="Blues", vmin=0.0, vmax=1.0
)

# 2. Fine-tuned Recall@10 Heatmap
make_heatmap(
    finetuned_matrices["Recall@10"],
    "Fine-Tuned Dense Recall@10 Matrix",
    "Passage Language", "Query Language",
    PLOTS_DIR / "finetuned_matrix_recall10.png",
    cmap="Blues", vmin=0.0, vmax=1.0
)

# 3. Recall@10 Delta Heatmap (diverging colormap)
# Find max delta to center around 0
max_delta_r10 = max(abs(delta_matrices["Recall@10"].min()), abs(delta_matrices["Recall@10"].max()))
make_heatmap(
    delta_matrices["Recall@10"],
    "Recall@10 Performance Delta (Fine-Tuned - Baseline)",
    "Passage Language", "Query Language",
    PLOTS_DIR / "delta_matrix_recall10.png",
    cmap="RdBu", vmin=-max_delta_r10, vmax=max_delta_r10, is_delta=True
)

# 4. Baseline MRR@10 Heatmap
make_heatmap(
    baseline_matrices["MRR@10"],
    "Baseline Dense MRR@10 Matrix",
    "Passage Language", "Query Language",
    PLOTS_DIR / "baseline_matrix_mrr10.png",
    cmap="Purples", vmin=0.0, vmax=1.0
)

# 5. Fine-tuned MRR@10 Heatmap
make_heatmap(
    finetuned_matrices["MRR@10"],
    "Fine-Tuned Dense MRR@10 Matrix",
    "Passage Language", "Query Language",
    PLOTS_DIR / "finetuned_matrix_mrr10.png",
    cmap="Purples", vmin=0.0, vmax=1.0
)

# 6. MRR@10 Delta Heatmap
max_delta_mrr10 = max(abs(delta_matrices["MRR@10"].min()), abs(delta_matrices["MRR@10"].max()))
make_heatmap(
    delta_matrices["MRR@10"],
    "MRR@10 Performance Delta (Fine-Tuned - Baseline)",
    "Passage Language", "Query Language",
    PLOTS_DIR / "delta_matrix_mrr10.png",
    cmap="RdBu", vmin=-max_delta_mrr10, vmax=max_delta_mrr10, is_delta=True
)

# 7. Baseline nDCG@10 Heatmap
make_heatmap(
    baseline_matrices["nDCG@10"],
    "Baseline Dense nDCG@10 Matrix",
    "Passage Language", "Query Language",
    PLOTS_DIR / "baseline_matrix_ndcg10.png",
    cmap="Oranges", vmin=0.0, vmax=1.0
)

# 8. Fine-tuned nDCG@10 Heatmap
make_heatmap(
    finetuned_matrices["nDCG@10"],
    "Fine-Tuned Dense nDCG@10 Matrix",
    "Passage Language", "Query Language",
    PLOTS_DIR / "finetuned_matrix_ndcg10.png",
    cmap="Oranges", vmin=0.0, vmax=1.0
)

# 9. Same-Language BM25 vs Original Dense vs Fine-Tuned Dense Chart (Recall@10)
languages = QUERY_LANGUAGES
dense_base_vals = []
dense_ft_vals = []
bm25_vals = []

for lang in languages:
    db = next(r for r in baseline_results if r["query_language"] == lang and r["passage_language"] == lang)
    df = next(r for r in finetuned_results if r["query_language"] == lang and r["passage_language"] == lang)
    dense_base_vals.append(db["Recall@10"])
    dense_ft_vals.append(df["Recall@10"])
    bm25_vals.append(bm25_map[lang]["Recall@10"])

x = np.arange(len(languages))
width = 0.25

fig, ax = plt.subplots(figsize=(12, 7))
rects1 = ax.bar(x - width, bm25_vals, width, label="Lexical (BM25)", color="#ff7f0e")
rects2 = ax.bar(x, dense_base_vals, width, label="Baseline Dense", color="#9467bd")
rects3 = ax.bar(x + width, dense_ft_vals, width, label="Fine-Tuned Dense", color="#1f77b4")

ax.set_ylabel("Recall@10")
ax.set_title("Same-Language Retrieval Comparison (Recall@10): BM25 vs Baseline vs Fine-Tuned")
ax.set_xticks(x)
ax.set_xticklabels(languages)
ax.legend()
ax.set_ylim(0.0, 1.0)
fig.tight_layout()

chart_path = PLOTS_DIR / "same_language_comparison_recall10.png"
plt.savefig(chart_path, dpi=300)
plt.close()
print(f"Saved same-language comparison chart to {chart_path}")

# 10. Same-Language Recall@10 Improvement Chart
improvement_vals = [dense_ft_vals[i] - dense_base_vals[i] for i in range(len(languages))]

fig, ax = plt.subplots(figsize=(11, 6))
# Color green for positive, red for negative (though all are positive except Hindi)
colors = ["#2ca02c" if val >= 0 else "#d62728" for val in improvement_vals]
rects = ax.bar(languages, improvement_vals, color=colors)

ax.set_ylabel("Recall@10 Delta (Fine-Tuned - Baseline)")
ax.set_title("Same-Language Recall@10 Improvement by Language")
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")

# Add values on top of bars
for rect in rects:
    height = rect.get_height()
    label_y = height + 0.01 if height >= 0 else height - 0.02
    ax.annotate(f"{height:+.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, label_y),
                xytext=(0, 3 if height >= 0 else -10),  # 3 or -10 points vertical offset
                textcoords="offset points",
                ha="center", va="bottom", fontsize=8)

ax.set_ylim(min(improvement_vals) - 0.05, max(improvement_vals) + 0.05)
fig.tight_layout()

improvement_path = PLOTS_DIR / "same_language_improvement_recall10.png"
plt.savefig(improvement_path, dpi=300)
plt.close()
print(f"Saved same-language improvement chart to {improvement_path}")

print("\n" + "=" * 90)
print("MSMARCO-XI PLOTTING MATRIX COMPARISONS COMPLETED")
print("=" * 90)
sys.exit(0)
