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
PLOTS_DIR = RESULTS_DIR / "plots"

DENSE_FILE = RESULTS_DIR / "dense_results.json"
BM25_FILE = RESULTS_DIR / "bm25_results.json"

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
print("MSMARCO-XI RETRIEVAL MATRICES PLOTTING")
print("=" * 90)

# Ensure plots directory exists
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# Check results exist
if not DENSE_FILE.exists() or not BM25_FILE.exists():
    print("ERROR: Missing result files. Run baseline runs first.")
    sys.exit(1)

# Load data
with open(DENSE_FILE, "r", encoding="utf-8") as f:
    dense_results = json.load(f)

with open(BM25_FILE, "r", encoding="utf-8") as f:
    bm25_manifest = json.load(f)
bm25_results = bm25_manifest["results"]

# Map BM25 for easy lookup
bm25_map = {r["query_language"]: r for r in bm25_results}

# Set font sizes for clarity
plt.rcParams.update({"font.size": 10})

# ============================================================
# 1. PLOT HEATMAPS FOR ALL DENSE METRICS
# ============================================================

metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]

for m in metrics:
    # Construct NumPy matrix
    matrix_data = np.zeros((len(QUERY_LANGUAGES), len(PASSAGE_LANGUAGES)))
    for r in dense_results:
        ql = r["query_language"]
        pl = r["passage_language"]
        row_idx = QUERY_LANGUAGES.index(ql)
        col_idx = PASSAGE_LANGUAGES.index(pl)
        matrix_data[row_idx, col_idx] = r[m]

    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Plot heatmap
    im = ax.imshow(matrix_data, cmap="Blues", vmin=0.0, vmax=1.0)
    
    # Add colorbar
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.ax.set_ylabel(m, rotation=-90, va="bottom")

    # Set ticks and labels
    ax.set_xticks(np.arange(len(PASSAGE_LANGUAGES)))
    ax.set_yticks(np.arange(len(QUERY_LANGUAGES)))
    ax.set_xticklabels(PASSAGE_LANGUAGES)
    ax.set_yticklabels(QUERY_LANGUAGES)

    # Rotate the tick labels and set their alignment
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Add text annotations in each cell
    for i in range(len(QUERY_LANGUAGES)):
        for j in range(len(PASSAGE_LANGUAGES)):
            val = matrix_data[i, j]
            # Use white text for dark cells, black for light cells
            text_color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title(f"Dense Multilingual Retrieval Matrix ({m})")
    ax.set_xlabel("Passage Language")
    ax.set_ylabel("Query Language")
    fig.tight_layout()

    plot_path = PLOTS_DIR / f"dense_matrix_{m.lower().replace('@', '')}.png"
    plt.savefig(plot_path, dpi=300)
    print(f"Saved heatmap plot to {plot_path}")
    plt.close()

# ============================================================
# 2. SAME-LANGUAGE DENSE VS BM25 COMPARISON PLOT
# ============================================================

languages = QUERY_LANGUAGES
dense_vals = []
bm25_vals = []

for lang in languages:
    dense_r = next(
        r for r in dense_results if r["query_language"] == lang and r["passage_language"] == lang
    )
    dense_vals.append(dense_r["Recall@10"])
    bm25_vals.append(bm25_map[lang]["Recall@10"])

x = np.arange(len(languages))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 6))
rects1 = ax.bar(x - width/2, dense_vals, width, label="Dense (mpnet)", color="#1f77b4")
rects2 = ax.bar(x + width/2, bm25_vals, width, label="Lexical (BM25)", color="#ff7f0e")

ax.set_ylabel("Recall@10")
ax.set_title("Same-Language Retrieval: Dense vs BM25 (Recall@10)")
ax.set_xticks(x)
ax.set_xticklabels(languages)
ax.legend()
ax.set_ylim(0.0, 1.0)
fig.tight_layout()

comp_plot_path = PLOTS_DIR / "same_language_dense_vs_bm25_recall10.png"
plt.savefig(comp_plot_path, dpi=300)
print(f"Saved comparison plot to {comp_plot_path}")
plt.close()

# ============================================================
# 3. AVERAGE PERFORMANCE BY QUERY LANGUAGE (Recall@10)
# ============================================================

avg_by_ql = []
for ql in QUERY_LANGUAGES:
    ql_results = [r for r in dense_results if r["query_language"] == ql]
    avg_r10 = sum(r["Recall@10"] for r in ql_results) / len(ql_results)
    avg_by_ql.append(avg_r10)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(QUERY_LANGUAGES, avg_by_ql, color="#2ca02c")
ax.set_ylabel("Average Recall@10")
ax.set_title("Average Dense Retrieval Performance by Source Query Language")
ax.set_ylim(0.0, 1.0)
fig.tight_layout()

ql_plot_path = PLOTS_DIR / "average_by_query_lang_recall10.png"
plt.savefig(ql_plot_path, dpi=300)
print(f"Saved average query language plot to {ql_plot_path}")
plt.close()

# ============================================================
# 4. AVERAGE PERFORMANCE BY PASSAGE LANGUAGE (Recall@10)
# ============================================================

avg_by_pl = []
for pl in PASSAGE_LANGUAGES:
    pl_results = [r for r in dense_results if r["passage_language"] == pl]
    avg_r10 = sum(r["Recall@10"] for r in pl_results) / len(pl_results)
    avg_by_pl.append(avg_r10)

fig, ax = plt.subplots(figsize=(10, 5))
ax.bar(PASSAGE_LANGUAGES, avg_by_pl, color="#d62728")
ax.set_ylabel("Average Recall@10")
ax.set_title("Average Dense Retrieval Performance by Target Passage Language")
ax.set_ylim(0.0, 1.0)
fig.tight_layout()

pl_plot_path = PLOTS_DIR / "average_by_passage_lang_recall10.png"
plt.savefig(pl_plot_path, dpi=300)
print(f"Saved average passage language plot to {pl_plot_path}")
plt.close()

print("\n" + "=" * 90)
print("PLOTTING MATRIX PLOTS AND COMPARISONS COMPLETED")
print("=" * 90)
