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
print("MSMARCO-XI RETRIEVAL BASELINE VALIDATOR")
print("=" * 90)

failed = False

# ============================================================
# 1. FILE EXISTENCE & JSON VALIDITY
# ============================================================

print("\n[1/5] Verifying result files existence and JSON format...")
if not DENSE_FILE.exists():
    print(f"ERROR: Dense results file missing at {DENSE_FILE}")
    sys.exit(1)
if not BM25_FILE.exists():
    print(f"ERROR: BM25 results file missing at {BM25_FILE}")
    sys.exit(1)

try:
    with open(DENSE_FILE, "r", encoding="utf-8") as f:
        dense_results = json.load(f)
    print("  dense_results.json is valid JSON.")
except Exception as e:
    print(f"ERROR: dense_results.json is invalid JSON: {e}")
    sys.exit(1)

try:
    with open(BM25_FILE, "r", encoding="utf-8") as f:
        bm25_manifest = json.load(f)
    print("  bm25_results.json is valid JSON.")
    bm25_results = bm25_manifest.get("results", [])
except Exception as e:
    print(f"ERROR: bm25_results.json is invalid JSON: {e}")
    sys.exit(1)

# ============================================================
# 2. DENSE BASELINE VALIDATION
# ============================================================

print("\n[2/5] Validating dense baseline results...")
if len(dense_results) != 182:
    print(f"ERROR: Expected 182 dense results, found {len(dense_results)}.")
    failed = True

dense_pairs = set()
for idx, r in enumerate(dense_results):
    ql = r.get("query_language")
    pl = r.get("passage_language")
    eval_q = r.get("evaluated_queries")
    skip_q = r.get("skipped_queries")

    # Check required fields
    if not ql or not pl or eval_q is None or skip_q is None:
        print(f"ERROR: Dense result at index {idx} contains empty required fields.")
        failed = True
        continue

    # Check valid languages
    if ql not in QUERY_LANGUAGES:
        print(f"ERROR: Dense result at index {idx} has invalid query language '{ql}'.")
        failed = True
    if pl not in PASSAGE_LANGUAGES:
        print(f"ERROR: Dense result at index {idx} has invalid passage language '{pl}'.")
        failed = True

    # Check unique pairs
    pair = (ql, pl)
    if pair in dense_pairs:
        print(f"ERROR: Duplicate dense language pair found: {pair}")
        failed = True
    dense_pairs.add(pair)

    # Check metrics ranges and types
    metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]
    for m in metrics:
        val = r.get(m)
        if val is None or not isinstance(val, (int, float)):
            print(f"ERROR: Metric '{m}' for pair {pair} is not a number, got {val}.")
            failed = True
        elif not (0.0 <= val <= 1.0):
            print(f"ERROR: Metric '{m}' for pair {pair} is out of bounds: {val}.")
            failed = True

    # Check evaluated + skipped = 1,000
    if eval_q + skip_q != 1000:
        print(f"ERROR: Total queries for pair {pair} is {eval_q + skip_q}, expected 1000.")
        failed = True

    if eval_q != 598 or skip_q != 402:
        print(f"ERROR: Mismatched query partition for pair {pair}. Evaluated={eval_q}, Skipped={skip_q} (expected 598 and 402).")
        failed = True

print(f"  Validated {len(dense_pairs)} unique dense language pairs.")

# ============================================================
# 3. BM25 BASELINE VALIDATION
# ============================================================

print("\n[3/5] Validating BM25 baseline results...")
if len(bm25_results) != 13:
    print(f"ERROR: Expected 13 BM25 results, found {len(bm25_results)}.")
    failed = True

bm25_pairs = set()
for idx, r in enumerate(bm25_results):
    ql = r.get("query_language")
    pl = r.get("passage_language")
    eval_q = r.get("evaluated_queries")
    skip_q = r.get("skipped_queries")

    # Check required fields
    if not ql or not pl or eval_q is None or skip_q is None:
        print(f"ERROR: BM25 result at index {idx} contains empty required fields.")
        failed = True
        continue

    # Check same-language invariant
    if ql != pl:
        print(f"ERROR: BM25 result at index {idx} query_lang '{ql}' != passage_lang '{pl}'. BM25 is only same-language.")
        failed = True

    if ql not in QUERY_LANGUAGES:
        print(f"ERROR: BM25 result at index {idx} has invalid query language '{ql}'.")
        failed = True

    # Check unique pairs
    pair = (ql, pl)
    if pair in bm25_pairs:
        print(f"ERROR: Duplicate BM25 language pair found: {pair}")
        failed = True
    bm25_pairs.add(pair)

    # Check metrics ranges and types
    metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]
    for m in metrics:
        val = r.get(m)
        if val is None or not isinstance(val, (int, float)):
            print(f"ERROR: Metric '{m}' for BM25 pair {pair} is not a number, got {val}.")
            failed = True
        elif not (0.0 <= val <= 1.0):
            print(f"ERROR: Metric '{m}' for BM25 pair {pair} is out of bounds: {val}.")
            failed = True

    # Check evaluated + skipped = 1,000
    if eval_q + skip_q != 1000:
        print(f"ERROR: Total queries for BM25 pair {pair} is {eval_q + skip_q}, expected 1000.")
        failed = True

    if eval_q != 598 or skip_q != 402:
        print(f"ERROR: Mismatched query partition for BM25 pair {pair}. Evaluated={eval_q}, Skipped={skip_q} (expected 598 and 402).")
        failed = True

print(f"  Validated {len(bm25_pairs)} same-language BM25 pairs.")

# ============================================================
# 4. METADATA & SCHEMA COMPLETENESS
# ============================================================

print("\n[4/5] Checking model and cache metadata consistency...")
# Check if cached files are present and match
embeddings_dir = BASE_DIR / "data" / "processed" / "retrieval_sample" / "embeddings" / "paraphrase-multilingual-mpnet-base-v2"
if not embeddings_dir.exists():
    print(f"ERROR: Embeddings cache directory missing at {embeddings_dir}")
    failed = True
else:
    for lang in QUERY_LANGUAGES:
        q_emb_file = embeddings_dir / f"query_{lang}.npy"
        if not q_emb_file.exists():
            print(f"ERROR: Query embeddings file missing for {lang}: {q_emb_file}")
            failed = True

    for lang in PASSAGE_LANGUAGES:
        p_emb_file = embeddings_dir / f"corpus_{lang}.npy"
        if not p_emb_file.exists():
            print(f"ERROR: Corpus embeddings file missing for {lang}: {p_emb_file}")
            failed = True

# Check if BM25 parameters manifest key is present
params = bm25_manifest.get("parameters", {})
if not params or params.get("k1") is None or params.get("b") is None:
    print("ERROR: BM25 manifest is missing parameters section (k1, b).")
    failed = True

# ============================================================
# 5. FINAL REPORT
# ============================================================

print("\n" + "=" * 90)
if not failed:
    print("RETRIEVAL BASELINE VALIDATION PASSED")
    print("=" * 90)
    sys.exit(0)
else:
    print("RETRIEVAL BASELINE VALIDATION FAILED")
    print("=" * 90)
    sys.exit(1)
