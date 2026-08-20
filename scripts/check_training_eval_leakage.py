import json
from pathlib import Path
import sys
import pandas as pd

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
RESULTS_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results"

QUERIES_SAMPLE_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"
HIN_VAL_FILE = BASE_DIR / "validation" / "hinval.parquet"
OUTPUT_JSON = RESULTS_DIR / "training_eval_leakage_report.json"

print("=" * 90)
print("MSMARCO-XI TRAINING-EVALUATION DATA LEAKAGE CHECK")
print("=" * 90)

# Check existence
if not QUERIES_SAMPLE_FILE.exists():
    print(f"ERROR: Queries sample file missing at {QUERIES_SAMPLE_FILE}")
    sys.exit(1)
if not HIN_VAL_FILE.exists():
    print(f"ERROR: Validation Parquet file missing at {HIN_VAL_FILE}")
    sys.exit(1)

# Ensure results dir exists
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load evaluation canonical query IDs
print("Loading evaluation query IDs...")
eval_canonical_ids = set()
with open(QUERIES_SAMPLE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        eval_canonical_ids.add(int(data["query_id"]))

print(f"Loaded {len(eval_canonical_ids)} unique evaluation canonical query IDs.")

# 2. Load validation query IDs
print("Reading validation Parquet file...")
df_val = pd.read_parquet(HIN_VAL_FILE, engine="fastparquet", columns=["query_id"])
val_canonical_ids = set(df_val["query_id"].astype(int))
print(f"Loaded {len(val_canonical_ids)} unique validation canonical query IDs.")

# 3. Calculate intersection
intersection = eval_canonical_ids & val_canonical_ids
leakage_count = len(intersection)
print(f"\nIntersection Count: {leakage_count}")

# 4. Save report
report = {
    "evaluation_canonical_queries": len(eval_canonical_ids),
    "validation_canonical_queries": len(val_canonical_ids),
    "leakage_count": leakage_count,
    "leaked_ids": list(intersection),
    "leakage_status": "FAIL" if leakage_count > 0 else "PASS"
}

with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)
print(f"Saved leakage report to {OUTPUT_JSON}")

# 5. Exit code based on leakage status
print("\n" + "=" * 90)
if leakage_count > 0:
    print(f"LEAKAGE CHECK FAILED - Found {leakage_count} overlapping canonical query IDs!")
    print("=" * 90)
    sys.exit(1)
else:
    print("LEAKAGE CHECK PASSED - No overlapping canonical query IDs found.")
    print("=" * 90)
    sys.exit(0)
