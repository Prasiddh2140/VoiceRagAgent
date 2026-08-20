import json
from pathlib import Path
import sys
from sentence_transformers import SentenceTransformer

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
TRAIN_DEV_DIR = BASE_DIR / "data" / "processed" / "retrieval_training_dev"
TRAIN_FILE = TRAIN_DEV_DIR / "train.jsonl"
VAL_FILE = TRAIN_DEV_DIR / "validation.jsonl"
MANIFEST_FILE = TRAIN_DEV_DIR / "manifest.json"

QUERIES_SAMPLE_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"

MODEL_CHECKPOINT = BASE_DIR / "data" / "models" / "multilingual_retriever" / "smoke_test"
SMOKE_EVAL_FILE = BASE_DIR / "data" / "models" / "multilingual_retriever" / "smoke_test_results.json"

BASELINE_SNAPSHOT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample" / "results" / "baseline_snapshot"

print("=" * 90)
print("MSMARCO-XI FINE-TUNING PIPELINE VALIDATOR")
print("=" * 90)

failed = False

# 1. Check training dataset existence
print("\n[1/8] Verifying training data files...")
for f_path, name in [
    (TRAIN_FILE, "train.jsonl"),
    (VAL_FILE, "validation.jsonl"),
    (MANIFEST_FILE, "manifest.json")
]:
    if not f_path.exists():
        print(f"ERROR: Training data file '{name}' missing at {f_path}")
        failed = True
if not failed:
    print("  All training data files exist.")

# 2. Check leakage & split invariants
print("\n[2/8] Verifying split and leakage invariants...")
try:
    # Load evaluation query IDs
    eval_ids = set()
    with open(QUERIES_SAMPLE_FILE, "r", encoding="utf-8") as f:
        for line in f:
            eval_ids.add(int(json.loads(line)["query_id"]))
            
    # Load train canonical IDs
    train_cids = set()
    with open(TRAIN_FILE, "r", encoding="utf-8") as f:
        for line in f:
            train_cids.add(int(json.loads(line)["canonical_query_id"]))
            
    # Load validation canonical IDs
    val_cids = set()
    with open(VAL_FILE, "r", encoding="utf-8") as f:
        for line in f:
            val_cids.add(int(json.loads(line)["canonical_query_id"]))
            
    # Overlap train-eval
    leakage_eval = (train_cids | val_cids) & eval_ids
    if leakage_eval:
        print(f"ERROR: Leaked canonical IDs into evaluation set: {list(leakage_eval)}")
        failed = True
    else:
        print("  Zero leakage with evaluation set canonical query IDs.")
        
    # Overlap train-val
    leakage_split = train_cids & val_cids
    if leakage_split:
        print(f"ERROR: Overlapping canonical query IDs between train and validation: {list(leakage_split)}")
        failed = True
    else:
        print("  Zero leakage between train and validation splits.")
except Exception as e:
    print(f"ERROR: Failed during leakage validation: {e}")
    failed = True

# 3. Check baseline snapshot immutability
print("\n[3/8] Verifying baseline snapshots are present and reference-only...")
for f_name in [
    "dense_results.json", "dense_results.csv", "bm25_results.json", 
    "baseline_manifest.json", "baseline_snapshot.json"
]:
    f_path = BASELINE_SNAPSHOT_DIR / f_name
    if not f_path.exists():
        print(f"ERROR: Frozen baseline snapshot file '{f_name}' missing at {f_path}")
        failed = True
if not failed:
    print("  Baseline snapshot reference files exist.")

# 4. Check model checkpoint existence
print("\n[4/8] Verifying model checkpoint exists...")
if not MODEL_CHECKPOINT.exists():
    print(f"ERROR: Model checkpoint directory missing at {MODEL_CHECKPOINT}")
    failed = True
else:
    print("  Model checkpoint directory exists.")

# 5. Check checkpoint loading capability
print("\n[5/8] Verifying model checkpoint can be loaded...")
try:
    model = SentenceTransformer(str(MODEL_CHECKPOINT))
    print("  Model checkpoint loaded successfully.")
except Exception as e:
    print(f"ERROR: Failed to load SentenceTransformer checkpoint: {e}")
    failed = True
    model = None

# 6. Check embedding dimension
print("\n[6/8] Verifying embedding dimension...")
if model:
    emb_dim = model.get_sentence_embedding_dimension()
    print(f"  Checkpoint embedding dimension: {emb_dim}")
    if emb_dim != 768:
        print(f"ERROR: Expected embedding dimension 768, got {emb_dim}")
        failed = True
else:
    print("  Skipping embedding dimension verification (model load failed).")

# 7. Check evaluation results existence
print("\n[7/8] Verifying evaluation results exist...")
if not SMOKE_EVAL_FILE.exists():
    print(f"ERROR: Smoke-test evaluation results file missing at {SMOKE_EVAL_FILE}")
    failed = True
else:
    print("  Smoke-test evaluation results exist.")

# 8. Check metrics finite and within bounds
print("\n[8/8] Verifying evaluation metrics correctness...")
if SMOKE_EVAL_FILE.exists():
    try:
        with open(SMOKE_EVAL_FILE, "r", encoding="utf-8") as f:
            eval_data = json.load(f)
        eval_results = eval_data.get("results", [])
        
        metrics = ["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]
        for idx, r in enumerate(eval_results):
            pair = (r.get("query_language"), r.get("passage_language"))
            for m in metrics:
                val = r.get(m)
                if val is None or not isinstance(val, (int, float)):
                    print(f"ERROR: Metric '{m}' for pair {pair} is not numeric: {val}")
                    failed = True
                elif not (0.0 <= val <= 1.0):
                    print(f"ERROR: Metric '{m}' for pair {pair} is out of bounds: {val}")
                    failed = True
        if not failed:
            print(f"  All {len(eval_results)} language-pair metrics are valid and in range [0, 1].")
    except Exception as e:
        print(f"ERROR: Failed reading or verifying evaluation results: {e}")
        failed = True

# Final validation report
print("\n" + "=" * 90)
if not failed:
    print("FINE-TUNING PIPELINE VALIDATION PASSED")
    print("=" * 90)
    sys.exit(0)
else:
    print("FINE-TUNING PIPELINE VALIDATION FAILED")
    print("=" * 90)
    sys.exit(1)
