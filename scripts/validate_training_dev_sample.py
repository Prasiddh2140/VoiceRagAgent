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
QUERIES_SAMPLE_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"

TRAIN_DEV_DIR = BASE_DIR / "data" / "processed" / "retrieval_training_dev"
TRAIN_FILE = TRAIN_DEV_DIR / "train.jsonl"
VAL_FILE = TRAIN_DEV_DIR / "validation.jsonl"
MANIFEST_FILE = TRAIN_DEV_DIR / "manifest.json"
REPORT_FILE = TRAIN_DEV_DIR / "validation_report.json"

QUERY_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

PASSAGE_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

print("=" * 90)
print("MSMARCO-XI TRAINING DEV SAMPLE DATASET VALIDATOR")
print("=" * 90)

failed = False

# Check existence
for path, name in [
    (TRAIN_FILE, "train.jsonl"),
    (VAL_FILE, "validation.jsonl"),
    (MANIFEST_FILE, "manifest.json"),
    (QUERIES_SAMPLE_FILE, "queries_sample.jsonl"),
]:
    if not path.exists():
        print(f"ERROR: Missing file {name} at {path}")
        sys.exit(1)

# Load manifest
with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
    manifest = json.load(f)

# Load evaluation query IDs
eval_canonical_ids = set()
with open(QUERIES_SAMPLE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        eval_canonical_ids.add(int(data["query_id"]))

# Read files and run checks
def validate_file(file_path, expected_split):
    global failed
    records = []
    canonical_ids = set()
    unique_keys = set()
    
    # Read file
    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            try:
                data = json.loads(line)
                records.append(data)
            except Exception as e:
                print(f"ERROR: [{expected_split}] JSON decode error on line {idx}: {e}")
                failed = True
                continue
                
            # 1. Schema check
            required_keys = [
                "canonical_query_id", "query_id", "query_language", 
                "passage_language", "query", "positive_passage", 
                "negative_passages", "source", "split"
            ]
            for key in required_keys:
                if key not in data:
                    print(f"ERROR: [{expected_split}] Line {idx} is missing required key '{key}'.")
                    failed = True
            
            if failed:
                continue
                
            cid = data["canonical_query_id"]
            qid = data["query_id"]
            ql = data["query_language"]
            pl = data["passage_language"]
            query = data["query"]
            pos = data["positive_passage"]
            negs = data["negative_passages"]
            split = data["split"]
            
            canonical_ids.add(int(cid))
            
            # 2. Check overlap with evaluation queries
            if int(cid) in eval_canonical_ids:
                print(f"ERROR: [{expected_split}] Line {idx} has canonical query {cid} which leaks into evaluation set.")
                failed = True
                
            # 3. Check split consistency
            if split != expected_split:
                print(f"ERROR: [{expected_split}] Line {idx} has split '{split}' which does not match file context.")
                failed = True
                
            # 4. Check query and passage language identifiers
            if ql not in QUERY_LANGUAGES:
                print(f"ERROR: [{expected_split}] Line {idx} has invalid query language '{ql}'.")
                failed = True
            if pl not in PASSAGE_LANGUAGES:
                print(f"ERROR: [{expected_split}] Line {idx} has invalid passage language '{pl}'.")
                failed = True
                
            # 5. Check text non-emptiness
            if not isinstance(query, str) or not query.strip():
                print(f"ERROR: [{expected_split}] Line {idx} has empty query text.")
                failed = True
            if not isinstance(pos, str) or not pos.strip():
                print(f"ERROR: [{expected_split}] Line {idx} has empty positive passage text.")
                failed = True
                
            # 6. Check negative passages validity
            if not isinstance(negs, list):
                print(f"ERROR: [{expected_split}] Line {idx} negative_passages is not a list.")
                failed = True
            else:
                for n_idx, neg in enumerate(negs):
                    if not isinstance(neg, str) or not neg.strip():
                        print(f"ERROR: [{expected_split}] Line {idx} has empty negative passage text at index {n_idx}.")
                        failed = True
                        
            # 7. Check unique pair key within split
            # A unique retrieval pair is defined by: query_id (canonical+q_lang) + passage_language
            key = (qid, pl)
            if key in unique_keys:
                print(f"ERROR: [{expected_split}] Line {idx} contains duplicate record for query '{qid}' and passage language '{pl}'.")
                failed = True
            unique_keys.add(key)
            
    return records, canonical_ids

print("Validating train.jsonl...")
train_records, train_cids = validate_file(TRAIN_FILE, "train")

print("Validating validation.jsonl...")
val_records, val_cids = validate_file(VAL_FILE, "validation")

# Check canonical query counts
total_canonical_queries = len(train_cids) + len(val_cids)
if total_canonical_queries != 2000:
    print(f"ERROR: Expected exactly 2,000 unique canonical query IDs, found {total_canonical_queries}.")
    failed = True

if len(train_cids) != 1800:
    print(f"ERROR: Expected 1,800 train canonical query IDs, found {len(train_cids)}.")
    failed = True
    
if len(val_cids) != 200:
    print(f"ERROR: Expected 200 validation canonical query IDs, found {len(val_cids)}.")
    failed = True

# Check train/validation canonical query leakage
overlap = train_cids & val_cids
if overlap:
    print(f"ERROR: Leaked canonical query IDs between train and validation splits: {list(overlap)}")
    failed = True

# Check manifest validation
if manifest["train_records"] != len(train_records):
    print(f"ERROR: Manifest train_records ({manifest['train_records']}) != actual ({len(train_records)}).")
    failed = True
if manifest["validation_records"] != len(val_records):
    print(f"ERROR: Manifest validation_records ({manifest['validation_records']}) != actual ({len(val_records)}).")
    failed = True

# Compile validation report
validation_report = {
    "validation_status": "FAIL" if failed else "PASS",
    "total_canonical_queries": total_canonical_queries,
    "train_canonical_queries": len(train_cids),
    "validation_canonical_queries": len(val_cids),
    "train_records": len(train_records),
    "validation_records": len(val_records),
    "evaluation_leakage_count": sum(1 for cid in (train_cids | val_cids) if cid in eval_canonical_ids),
    "split_leakage_count": len(overlap)
}

with open(REPORT_FILE, "w", encoding="utf-8") as f:
    json.dump(validation_report, f, ensure_ascii=False, indent=2)
print(f"Saved validation report to {REPORT_FILE}")

print("\n" + "=" * 90)
if not failed:
    print("TRAINING DEV SAMPLE VALIDATION PASSED")
    print("=" * 90)
    sys.exit(0)
else:
    print("TRAINING DEV SAMPLE VALIDATION FAILED")
    print("=" * 90)
    sys.exit(1)
