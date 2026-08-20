import json
from pathlib import Path
import sys
import numpy as np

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

print("=" * 90)
print("MSMARCO-XI FINE-TUNING DATASET INSPECTION")
print("=" * 90)

# Check existence
if not TRAIN_FILE.exists() or not VAL_FILE.exists():
    print(f"ERROR: Missing train or validation JSONL file under {TRAIN_DEV_DIR}")
    sys.exit(1)

def inspect_file(file_path, split_name):
    print(f"\nAnalyzing split: {split_name}...")
    
    records = []
    canonical_ids = set()
    query_ids = set()
    query_languages = set()
    passage_languages = set()
    
    query_lengths = []
    pos_lengths = []
    neg_counts = []
    neg_lengths = []
    
    empty_fields_count = 0
    duplicate_count = 0
    records_with_multiple_negatives = 0
    records_with_zero_negatives = 0
    
    seen_keys = set()
    
    with open(file_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            data = json.loads(line)
            records.append(data)
            
            # Key checks
            qid = data.get("query_id")
            cid = data.get("canonical_query_id")
            ql = data.get("query_language")
            pl = data.get("passage_language")
            query = data.get("query")
            pos = data.get("positive_passage")
            negs = data.get("negative_passages")
            
            canonical_ids.add(cid)
            query_ids.add(qid)
            if ql: query_languages.add(ql)
            if pl: passage_languages.add(pl)
            
            # Check empty fields
            if qid is None or cid is None or not ql or not pl or not query or not pos:
                empty_fields_count += 1
                
            # Duplicate check
            record_key = (qid, pl)
            if record_key in seen_keys:
                duplicate_count += 1
            seen_keys.add(record_key)
            
            # Length stats
            if query: query_lengths.append(len(query))
            if pos: pos_lengths.append(len(pos))
            
            # Negatives stats
            if isinstance(negs, list):
                num_negs = len(negs)
                neg_counts.append(num_negs)
                if num_negs > 1:
                    records_with_multiple_negatives += 1
                elif num_negs == 0:
                    records_with_zero_negatives += 1
                
                for neg in negs:
                    if neg: neg_lengths.append(len(neg))
            else:
                neg_counts.append(0)
                records_with_zero_negatives += 1

    total_records = len(records)
    print(f"  Total records                    : {total_records:,}")
    print(f"  Unique canonical query IDs       : {len(canonical_ids):,}")
    print(f"  Unique query IDs                 : {len(query_ids):,}")
    print(f"  Query languages                  : {sorted(list(query_languages))}")
    print(f"  Passage languages                : {sorted(list(passage_languages))}")
    print(f"  Empty or malformed records       : {empty_fields_count}")
    print(f"  Duplicate records                : {duplicate_count}")
    print(f"  Records with multiple negatives  : {records_with_multiple_negatives} ({records_with_multiple_negatives/total_records*100:.2f}%)")
    print(f"  Records with zero negatives      : {records_with_zero_negatives} ({records_with_zero_negatives/total_records*100:.2f}%)")
    
    if total_records > 0:
        print(f"  Query length (chars)             : Mean={np.mean(query_lengths):.1f}, Min={np.min(query_lengths)}, Max={np.max(query_lengths)}")
        print(f"  Positive passage length (chars)  : Mean={np.mean(pos_lengths):.1f}, Min={np.min(pos_lengths)}, Max={np.max(pos_lengths)}")
        if neg_lengths:
            print(f"  Negative passage count           : Mean={np.mean(neg_counts):.1f}, Min={np.min(neg_counts)}, Max={np.max(neg_counts)}")
            print(f"  Negative passage length (chars)  : Mean={np.mean(neg_lengths):.1f}, Min={np.min(neg_lengths)}, Max={np.max(neg_lengths)}")
            
    # Print representative example
    if total_records > 0:
        print("\n  Representative Example Record:")
        print(json.dumps(records[0], ensure_ascii=False, indent=2))
        
    return {
        "total_records": total_records,
        "unique_canonical_queries": len(canonical_ids),
        "unique_query_ids": len(query_ids),
        "query_languages": list(query_languages),
        "passage_languages": list(passage_languages)
    }

train_stats = inspect_file(TRAIN_FILE, "train")
val_stats = inspect_file(VAL_FILE, "validation")

print("\n" + "=" * 90)
print("FINE-TUNING DATASET INSPECTION COMPLETE")
print("=" * 90)
sys.exit(0)
