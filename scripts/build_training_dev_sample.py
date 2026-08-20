import json
from pathlib import Path
import random
import sys
import pandas as pd

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
VAL_DIR = BASE_DIR / "validation"
QUERIES_SAMPLE_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"
HIN_VAL_FILE = VAL_DIR / "hinval.parquet"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_training_dev"
TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VAL_FILE = OUTPUT_DIR / "validation.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

QUERY_LANGUAGES = [
    "asm", "ben", "guj", "hin", "kan", "mal", "mar", "nep", "ori", "pan", "san", "tam", "urd"
]

print("=" * 90)
print("MSMARCO-XI BUILD 2,000-QUERY TRAINING DEV SAMPLE")
print("=" * 90)

# Create output dir
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# 1. Load evaluation canonical query IDs
print("Loading evaluation query IDs...")
eval_canonical_ids = set()
with open(QUERIES_SAMPLE_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        eval_canonical_ids.add(int(data["query_id"]))

# 2. Select 2,000 query IDs
print("Selecting 2,000 query IDs with positive passages...")
df_hin = pd.read_parquet(HIN_VAL_FILE, engine="fastparquet", columns=["query_id", "passages.is_selected"])

valid_qids = []
qid_to_idx = {}
for idx, row in df_hin.iterrows():
    qid = int(row["query_id"])
    is_sel = row["passages.is_selected"]
    if is_sel is not None and 1 in is_sel:
        if qid not in eval_canonical_ids:
            valid_qids.append(qid)
            qid_to_idx[qid] = idx

print(f"Total eligible query IDs in validation set: {len(valid_qids)}")

# Deterministic sampling
random.seed(1234)
sampled_qids = random.sample(valid_qids, 2000)
# Shuffled split
random.shuffle(sampled_qids)

train_qids_set = set(sampled_qids[:1800])
val_qids_set = set(sampled_qids[1800:])
print(f"Split: train_queries={len(train_qids_set)}, val_queries={len(val_qids_set)}")

# 3. Load all sliced language data sequentially to minimize memory
print("\nLoading and slicing language Parquet files sequentially...")
lang_sliced_data = {}

# We need row indices
row_indices = [qid_to_idx[qid] for qid in sampled_qids]

for lang in QUERY_LANGUAGES:
    f_path = VAL_DIR / f"{lang}val.parquet"
    print(f"  Reading {lang}val.parquet...")
    df = pd.read_parquet(
        f_path,
        engine="fastparquet",
        columns=[
            "query_id",
            "query",
            "Eng_Query",
            "passages.English_passages",
            "passages.Translated_passages",
            "passages.is_selected"
        ]
    )
    
    # Slice using iloc
    df_sliced = df.iloc[row_indices]
    
    # Store by query ID
    lang_sliced_data[lang] = {}
    for _, row in df_sliced.iterrows():
        qid = int(row["query_id"])
        lang_sliced_data[lang][qid] = {
            "query": row["query"],
            "eng_query": row["Eng_Query"],
            "english_passages": row["passages.English_passages"],
            "translated_passages": row["passages.Translated_passages"],
            "is_selected": row["passages.is_selected"]
        }

print("\nGenerating training records...")

train_records = []
val_records = []

# Deterministic random selection for target L2 cross-language pairs
# Seed again to keep cross-language L2 selections deterministic
rng = random.Random(5678)

for qid in sampled_qids:
    split_name = "train" if qid in train_qids_set else "validation"
    target_list = train_records if split_name == "train" else val_records
    
    # Generate records for each target language L1
    for L1 in QUERY_LANGUAGES:
        # Extract row info for L1
        l1_data = lang_sliced_data[L1][qid]
        l1_query = l1_data["query"]
        eng_query = l1_data["eng_query"]
        
        is_sel = l1_data["is_selected"]
        l1_trans_passages = l1_data["translated_passages"]
        eng_passages = l1_data["english_passages"]
        
        # Determine positive index (first is_selected == 1)
        pos_idx = is_sel.index(1)
        neg_indices = [i for i, val in enumerate(is_sel) if val == 0]
        
        # Extracted texts
        l1_pos = l1_trans_passages[pos_idx]
        eng_pos = eng_passages[pos_idx]
        
        l1_negs = [l1_trans_passages[idx] for idx in neg_indices if idx < len(l1_trans_passages) and l1_trans_passages[idx]]
        eng_negs = [eng_passages[idx] for idx in neg_indices if idx < len(eng_passages) and eng_passages[idx]]
        
        # 1. Same-Language: L1 -> L1
        target_list.append({
            "canonical_query_id": qid,
            "query_id": f"{qid}_{L1}",
            "query_language": L1,
            "passage_language": L1,
            "query": l1_query,
            "positive_passage": l1_pos,
            "negative_passages": l1_negs,
            "source": "MSMARCO-XI",
            "split": split_name
        })
        
        # 2. Cross-Language to English: L1 -> eng
        target_list.append({
            "canonical_query_id": qid,
            "query_id": f"{qid}_{L1}",
            "query_language": L1,
            "passage_language": "eng",
            "query": l1_query,
            "positive_passage": eng_pos,
            "negative_passages": eng_negs,
            "source": "MSMARCO-XI",
            "split": split_name
        })
        
        # 3. English-Centered: eng -> L1
        target_list.append({
            "canonical_query_id": qid,
            "query_id": f"{qid}_eng",
            "query_language": "eng",
            "passage_language": L1,
            "query": eng_query,
            "positive_passage": l1_pos,
            "negative_passages": l1_negs,
            "source": "MSMARCO-XI",
            "split": split_name
        })
        
        # 4. Cross-Language Target-Target: L1 -> L2
        other_langs = [l for l in QUERY_LANGUAGES if l != L1]
        L2 = rng.choice(other_langs)
        
        l2_data = lang_sliced_data[L2][qid]
        l2_trans_passages = l2_data["translated_passages"]
        l2_pos = l2_trans_passages[pos_idx]
        l2_negs = [l2_trans_passages[idx] for idx in neg_indices if idx < len(l2_trans_passages) and l2_trans_passages[idx]]
        
        target_list.append({
            "canonical_query_id": qid,
            "query_id": f"{qid}_{L1}",
            "query_language": L1,
            "passage_language": L2,
            "query": l1_query,
            "positive_passage": l2_pos,
            "negative_passages": l2_negs,
            "source": "MSMARCO-XI",
            "split": split_name
        })

print(f"\nWriting training records to {TRAIN_FILE}...")
with open(TRAIN_FILE, "w", encoding="utf-8") as f:
    for r in train_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print(f"Writing validation records to {VAL_FILE}...")
with open(VAL_FILE, "w", encoding="utf-8") as f:
    for r in val_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Write manifest
manifest = {
    "sampled_canonical_queries": 2000,
    "train_canonical_queries": 1800,
    "validation_canonical_queries": 200,
    "train_records": len(train_records),
    "validation_records": len(val_records),
    "total_records": len(train_records) + len(val_records),
    "records_per_query": 52,
    "random_seed": 1234,
    "cross_language_seed": 5678,
    "query_languages": ["eng"] + QUERY_LANGUAGES,
    "passage_languages": ["eng"] + QUERY_LANGUAGES
}

with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)
print(f"Saved manifest to {MANIFEST_FILE}")

print("\n" + "=" * 90)
print("TRAINING DEV SAMPLE BUILD COMPLETE")
print("=" * 90)
sys.exit(0)
