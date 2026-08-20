import json
import sys
from pathlib import Path
from bm25_retriever import BM25Index

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CORPUS_FILE = BASE_DIR / "phase4" / "data" / "production_corpus.jsonl"
INDEX_FILE = BASE_DIR / "phase4" / "indexes" / "bm25_index.pkl"

print("=" * 90)
print("MSMARCO-XI PHASE 4 — BUILD BM25 INDEX (OFFLINE)")
print("=" * 90)

if not CORPUS_FILE.exists():
    print(f"ERROR: Production corpus not found at {CORPUS_FILE}")
    sys.exit(1)
    
records = []
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        records.append(json.loads(line))
        
index = BM25Index()
index.build(records)
index.save(INDEX_FILE)

print("BM25 Index generation successfully completed.")
print("=" * 90)
sys.exit(0)
