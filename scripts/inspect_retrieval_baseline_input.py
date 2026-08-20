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
OUTPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"

QUERIES_FILE = OUTPUT_DIR / "queries.jsonl"
CORPUS_FILE = OUTPUT_DIR / "corpus.jsonl"
QRELS_FILE = OUTPUT_DIR / "qrels.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

print("=" * 90)
print("MSMARCO-XI RETRIEVAL BASELINE INPUT INSPECTION")
print("=" * 90)

# Check existence
for path, name in [
    (QUERIES_FILE, "queries.jsonl"),
    (CORPUS_FILE, "corpus.jsonl"),
    (QRELS_FILE, "qrels.jsonl"),
    (MANIFEST_FILE, "manifest.json"),
]:
    if not path.exists():
        print(f"ERROR: Expected file {name} missing at {path}")
        sys.exit(1)

# 1. Inspect manifest
with open(MANIFEST_FILE, "r", encoding="utf-8") as f:
    manifest = json.load(f)
print("\n--- MANIFEST METADATA ---")
print(f"Schema Version           : {manifest.get('schema_version')}")
print(f"Source Dataset           : {manifest.get('source')}")
print(f"Sample Size (queries)    : {manifest.get('sample_size')}")
print(f"Query Languages          : {len(manifest.get('query_languages', []))}")
print(f"Passage Languages        : {len(manifest.get('passage_languages', []))}")
print(f"Expected Queries         : {manifest.get('query_records')}")
print(f"Expected Corpus Passages : {manifest.get('corpus_records')}")
print(f"Expected QRELs           : {manifest.get('qrel_records')}")
print(f"Canonical Queries Count  : {manifest.get('canonical_queries')}")
print(f"Total Passage Candidates : {manifest.get('total_passage_candidates')}")
print(f"Total Selected Passages  : {manifest.get('total_selected_passages')}")

# 2. Inspect Queries File
print("\n--- INSPECTING QUERIES SCHEMA ---")
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    first_query_line = f.readline().strip()
if not first_query_line:
    print("ERROR: queries.jsonl is empty")
    sys.exit(1)

q_data = json.loads(first_query_line)
print("First query record:")
print(json.dumps(q_data, ensure_ascii=False, indent=2))

required_query_fields = ["query_id", "canonical_query_id", "language", "text", "query_type"]
for field in required_query_fields:
    if field not in q_data:
        print(f"ERROR: Query record is missing required field '{field}'")
        sys.exit(1)
print("Query schema is correct.")

# 3. Inspect Corpus File
print("\n--- INSPECTING CORPUS SCHEMA ---")
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    first_corpus_line = f.readline().strip()
if not first_corpus_line:
    print("ERROR: corpus.jsonl is empty")
    sys.exit(1)

c_data = json.loads(first_corpus_line)
print("First corpus record:")
print(json.dumps(c_data, ensure_ascii=False, indent=2))

required_corpus_fields = ["passage_id", "canonical_query_id", "language", "passage_index", "text", "is_selected"]
for field in required_corpus_fields:
    if field not in c_data:
        print(f"ERROR: Corpus record is missing required field '{field}'")
        sys.exit(1)
print("Corpus schema is correct.")

# 4. Inspect Qrels File
print("\n--- INSPECTING QRELS SCHEMA ---")
with open(QRELS_FILE, "r", encoding="utf-8") as f:
    first_qrels_line = f.readline().strip()
if not first_qrels_line:
    print("ERROR: qrels.jsonl is empty")
    sys.exit(1)

qr_data = json.loads(first_qrels_line)
print("First QREL record:")
print(json.dumps(qr_data, ensure_ascii=False, indent=2))

required_qrels_fields = ["query_id", "passage_id", "relevance"]
for field in required_qrels_fields:
    if field not in qr_data:
        print(f"ERROR: QREL record is missing required field '{field}'")
        sys.exit(1)
print("QREL schema is correct.")

print("\n" + "=" * 90)
print("INPUT DATASET INSPECTION COMPLETED - ALL FIELDS CONFIRMED")
print("=" * 90)
sys.exit(0)
