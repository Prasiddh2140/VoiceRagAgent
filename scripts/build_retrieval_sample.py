from datetime import datetime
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
INPUT_QUERIES_FILE = BASE_DIR / "data" / "processed" / "queries" / "queries_sample.jsonl"
INPUT_CORPUS_FILE = BASE_DIR / "data" / "processed" / "corpus" / "corpus_sample.jsonl"

OUTPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
OUTPUT_QUERIES_FILE = OUTPUT_DIR / "queries.jsonl"
OUTPUT_CORPUS_FILE = OUTPUT_DIR / "corpus.jsonl"
OUTPUT_QRELS_FILE = OUTPUT_DIR / "qrels.jsonl"
OUTPUT_MANIFEST_FILE = OUTPUT_DIR / "manifest.json"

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

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 90)
print("MSMARCO-XI MULTILINGUAL RETRIEVAL SAMPLE DATASET BUILDER")
print("=" * 90)

# Check existence of input files
if not INPUT_QUERIES_FILE.exists():
    print(f"ERROR: Input queries file missing at {INPUT_QUERIES_FILE}")
    sys.exit(1)
if not INPUT_CORPUS_FILE.exists():
    print(f"ERROR: Input corpus file missing at {INPUT_CORPUS_FILE}")
    sys.exit(1)

# Load input files
print("Loading validated sample files...")
queries_in = []
with open(INPUT_QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries_in.append(json.loads(line))

corpus_in = []
with open(INPUT_CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        corpus_in.append(json.loads(line))

# Map to quick access by query_id
queries_map = {q["query_id"]: q for q in queries_in}
corpus_map = {c["query_id"]: c for c in corpus_in}

# Sort canonical query IDs to ensure deterministic ordering
canonical_query_ids = sorted(list(queries_map.keys()))

# Running statistics counters
query_records_written = 0
corpus_records_written = 0
qrel_records_written = 0

total_passage_candidates = 0
total_selected_passages = 0
passage_lens = []

# ============================================================
# 1. WRITE queries.jsonl
# ============================================================

print(f"Writing {OUTPUT_QUERIES_FILE.name}...")
with open(OUTPUT_QUERIES_FILE, "w", encoding="utf-8") as f:
    for qid in canonical_query_ids:
        q = queries_map[qid]
        qtype = q.get("query_type")
        eng_q = q.get("english_query")
        eng_a = q.get("english_answer")
        translations = q.get("translations", {})

        for lang in QUERY_LANGUAGES:
            lang_trans = translations.get(lang, {})
            text = lang_trans.get("query", "")
            
            record = {
                "query_id": f"{qid}_{lang}",
                "canonical_query_id": qid,
                "language": lang,
                "text": text,
                "query_type": qtype,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            query_records_written += 1

# ============================================================
# 2. WRITE corpus.jsonl
# ============================================================

print(f"Writing {OUTPUT_CORPUS_FILE.name}...")
with open(OUTPUT_CORPUS_FILE, "w", encoding="utf-8") as f:
    for qid in canonical_query_ids:
        c = corpus_map[qid]
        passages = c.get("passages", {})
        eng_passages = passages.get("english", [])
        is_selected = passages.get("is_selected", [])
        translations = c.get("translations", {})

        num_passages = len(eng_passages)
        passage_lens.append(num_passages)
        total_passage_candidates += num_passages

        # For corpus: canonical query ID -> passage index -> language order
        for idx in range(num_passages):
            # eng relevance label
            label_val = is_selected[idx]
            is_sel_bool = bool(label_val)
            if is_sel_bool:
                total_selected_passages += 1

            for lang in PASSAGE_LANGUAGES:
                if lang == "eng":
                    text = eng_passages[idx]
                else:
                    text = translations.get(lang, {}).get("passages", [])[idx]

                record = {
                    "passage_id": f"{qid}_{lang}_p{idx}",
                    "canonical_query_id": qid,
                    "language": lang,
                    "passage_index": idx,
                    "text": text,
                    "is_selected": is_sel_bool,
                }
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                corpus_records_written += 1

# ============================================================
# 3. WRITE qrels.jsonl
# ============================================================

print(f"Writing {OUTPUT_QRELS_FILE.name}...")
with open(OUTPUT_QRELS_FILE, "w", encoding="utf-8") as f:
    for qid in canonical_query_ids:
        c = corpus_map[qid]
        passages = c.get("passages", {})
        is_selected = passages.get("is_selected", [])
        num_passages = len(is_selected)

        # qrels ordering:
        # canonical query ID -> query language -> passage index -> passage language
        for q_lang in QUERY_LANGUAGES:
            for idx in range(num_passages):
                # only write if is_selected is 1
                if is_selected[idx] == 1:
                    for p_lang in PASSAGE_LANGUAGES:
                        record = {
                            "query_id": f"{qid}_{q_lang}",
                            "passage_id": f"{qid}_{p_lang}_p{idx}",
                            "relevance": 1,
                        }
                        f.write(json.dumps(record, ensure_ascii=False) + "\n")
                        qrel_records_written += 1

# ============================================================
# 4. WRITE manifest.json
# ============================================================

print(f"Writing {OUTPUT_MANIFEST_FILE.name}...")
manifest = {
    "schema_version": "1.0",
    "source": "MSMARCO-XI",
    "sample_size": len(canonical_query_ids),
    "query_languages": QUERY_LANGUAGES,
    "passage_languages": PASSAGE_LANGUAGES,
    "query_records": query_records_written,
    "corpus_records": corpus_records_written,
    "qrel_records": qrel_records_written,
    "canonical_queries": len(canonical_query_ids),
    "total_passage_candidates": total_passage_candidates,
    "total_selected_passages": total_selected_passages,
    "selection_rate": (total_selected_passages / total_passage_candidates) if total_passage_candidates > 0 else 0.0,
    "passage_count_statistics": {
        "min": min(passage_lens),
        "max": max(passage_lens),
        "avg": sum(passage_lens) / len(passage_lens),
    },
    "generation_timestamp": datetime.utcnow().isoformat() + "Z",
    "source_files": [
        INPUT_QUERIES_FILE.name,
        INPUT_CORPUS_FILE.name,
    ],
    "script_name": "build_retrieval_sample.py",
}

with open(OUTPUT_MANIFEST_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

# ============================================================
# 9. OUTPUT STATISTICS
# ============================================================

print("\n" + "=" * 50)
print("RETRIEVAL SAMPLE BUILD COMPLETE")
print("=" * 50)
print(f"Canonical queries           : {len(canonical_query_ids)}")
print(f"Query language records      : {query_records_written}")
print(f"Passage language records    : {corpus_records_written}")
print(f"Corpus passage records      : {corpus_records_written}")
print(f"Selected canonical passages : {total_selected_passages}")
print(f"QREL records                : {qrel_records_written}")

print(f"\nQuery languages ({len(QUERY_LANGUAGES)}):")
print(f"  {', '.join(QUERY_LANGUAGES)}")

print(f"\nPassage languages ({len(PASSAGE_LANGUAGES)}):")
print(f"  {', '.join(PASSAGE_LANGUAGES)}")

print("\nOutput files:")
print(f"  - {OUTPUT_QUERIES_FILE}")
print(f"  - {OUTPUT_CORPUS_FILE}")
print(f"  - {OUTPUT_QRELS_FILE}")
print(f"  - {OUTPUT_MANIFEST_FILE}")
print("=" * 50)
