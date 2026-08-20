import json
import os
import re
from pathlib import Path
from datetime import datetime

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INPUT_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "corpus.jsonl"

OUTPUT_DIR = BASE_DIR / "phase4" / "data"
OUTPUT_FILE = OUTPUT_DIR / "production_corpus.jsonl"
MANIFEST_FILE = OUTPUT_DIR / "production_corpus_manifest.json"

print("=" * 90)
print("MSMARCO-XI PHASE 4 — BUILD PRODUCTION CORPUS")
print("=" * 90)

if not INPUT_FILE.exists():
    print(f"ERROR: Source corpus file not found: {INPUT_FILE}")
    sys.exit(1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Processing stats
doc_ids = set()
passages_per_language = {}
total_characters = 0
total_tokens = 0
seen_texts = set()
duplicates_count = 0
passage_records = []

print("Processing passages from source corpus...")
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    for idx, line in enumerate(f):
        data = json.loads(line)
        
        passage_id = data["passage_id"]
        doc_id = data["canonical_query_id"]
        lang = data["language"]
        chunk_id = data.get("passage_index", 0)
        orig_text = data["text"]
        
        doc_ids.add(doc_id)
        passages_per_language[lang] = passages_per_language.get(lang, 0) + 1
        
        # Text normalization: trim, resolve multiple spaces, normalize spacing
        norm_text = re.sub(r"\s+", " ", orig_text).strip()
        
        # Check duplicates
        if norm_text in seen_texts:
            duplicates_count += 1
        else:
            seen_texts.add(norm_text)
            
        char_count = len(norm_text)
        token_count = len(norm_text.split())
        
        total_characters += char_count
        total_tokens += token_count
        
        record = {
            "document_id": doc_id,
            "passage_id": passage_id,
            "language": lang,
            "chunk_id": chunk_id,
            "original_text": orig_text,
            "normalized_text": norm_text,
            "metadata": {
                "is_selected": data.get("is_selected", False),
                "char_count": char_count,
                "token_count": token_count
            }
        }
        passage_records.append(record)

print(f"Writing production corpus to {OUTPUT_FILE}...")
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    for r in passage_records:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

# Calculate file size
corpus_size_bytes = OUTPUT_FILE.stat().st_size

# Create manifest
manifest = {
    "source_dataset_identifier": str(INPUT_FILE.relative_to(BASE_DIR)),
    "number_of_documents": len(doc_ids),
    "number_of_passages": len(passage_records),
    "passages_per_language": passages_per_language,
    "total_characters": total_characters,
    "total_tokens": total_tokens,
    "duplicate_statistics": {
        "duplicate_texts_found": duplicates_count,
        "unique_texts_ratio": len(seen_texts) / len(passage_records) if passage_records else 0.0
    },
    "corpus_size_bytes": corpus_size_bytes,
    "processing_timestamp": datetime.utcnow().isoformat() + "Z"
}

with open(MANIFEST_FILE, "w", encoding="utf-8") as f:
    json.dump(manifest, f, ensure_ascii=False, indent=2)

print(f"Saved manifest to {MANIFEST_FILE}")
print(f"Stats:")
print(f"  Documents : {len(doc_ids)}")
print(f"  Passages  : {len(passage_records)}")
print(f"  Duplicates: {duplicates_count}")
print(f"  Size      : {corpus_size_bytes / (1024*1024):.2f} MB")

print("\n" + "=" * 90)
print("PRODUCTION CORPUS BUILD COMPLETE")
print("=" * 90)
