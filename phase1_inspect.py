"""Phase 1: Comprehensive corpus inspection."""
import json, os, re, sys, time, unicodedata, math
from collections import Counter, defaultdict
from pathlib import Path
from datetime import datetime
import numpy as np

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
CORPUS_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "corpus.jsonl"
QUERIES_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "queries.jsonl"
QRELS_FILE = BASE_DIR / "data" / "processed" / "retrieval_sample" / "qrels.jsonl"
METADATA_DIR = BASE_DIR / "data" / "production" / "metadata"

INDIC_SCRIPT_RANGES = {
    "devanagari": (0x0900, 0x097F), "bengali": (0x0980, 0x09FF),
    "gurmukhi": (0x0A00, 0x0A7F), "gujarati": (0x0A80, 0x0AFF),
    "oriya": (0x0B00, 0x0B7F), "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F), "kannada": (0x0C80, 0x0CFF),
    "malayalam": (0x0D00, 0x0D7F), "arabic": (0x0600, 0x06FF),
}
ALL_LANGUAGES = ["eng","asm","ben","guj","hin","kan","mal","mar","nep","ori","pan","san","tam","urd"]
LANG_NAMES = {"asm":"Assamese","ben":"Bengali","guj":"Gujarati","hin":"Hindi","kan":"Kannada",
              "mal":"Malayalam","mar":"Marathi","nep":"Nepali","ori":"Odia","pan":"Punjabi",
              "san":"Sanskrit","tam":"Tamil","urd":"Urdu","eng":"English"}

def load_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line))
    return records

print("=" * 80)
print("PHASE 1: COMPREHENSIVE INSPECTION")
print("=" * 80)

# Load data
t0 = time.time()
corpus = load_jsonl(CORPUS_FILE)
print(f"Loaded {len(corpus):,} passages in {time.time()-t0:.2f}s")
t0 = time.time()
queries = load_jsonl(QUERIES_FILE)
print(f"Loaded {len(queries):,} queries in {time.time()-t0:.2f}s")
t0 = time.time()
qrels = load_jsonl(QRELS_FILE)
print(f"Loaded {len(qrels):,} qrels in {time.time()-t0:.2f}s")

# === Corpus Analysis ===
print("\n--- CORPUS ANALYSIS ---")
lang_counts = Counter(r["language"] for r in corpus)
print("Passages per language:")
for lang in ALL_LANGUAGES:
    print(f"  {lang:>3} ({LANG_NAMES[lang]:>10}): {lang_counts.get(lang,0):>8,}")

char_counts = [len(r["text"]) for r in corpus]
token_counts = [len(r["text"].split()) for r in corpus]
print(f"\nChars: min={min(char_counts)}, max={max(char_counts)}, mean={np.mean(char_counts):.1f}, total={sum(char_counts):,}")
print(f"Tokens: min={min(token_counts)}, max={max(token_counts)}, mean={np.mean(token_counts):.1f}, total={sum(token_counts):,}")

selected = sum(1 for r in corpus if r.get("is_selected", False))
print(f"\nSelected (relevant): {selected:,} ({selected/len(corpus):.2%})")
print(f"Unique passage IDs: {len(set(r['passage_id'] for r in corpus)):,}")
print(f"Canonical documents: {len(set(r['canonical_query_id'] for r in corpus)):,}")

# NFKC check
nfkc_needed = sum(1 for r in corpus if not unicodedata.is_normalized("NFKC", r["text"]))
print(f"Need NFKC normalization: {nfkc_needed:,}")

# Mixed script check (sample 5000)
mixed = 0
for r in corpus[:5000]:
    scripts = set()
    for ch in r["text"]:
        if ch.isalpha():
            cp = ord(ch)
            if 0x0041 <= cp <= 0x007A: scripts.add("latin")
            for sn, (s, e) in INDIC_SCRIPT_RANGES.items():
                if s <= cp <= e: scripts.add(sn)
    if len(scripts) > 1: mixed += 1
print(f"Mixed scripts (5k sample): {mixed}")

# === Duplicate Analysis ===
print("\n--- DUPLICATE ANALYSIS ---")
text_to_ids = defaultdict(list)
for r in corpus:
    text_to_ids[r["text"]].append(r["passage_id"])
exact_dupes = sum(len(ids)-1 for ids in text_to_ids.values() if len(ids) > 1)
print(f"Exact duplicate texts: {sum(1 for ids in text_to_ids.values() if len(ids)>1):,}")
print(f"Exact duplicate passages removed: {exact_dupes:,}")

norm_to_ids = defaultdict(list)
for r in corpus:
    norm = unicodedata.normalize("NFKC", r["text"])
    norm = re.sub(r"\s+", " ", norm.lower()).strip()
    norm_to_ids[norm].append(r["passage_id"])
norm_dupes = sum(len(ids)-1 for ids in norm_to_ids.values() if len(ids) > 1)
print(f"Normalized duplicate texts: {sum(1 for ids in norm_to_ids.values() if len(ids)>1):,}")
print(f"Normalized duplicate passages: {norm_dupes:,}")
print(f"Unique after NFKC dedup: {len(norm_to_ids):,}")

# === Query Analysis ===
print("\n--- QUERY ANALYSIS ---")
print(f"Total queries: {len(queries):,}")
print(f"Query types: {dict(Counter(r.get('query_type','?') for r in queries))}")
qlang = Counter(r["language"] for r in queries)
print("Queries per language:")
for lang in ALL_LANGUAGES:
    print(f"  {lang:>3}: {qlang.get(lang,0):>8,}")
qchars = [len(r["text"]) for r in queries]
qtokens = [len(r["text"].split()) for r in queries]
print(f"Query chars: min={min(qchars)}, max={max(qchars)}, mean={np.mean(qchars):.1f}")
print(f"Query tokens: min={min(qtokens)}, max={max(qtokens)}, mean={np.mean(qtokens):.1f}")

# === Qrels Analysis ===
print("\n--- QRELS ANALYSIS ---")
print(f"Total qrels: {len(qrels):,}")
rel_dist = Counter(r["relevance"] for r in qrels)
print(f"Relevance distribution: {dict(rel_dist)}")

qrels_per_q = Counter(r["query_id"] for r in qrels)
print(f"Qrels/query: min={min(qrels_per_q.values())}, max={max(qrels_per_q.values())}, mean={np.mean(list(qrels_per_q.values())):.1f}")

relevant_per_q = defaultdict(int)
for r in qrels:
    if r["relevance"] == 1:
        relevant_per_q[r["query_id"]] += 1
print(f"Relevant/query: min={min(relevant_per_q.values())}, max={max(relevant_per_q.values())}, mean={np.mean(list(relevant_per_q.values())):.1f}")
print(f"Queries with relevant: {len(relevant_per_q):,}")
print(f"Queries without relevant: {len(queries)-len(relevant_per_q):,}")

# Cross-language qrels
cross_rel = defaultdict(int)
for r in qrels:
    if r["relevance"] == 1:
        qid = r["query_id"]
        pid = r["passage_id"]
        q_lang = qid.split("_")[-1]
        p_lang = pid.split("_")[1] if "_" in pid else "?"
        if q_lang != p_lang:
            cross_rel[f"{q_lang}->{p_lang}"] += 1
print(f"\nCross-language relevant qrels ({len(cross_rel)} pairs):")
for pair in sorted(cross_rel.keys()):
    print(f"  {pair}: {cross_rel[pair]:>6,}")

# Save results
METADATA_DIR.mkdir(parents=True, exist_ok=True)
results = {
    "total_passages": len(corpus),
    "passages_per_language": dict(lang_counts),
    "unique_passages": len(set(r["passage_id"] for r in corpus)),
    "canonical_documents": len(set(r["canonical_query_id"] for r in corpus)),
    "selected_passages": selected,
    "selection_rate": selected/len(corpus),
    "needs_nfkc": nfkc_needed,
    "exact_duplicates": exact_dupes,
    "normalized_duplicates": norm_dupes,
    "unique_after_nfkc_dedup": len(norm_to_ids),
    "total_queries": len(queries),
    "query_types": dict(Counter(r.get("query_type","?") for r in queries)),
    "total_qrels": len(qrels),
    "queries_with_relevant": len(relevant_per_q),
    "queries_without_relevant": len(queries)-len(relevant_per_q),
    "cross_lang_relevant": dict(cross_rel),
    "char_stats": {"min": min(char_counts), "max": max(char_counts), "mean": float(np.mean(char_counts)), "total": sum(char_counts)},
    "token_stats": {"min": min(token_counts), "max": max(token_counts), "mean": float(np.mean(token_counts)), "total": sum(token_counts)},
    "query_char_stats": {"min": min(qchars), "max": max(qchars), "mean": float(np.mean(qchars))},
    "query_token_stats": {"min": min(qtokens), "max": max(qtokens), "mean": float(np.mean(qtokens))},
}

with open(METADATA_DIR / "inspection_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nResults saved to {METADATA_DIR / 'inspection_results.json'}")
print("=" * 80)
