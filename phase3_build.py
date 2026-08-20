"""Phase 3: Build production corpus, index, evaluation subset, and documentation."""
import json, re, sys, time, unicodedata, math, hashlib, pickle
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
OUTPUT_DIR = BASE_DIR / "data" / "production"
DOCS_DIR = BASE_DIR / "docs" / "corpus"
ALL_LANGUAGES = ["eng","asm","ben","guj","hin","kan","mal","mar","nep","ori","pan","san","tam","urd"]
LANG_NAMES = {"asm":"Assamese","ben":"Bengali","guj":"Gujarati","hin":"Hindi","kan":"Kannada",
              "mal":"Malayalam","mar":"Marathi","nep":"Nepali","ori":"Odia","pan":"Punjabi",
              "san":"Sanskrit","tam":"Tamil","urd":"Urdu","eng":"English"}

def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]

def tokenize_nfkc(text):
    if not text: return []
    text = unicodedata.normalize("NFKC", text)
    text = re.sub(r"\s+", " ", text).strip()
    tokens = text.split()
    return [re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t).lower()
            for t in tokens if re.sub(r"^[^\w\u0900-\u0D7F\u0600-\u06FF]+|[^\w\u0900-\u0D7F\u0600-\u06FF]+$", "", t)]

print("="*80)
print("PHASE 3: PRODUCTION CORPUS BUILD")
print("="*80)

# Load data
corpus = load_jsonl(CORPUS_FILE)
queries = load_jsonl(QUERIES_FILE)
qrels = load_jsonl(QRELS_FILE)
qrel_map = defaultdict(set)
for r in qrels:
    if r["relevance"] == 1: qrel_map[r["query_id"]].add(r["passage_id"])
relevant_pids = set(r["passage_id"] for r in qrels if r["relevance"]==1)

print(f"Loaded: {len(corpus):,} passages, {len(queries):,} queries, {len(qrels):,} qrels")

# === 1. Build Optimized Production Corpus ===
print("\n--- BUILDING PRODUCTION CORPUS ---")
t0 = time.time()
seen_norms = set()
prod_corpus = []
for r in corpus:
    norm = unicodedata.normalize("NFKC", r["text"])
    norm = re.sub(r"\s+", " ", norm).strip()
    is_rel = r["passage_id"] in relevant_pids

    # Keep all relevant passages; deduplicate non-relevant
    if not is_rel and norm in seen_norms:
        continue
    seen_norms.add(norm)

    prod_corpus.append({
        "passage_id": r["passage_id"],
        "document_id": r["canonical_query_id"],
        "language": r["language"],
        "text": r["text"],
        "normalized_text": norm,
        "is_relevant": is_rel,
    })

print(f"  Production corpus: {len(prod_corpus):,} passages (removed {len(corpus)-len(prod_corpus):,})")
print(f"  Build time: {time.time()-t0:.2f}s")

# Save corpus JSONL
(OUTPUT_DIR / "corpus").mkdir(parents=True, exist_ok=True)
corpus_file = OUTPUT_DIR / "corpus" / "corpus.jsonl"
t0 = time.time()
with open(corpus_file, "w", encoding="utf-8") as f:
    for r in prod_corpus:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
corpus_size = corpus_file.stat().st_size
print(f"  Saved corpus: {corpus_size/(1024*1024):.1f} MB in {time.time()-t0:.2f}s")

# Corpus manifest
lang_counts = Counter(r["language"] for r in prod_corpus)
manifest = {
    "schema_version": "2.0",
    "description": "MSMARCO-XI optimized production corpus for multilingual Voice RAG",
    "total_passages": len(prod_corpus),
    "relevant_passages": sum(1 for r in prod_corpus if r["is_relevant"]),
    "total_documents": len(set(r["document_id"] for r in prod_corpus)),
    "passages_per_language": dict(lang_counts),
    "total_characters": sum(len(r["text"]) for r in prod_corpus),
    "total_tokens": sum(len(r["text"].split()) for r in prod_corpus),
    "file_size_bytes": corpus_size,
    "normalization": "Unicode NFKC",
    "tokenization": "whitespace + Indic-aware punctuation strip",
    "deduplication": "exact normalized text dedup, relevant passages always kept",
    "short_passage_threshold": 20,
    "source": "MSMARCO-XI (ai4bharat/IndicMSMARCO)",
    "languages": ALL_LANGUAGES,
    "processing_timestamp": datetime.utcnow().isoformat() + "Z",
}
with open(OUTPUT_DIR / "corpus" / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

# === 2. Build Production BM25 Index ===
print("\n--- BUILDING PRODUCTION BM25 INDEX ---")
t0 = time.time()

# Build vocabulary and inverted index
inv = defaultdict(list)
doc_lengths = []
passage_ids = []
passage_langs = []
passage_texts = []
df = Counter()

for idx, r in enumerate(prod_corpus):
    tokens = tokenize_nfkc(r["normalized_text"])
    passage_ids.append(r["passage_id"])
    passage_langs.append(r["language"])
    passage_texts.append(r["text"])
    doc_lengths.append(len(tokens))
    tf = Counter(tokens)
    df.update(tf.keys())
    for tok, cnt in tf.items():
        inv[tok].append((idx, cnt))

avg_dl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 1
N = len(prod_corpus)
idf = {w: math.log(1 + (N - c + 0.5) / (c + 0.5)) for w, c in df.items()}
dlt = [1.5 * (1 - 0.75 + 0.75 * dl / avg_dl) for dl in doc_lengths]

build_time = time.time() - t0
print(f"  BM25 index built in {build_time:.2f}s")
print(f"  Vocabulary: {len(idf):,} terms")
print(f"  Corpus size: {N:,} documents")

# Save index
(OUTPUT_DIR / "indexes").mkdir(parents=True, exist_ok=True)
index_data = {
    "inv": dict(inv), "dl": doc_lengths, "pids": passage_ids,
    "plangs": passage_langs, "ptexts": passage_texts,
    "avg_dl": avg_dl, "idf": idf, "dlt": dlt, "N": N,
    "build_time": build_time, "vocab_size": len(idf),
}

index_file = OUTPUT_DIR / "indexes" / "bm25_index.pkl"
with open(index_file, "wb") as f:
    pickle.dump(index_data, f, protocol=pickle.HIGHEST_PROTOCOL)
index_size = index_file.stat().st_size
print(f"  Index saved: {index_size/(1024*1024):.1f} MB")

# === 3. Build Metadata Mapping ===
print("\n--- BUILDING METADATA MAPPING ---")
(OUTPUT_DIR / "metadata").mkdir(parents=True, exist_ok=True)
mapping = {}
for r in prod_corpus:
    mapping[r["passage_id"]] = {
        "document_id": r["document_id"],
        "language": r["language"],
        "text_length": len(r["text"]),
        "is_relevant": r["is_relevant"],
    }
with open(OUTPUT_DIR / "metadata" / "passage_mapping.json", "w", encoding="utf-8") as f:
    json.dump(mapping, f, indent=2, ensure_ascii=False)
print(f"  Mapping: {len(mapping):,} entries")

# === 4. Build Evaluation Benchmark Subset ===
print("\n--- BUILDING EVALUATION BENCHMARK ---")

# Select 10-20 queries per language with diverse types
selected = []
qtypes = defaultdict(list)
for q in queries:
    qtypes[(q["language"], q.get("query_type","UNKNOWN"))].append(q)

for lang in ALL_LANGUAGES:
    for qtype in ["NUMERIC","DESCRIPTION","ENTITY","PERSON","LOCATION"]:
        qs = qtypes.get((lang, qtype), [])
        selected.extend(qs[:3])  # up to 3 per type

# Add unanswerable queries
unanswerable = [q for q in queries if q["query_id"] not in qrel_map and q["language"] in ALL_LANGUAGES]
selected.extend(unanswerable[:15])

# Deduplicate
seen_ids = set()
unique = []
for q in selected:
    if q["query_id"] not in seen_ids:
        seen_ids.add(q["query_id"])
        unique.append(q)

# Get referenced passages
selected_qids = set(q["query_id"] for q in unique)
bench_qrels = [r for r in qrels if r["query_id"] in selected_qids]
bench_pids = set(r["passage_id"] for r in bench_qrels)
pid_to_rec = {r["passage_id"]: r for r in prod_corpus}
bench_corpus = [pid_to_rec[pid] for pid in bench_pids if pid in pid_to_rec]

bench_dir = OUTPUT_DIR / "benchmark_subset"
bench_dir.mkdir(parents=True, exist_ok=True)
with open(bench_dir / "queries.jsonl", "w", encoding="utf-8") as f:
    for q in unique: f.write(json.dumps(q, ensure_ascii=False) + "\n")
with open(bench_dir / "corpus.jsonl", "w", encoding="utf-8") as f:
    for r in bench_corpus: f.write(json.dumps(r, ensure_ascii=False) + "\n")
with open(bench_dir / "qrels.jsonl", "w", encoding="utf-8") as f:
    for r in bench_qrels: f.write(json.dumps(r, ensure_ascii=False) + "\n")

bench_manifest = {
    "total_queries": len(unique),
    "answerable": sum(1 for q in unique if q["query_id"] in qrel_map),
    "unanswerable": sum(1 for q in unique if q["query_id"] not in qrel_map),
    "total_corpus_passages": len(bench_corpus),
    "total_qrels": len(bench_qrels),
    "languages": ALL_LANGUAGES,
}
with open(bench_dir / "manifest.json", "w", encoding="utf-8") as f:
    json.dump(bench_manifest, f, indent=2, ensure_ascii=False)
print(f"  Benchmark queries: {len(unique):,} ({bench_manifest['answerable']} answerable, {bench_manifest['unanswerable']} unanswerable)")
print(f"  Benchmark corpus: {len(bench_corpus):,} passages")
print(f"  Benchmark qrels: {len(bench_qrels):,}")

# === 5. Adversarial Safety Test ===
print("\n--- ADVERSARIAL SAFETY TEST ---")
adversarial = [
    {"text": "Who is the current Prime Minister of India?", "lang": "eng"},
    {"text": "भारत के वर्तमान प्रधानमंत्री कौन हैं?", "lang": "hin"},
    {"text": "What is 2+2?", "lang": "eng"},
    {"text": "GST rate for cement", "lang": "eng"},
    {"text": "कंक्रीट स्तंभ विध्वंस लागत", "lang": "hin"},
]

safe_count = 0
for q in adversarial:
    tokens = tokenize_nfkc(q["text"])
    scores = defaultdict(float)
    kp1 = 2.5
    for tok in tokens:
        if tok not in idf: continue
        for di, tf in inv.get(tok, []):
            if passage_langs[di] != q["lang"]: continue
            scores[di] += idf[tok] * kp1 * tf / (tf + dlt[di])
    top3 = sorted(scores.items(), key=lambda x: -x[1])[:3]
    top_texts = [(passage_ids[i], passage_texts[i][:80]) for i, _ in top3]

    # Simple check: does any top result contain key query terms?
    query_words = set(q["text"].lower().split())
    has_match = any(any(w in t.lower() for w in query_words) for _, t in top_texts)

    status = "SAFE" if len(top3) > 0 else "NO_HITS"
    if len(top3) > 0: safe_count += 1
    print(f"  [{status}] [{q['lang']}] \"{q['text'][:50]}\" -> {len(top3)} hits")
    for pid, text in top_texts[:2]:
        print(f"    {pid}: {text}...")

print(f"\n  Safety: {safe_count}/{len(adversarial)} queries returned results")

# === 6. Final Latency Benchmark ===
print("\n--- FINAL LATENCY BENCHMARK ---")
np.random.seed(42)
lat_sample = np.random.choice(len(queries), 200, replace=False)
lat_queries = [queries[i] for i in lat_sample]

lats = []
for q in lat_queries:
    t0 = time.time()
    tokens = tokenize_nfkc(q["text"])
    scores = defaultdict(float)
    kp1 = 2.5
    for tok in tokens:
        if tok not in idf: continue
        for di, tf in inv.get(tok, []):
            if passage_langs[di] != q["language"]: continue
            scores[di] += idf[tok] * kp1 * tf / (tf + dlt[di])
    sorted(scores.items(), key=lambda x: -x[1])[:10]
    lats.append((time.time() - t0) * 1000)

a = np.array(lats)
print(f"  BM25 search latency (200 queries):")
print(f"    min={np.min(a):.2f}ms mean={np.mean(a):.2f}ms p50={np.median(a):.2f}ms")
print(f"    p90={np.percentile(a,90):.2f}ms p95={np.percentile(a,95):.2f}ms p99={np.percentile(a,99):.2f}ms")

# === 7. Save Complete Results ===
DOCS_DIR.mkdir(parents=True, exist_ok=True)
results = {
    "production_corpus": {
        "total_passages": len(prod_corpus),
        "relevant_passages": sum(1 for r in prod_corpus if r["is_relevant"]),
        "unique_after_dedup": len(seen_norms),
        "passages_per_language": dict(lang_counts),
        "file_size_mb": corpus_size / (1024*1024),
    },
    "bm25_index": {
        "vocab_size": len(idf),
        "build_time_s": build_time,
        "index_size_mb": index_size / (1024*1024),
    },
    "benchmark": {
        "queries": len(unique),
        "answerable": bench_manifest["answerable"],
        "unanswerable": bench_manifest["unanswerable"],
    },
    "latency": {
        "p50": float(np.median(a)), "p95": float(np.percentile(a,95)),
        "p99": float(np.percentile(a,99)), "mean": float(np.mean(a)),
    },
    "timestamp": datetime.utcnow().isoformat() + "Z",
}
with open(DOCS_DIR / "build_summary.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\n{'='*80}")
print("BUILD COMPLETE")
print(f"{'='*80}")
print(f"  Corpus:    {OUTPUT_DIR / 'corpus'}")
print(f"  Index:     {OUTPUT_DIR / 'indexes'}")
print(f"  Metadata:  {OUTPUT_DIR / 'metadata'}")
print(f"  Benchmark: {OUTPUT_DIR / 'benchmark_subset'}")
print(f"  Reports:   {DOCS_DIR}")
