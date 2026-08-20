from collections import Counter
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

# Reconfigure stdout to use UTF-8 encoding on Windows to prevent UnicodeEncodeError
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(r"D:\Datasets\MSMARCO-XI")
INPUT_DIR = BASE_DIR / "data" / "processed" / "retrieval_sample"
QUERIES_FILE = INPUT_DIR / "queries.jsonl"
CORPUS_FILE = INPUT_DIR / "corpus.jsonl"
QRELS_FILE = INPUT_DIR / "qrels.jsonl"

OUTPUT_DIR = INPUT_DIR / "results"
OUTPUT_FILE = OUTPUT_DIR / "bm25_results.json"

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

# BM25 Hyperparameters
K1 = 1.5
B = 0.75

print("=" * 90)
print("MSMARCO-XI BM25 SAME-LANGUAGE RETRIEVAL BASELINE")
print("=" * 90)
print(f"BM25 params     : k1={K1}, b={B}")

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# BM25 RANKER IMPLEMENTATION
# ============================================================


class BM25Ranker:

    def __init__(self, corpus_tokens, k1=1.5, b=0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = len(corpus_tokens)
        self.doc_lengths = [len(doc) for doc in corpus_tokens]
        self.avg_doc_len = (
            sum(self.doc_lengths) / self.corpus_size
            if self.corpus_size > 0
            else 0.0
        )

        self.doc_freqs = [Counter(doc) for doc in corpus_tokens]

        # Compute document frequencies (DF) for IDF calculation
        df = Counter()
        for doc_freq in self.doc_freqs:
            df.update(doc_freq.keys())

        # Compute IDF
        self.idf = {}
        for word, count in df.items():
            # Standard Lucene/Trec_eval BM25 IDF:
            self.idf[word] = math.log(
                1
                + (self.corpus_size - count + 0.5)
                / (count + 0.5)
            )

    def get_scores(self, query_tokens):
        scores = np.zeros(self.corpus_size)
        for word in query_tokens:
            if word not in self.idf:
                continue
            idf_val = self.idf[word]
            for doc_idx, doc_freq in enumerate(self.doc_freqs):
                tf = doc_freq.get(word, 0)
                doc_len = self.doc_lengths[doc_idx]
                denom = tf + self.k1 * (
                    1 - self.b + self.b * doc_len / self.avg_doc_len
                )
                scores[doc_idx] += (
                    idf_val * tf * (self.k1 + 1) / denom
                )
        return scores


def tokenize(text):
    if not text:
        return []
    # Split on non-alphanumeric, lowercase, and filter out empty tokens
    return [w for w in re.split(r"\W+", text.lower()) if w]


# ============================================================
# LOAD DATASETS
# ============================================================

print("Loading QRELs...")
qrels_map = {}
with open(QRELS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        data = json.loads(line)
        qid = data["query_id"]
        pid = data["passage_id"]
        rel = data["relevance"]
        if rel == 1:
            if qid not in qrels_map:
                qrels_map[qid] = set()
            qrels_map[qid].add(pid)

print("Loading Queries and Corpus...")
queries = []
with open(QUERIES_FILE, "r", encoding="utf-8") as f:
    for line in f:
        queries.append(json.loads(line))

corpus = []
with open(CORPUS_FILE, "r", encoding="utf-8") as f:
    for line in f:
        corpus.append(json.loads(line))

# ============================================================
# EVALUATION METRICS HELPER
# ============================================================


def compute_metrics(retrieved_ids, target_relevant):
    total_rel = len(target_relevant)
    if total_rel == 0:
        return None

    recall_1 = sum(1 for p in retrieved_ids[:1] if p in target_relevant) / total_rel
    recall_5 = sum(1 for p in retrieved_ids[:5] if p in target_relevant) / total_rel
    recall_10 = sum(1 for p in retrieved_ids[:10] if p in target_relevant) / total_rel

    mrr_10 = 0.0
    for rank, p in enumerate(retrieved_ids[:10], 1):
        if p in target_relevant:
            mrr_10 = 1.0 / rank
            break

    dcg_10 = 0.0
    for rank, p in enumerate(retrieved_ids[:10], 1):
        if p in target_relevant:
            dcg_10 += 1.0 / np.log2(rank + 1)

    idcg_10 = sum(1.0 / np.log2(rank + 1) for rank in range(1, min(10, total_rel) + 1))
    ndcg_10 = (dcg_10 / idcg_10) if idcg_10 > 0 else 0.0

    return {
        "recall@1": recall_1,
        "recall@5": recall_5,
        "recall@10": recall_10,
        "mrr@10": mrr_10,
        "ndcg@10": ndcg_10,
    }


# ============================================================
# RUN SAME-LANGUAGE BM25 EXPERIMENTS
# ============================================================

results = []

for lang in QUERY_LANGUAGES:
    print(f"Processing same-language BM25 for: {lang} -> {lang}...")

    # Filter language queries
    lang_queries = [q for q in queries if q["language"] == lang]
    # Filter language corpus
    lang_corpus = [c for c in corpus if c["language"] == lang]

    # Pre-tokenize documents
    corpus_tokens = [tokenize(doc["text"]) for doc in lang_corpus]
    passage_ids = [doc["passage_id"] for doc in lang_corpus]

    # Build BM25 Index
    bm25 = BM25Ranker(corpus_tokens, k1=K1, b=B)

    recall1_sum = 0
    recall5_sum = 0
    recall10_sum = 0
    mrr10_sum = 0
    ndcg10_sum = 0

    evaluated_queries = 0
    skipped_queries = 0

    # Run retrieval
    for q in lang_queries:
        qid = q["query_id"]
        q_tokens = tokenize(q["text"])

        target_rel = qrels_map.get(qid, set())
        # Restrict relevance target to the current same-language corpus partition
        target_rel_in_lang = target_rel & set(passage_ids)

        if len(target_rel_in_lang) == 0:
            skipped_queries += 1
            continue

        evaluated_queries += 1

        # Score and rank
        scores = bm25.get_scores(q_tokens)
        top_indices = np.argsort(scores)[::-1][:10]
        retrieved_pids = [passage_ids[idx] for idx in top_indices]

        metrics = compute_metrics(retrieved_pids, target_rel_in_lang)
        if metrics:
            recall1_sum += metrics["recall@1"]
            recall5_sum += metrics["recall@5"]
            recall10_sum += metrics["recall@10"]
            mrr10_sum += metrics["mrr@10"]
            ndcg10_sum += metrics["ndcg@10"]

    # Calculate averages
    if evaluated_queries > 0:
        avg_recall1 = recall1_sum / evaluated_queries
        avg_recall5 = recall5_sum / evaluated_queries
        avg_recall10 = recall10_sum / evaluated_queries
        avg_mrr10 = mrr10_sum / evaluated_queries
        avg_ndcg10 = ndcg10_sum / evaluated_queries
    else:
        avg_recall1 = avg_recall5 = avg_recall10 = avg_mrr10 = avg_ndcg10 = 0.0

    print(
        f"  Completed: evaluated_queries={evaluated_queries}, "
        f"skipped_queries={skipped_queries}, Recall@10={avg_recall10:.4f}, MRR@10={avg_mrr10:.4f}"
    )

    results.append({
        "query_language": lang,
        "passage_language": lang,
        "evaluated_queries": evaluated_queries,
        "skipped_queries": skipped_queries,
        "Recall@1": avg_recall1,
        "Recall@5": avg_recall5,
        "Recall@10": avg_recall10,
        "MRR@10": avg_mrr10,
        "nDCG@10": avg_ndcg10,
    })

# Save results
print(f"Saving BM25 results to {OUTPUT_FILE}...")
bm25_manifest = {
    "parameters": {"k1": K1, "b": B},
    "results": results,
}

with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(bm25_manifest, f, ensure_ascii=False, indent=2)

print("\n" + "=" * 90)
print("BM25 RETRIEVAL BASELINE COMPLETE")
print("=" * 90)
