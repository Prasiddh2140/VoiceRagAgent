"""
STEP 4a: BM25 retriever latency check + deterministic reranking candidate signals.

Measures:
  1. BM25 index load time (190MB pickle)
  2. BM25 per-query retrieval latency (15 queries)
  3. Deterministic lexical/language rerank cost (50 candidates)
"""
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, r"D:\Datasets\MSMARCO-XI")

import numpy as np

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"


def load_all(path):
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            out.append(json.loads(l))
    return out


def load_qrels(path):
    qrels = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            qrels[r["query_id"]].add(r["passage_id"])
    return qrels


def select_queries(queries, qrels, n=15):
    answerable = [q for q in queries if q["query_id"] in qrels]
    by_lt = defaultdict(list)
    for q in answerable:
        by_lt[(q["language"], q.get("query_type", "?"))].append(q)
    selected = []
    lang_priority = ["hin", "tam", "ben", "mar", "kan", "mal", "guj",
                     "ori", "nep", "pan", "san", "urd", "asm", "eng"]
    for lang in lang_priority:
        for qtype in ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]:
            if len(selected) >= n:
                break
            key = (lang, qtype)
            if key in by_lt and by_lt[key]:
                selected.append(by_lt[key].pop(0))
    return selected[:n]


def main():
    print("=" * 80)
    print("STEP 4a: BM25 LATENCY + LIGHTWEIGHT RERANK SIGNALS")
    print("=" * 80)

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, 15)
    print(f"Queries: {len(test_queries)}")
    print(f"Languages: {sorted(set(q['language'] for q in test_queries))}")

    # ── BM25 load + retrieval ──
    from src.retrieval.bm25_retriever import ProductionBM25Retriever

    print("\n--- Loading BM25 index (190MB pickle) ---")
    t0 = time.time()
    bm25 = ProductionBM25Retriever()
    bm25.load(PROD / "indexes" / "bm25_index.pkl")
    print(f"BM25 load: {time.time() - t0:.1f}s")

    print("\n--- BM25 retrieval latency (language-filtered, top-50) ---")
    bm_times = []
    for q in test_queries:
        t0 = time.perf_counter()
        hits = bm25.retrieve(q["text"], q["language"], top_k=50)
        bm_times.append((time.perf_counter() - t0) * 1000)
    arr = np.array(bm_times)
    print(f"  BM25: mean={np.mean(arr):.1f}  p50={np.percentile(arr,50):.1f}  "
          f"p95={np.percentile(arr,95):.1f}  p99={np.percentile(arr,99):.1f}  max={np.max(arr):.1f}")

    # ── Deterministic rerank cost on dense top-50 ──
    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever

    print("\n--- Loading OptimizedDenseRetriever ---")
    opt = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    opt.load()

    print("\n--- Deterministic lexical rerank cost (50 candidates) ---")
    import re
    import unicodedata

    STOP = {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "have", "has", "had", "do", "does", "did", "will", "would", "to", "of",
        "in", "for", "on", "with", "at", "by", "from", "as", "into", "through",
        "and", "but", "or", "nor", "if", "that", "this", "these", "those",
        "what", "which", "who", "whom", "whose", "it", "its", "whats",
    }

    def tokenize(text):
        text = unicodedata.normalize("NFKC", text).lower()
        return [w for w in re.findall(r"[A-Za-z\u0900-\u0D7F\u0980-\u09FF]+", text) if w]

    rerank_times = []
    for q in test_queries:
        hits, _ = opt.retrieve(q["text"], top_k=50)
        q_tokens = set(tokenize(q["text"])) - STOP

        t0 = time.perf_counter()
        scored = []
        for h in hits:
            p_tokens = set(tokenize(h.get("text", "")))
            overlap = len(q_tokens & p_tokens) / len(q_tokens) if q_tokens else 0.0
            lang_bonus = 1.0 if h.get("language") == q["language"] else 0.0
            combo = h["score"] + 0.3 * overlap + 0.05 * lang_bonus
            scored.append((combo, h))
        scored.sort(key=lambda x: -x[0])
        rerank_times.append((time.perf_counter() - t0) * 1000)

    arr = np.array(rerank_times)
    print(f"  Lexical rerank: mean={np.mean(arr):.2f}  p50={np.percentile(arr,50):.2f}  "
          f"p95={np.percentile(arr,95):.2f}  max={np.max(arr):.2f} ms")

    print("\n" + "=" * 80)
    print("STEP 4a COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()