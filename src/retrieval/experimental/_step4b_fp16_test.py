"""
STEP 4b: Cross-encoder fp16 + small-depth latency test.

The bge-reranker-v2-m3 runs ~46ms/pair in fp32. Test:
  - fp16 inference (no download, same model)
  - depths 5/10/20/50
  - measure p50/p95 per depth

Decision: does any depth+precision combo fit within the ~150ms rerank budget?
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
import torch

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


def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<32s} mean={np.mean(a):7.1f}  p50={np.percentile(a,50):7.1f}  "
          f"p95={np.percentile(a,95):7.1f}  p99={np.percentile(a,99):7.1f}  max={np.max(a):7.1f}")


def main():
    print("=" * 80)
    print("STEP 4b: CROSS-ENCODER fp16 SMALL-DEPTH LATENCY")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, 15)
    print(f"Queries: {len(test_queries)}")

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever

    print("\n--- Loading OptimizedDenseRetriever ---")
    opt = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    opt.load()

    # Dense top-50 cache
    dense_cache = {}
    for q in test_queries:
        hits, _ = opt.retrieve(q["text"], top_k=50)
        dense_cache[q["query_id"]] = hits

    # ── fp16 cross-encoder ──
    print("\n--- Loading bge-reranker-v2-m3 in fp16 ---")
    from sentence_transformers import CrossEncoder

    t0 = time.time()
    model = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )
    print(f"Loaded in {time.time() - t0:.1f}s")

    depths = [5, 10, 20, 50]
    lat_by_depth = {d: [] for d in depths}

    for q in test_queries:
        hits = dense_cache[q["query_id"]]
        for depth in depths:
            pairs = [(q["text"], h["text"]) for h in hits[:depth]]
            t0 = time.perf_counter()
            with torch.inference_mode():
                scores = model.predict(pairs, show_progress_bar=False)
            ms = (time.perf_counter() - t0) * 1000
            lat_by_depth[depth].append(ms)

    print("\n--- fp16 latency by depth ---")
    for d in depths:
        stats(f"fp16 rerank@{d}", lat_by_depth[d])

    # fp32 comparison at depth 10 and 50
    print("\n--- fp32 comparison ---")
    del model
    torch.cuda.empty_cache()
    model32 = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
    )
    for depth in [10, 50]:
        lat = []
        for q in test_queries:
            hits = dense_cache[q["query_id"]]
            pairs = [(q["text"], h["text"]) for h in hits[:depth]]
            t0 = time.perf_counter()
            model32.predict(pairs, show_progress_bar=False)
            lat.append((time.perf_counter() - t0) * 1000)
        stats(f"fp32 rerank@{depth}", lat)

    print("\n  GPU memory after model load:")
    print(f"    Allocated: {torch.cuda.memory_allocated()/1024/1024:.0f} MB")

    print("\n" + "=" * 80)
    print("STEP 4b COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()