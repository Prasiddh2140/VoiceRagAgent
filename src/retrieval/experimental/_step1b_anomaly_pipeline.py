"""
STEP 1b: Verify the 355ms dense anomaly + measure Phase 6 evidence pipeline latency.

1. Tight loop of 15 x dense.retrieve(top_k=100) - mimics Phase 7 experiment conditions
2. ExtractiveQAPipeline.run() on same queries - component timing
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


def stats_ms(name, times):
    arr = np.array(times)
    print(f"  {name:<28s} mean={np.mean(arr):7.1f}  p50={np.percentile(arr,50):7.1f}  "
          f"p95={np.percentile(arr,95):7.1f}  p99={np.percentile(arr,99):7.1f}  "
          f"max={np.max(arr):7.1f}")


def main():
    print("=" * 80)
    print("STEP 1b: ANOMALY CHECK + PHASE 6 PIPELINE TIMING")
    print("=" * 80)

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    prof_queries = select_queries(queries, qrels, 15)
    print(f"Queries: {len(prof_queries)}")

    from src.retrieval.dense_retriever import ProductionDenseRetriever

    dense = ProductionDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()
    dense.model.to("cuda")
    dense.model.eval()

    # ── 1. Tight loop: retrieve(top_k=100) x 15, exactly like Phase 7 ──
    print("\n--- Tight loop dense.retrieve(top_k=100) x15 (Phase 7 conditions) ---")
    dense_ms = []
    emb_ms = []
    faiss_ms = []
    for q in prof_queries:
        hits, lat = dense.retrieve(q["text"], top_k=100)
        dense_ms.append(lat["total_dense_ms"])
        emb_ms.append(lat["embedding_ms"])
        faiss_ms.append(lat["faiss_ms"])
    stats_ms("total_dense_ms", dense_ms)
    stats_ms("embedding_ms", emb_ms)
    stats_ms("faiss_ms", faiss_ms)

    # ── 2. Phase 6 pipeline timing ──
    print("\n--- ExtractiveQAPipeline.run() timing (dense top-10 hits) ---")
    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline
    pipeline = ExtractiveQAPipeline(evidence_threshold=0.50)

    pipe_times = defaultdict(list)
    verdicts = defaultdict(int)
    for q in prof_queries:
        hits, _ = dense.retrieve(q["text"], top_k=10)
        result = pipeline.run(q["text"], hits, q["language"])
        for k, v in result["timings"].items():
            pipe_times[k].append(v)
        verdicts[result["verdict"]] += 1

    for k in sorted(pipe_times):
        stats_ms(k, pipe_times[k])

    print(f"\n  Verdict distribution: {dict(verdicts)}")

    print("\n" + "=" * 80)
    print("STEP 1b COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()