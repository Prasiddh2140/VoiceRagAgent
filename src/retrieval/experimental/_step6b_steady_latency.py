"""
STEP 6b: Steady-state end-to-end latency measurement (proper warmup).

Measures per-stage timings (dense, rerank, evidence) and e2e on 15 queries
AFTER warmup (production-equivalent: models loaded + warmed at startup).

Estimated runtime: ~1-2 min.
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

device = "cuda" if torch.cuda.is_available() else "cpu"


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
    print(f"  {name:<28s} mean={np.mean(a):7.1f}  p50={np.percentile(a,50):7.1f}  "
          f"p95={np.percentile(a,95):7.1f}  p99={np.percentile(a,99):7.1f}  max={np.max(a):7.1f}")


def main():
    print("=" * 80)
    print("STEP 6b: STEADY-STATE E2E LATENCY (dense + fp16 rerank@10 + evidence)")
    print("=" * 80)

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline
    from sentence_transformers import CrossEncoder

    print("\n--- Loading models ---")
    dense = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    dense.load()

    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )
    pipeline = ExtractiveQAPipeline(evidence_threshold=0.50)

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, 15)

    print(f"\n--- Warmup ({len(test_queries[:5])} queries) ---")
    for q in test_queries[:5]:
        hits, _ = dense.retrieve(q["text"], top_k=10)
        pairs = [(q["text"], h["text"]) for h in hits]
        with torch.inference_mode():
            scores = reranker.predict(pairs, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        r_for_pipeline = [
            {"passage_id": h["passage_id"], "score": float(scores[i]), "rank": r + 1,
             "language": h.get("language", ""), "text": h.get("text", "")}
            for r, (i, h) in enumerate(zip(order, hits))
        ]
        pipeline.run(q["text"], r_for_pipeline, q["language"])
    torch.cuda.synchronize()
    print("Warmup done")

    dense_ms, rerank_ms, ev_ms, e2e_ms = [], [], [], []

    for q in test_queries[5:]:
        t_start = time.perf_counter()

        t0 = time.perf_counter()
        hits, _ = dense.retrieve(q["text"], top_k=10)
        dense_ms.append((time.perf_counter() - t0) * 1000)

        t0 = time.perf_counter()
        pairs = [(q["text"], h["text"]) for h in hits]
        with torch.inference_mode():
            scores = reranker.predict(pairs, show_progress_bar=False)
        rerank_ms.append((time.perf_counter() - t0) * 1000)

        order = np.argsort(-np.asarray(scores))
        r_for_pipeline = [
            {"passage_id": h["passage_id"], "score": float(scores[i]), "rank": r + 1,
             "language": h.get("language", ""), "text": h.get("text", "")}
            for r, (i, h) in enumerate(zip(order, hits))
        ]
        t0 = time.perf_counter()
        pipeline.run(q["text"], r_for_pipeline, q["language"])
        ev_ms.append((time.perf_counter() - t0) * 1000)

        e2e_ms.append((time.perf_counter() - t_start) * 1000)

    print("\n" + "=" * 80)
    print("STEADY-STATE TIMINGS (post-warmup)")
    print("=" * 80)
    stats("Dense retrieval", dense_ms)
    stats("fp16 rerank@10", rerank_ms)
    stats("Evidence pipeline", ev_ms)
    stats("TOTAL e2e", e2e_ms)

    a = np.array(e2e_ms)
    p50 = np.percentile(a, 50)
    p95 = np.percentile(a, 95)
    print(f"\n  Requirement: p50 < 200ms -> {'PASS' if p50 < 200 else 'FAIL ***'} "
          f"(p50 = {p50:.1f}ms, p95 = {p95:.1f}ms)")

    print("\n" + "=" * 80)
    print("STEP 6b COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()