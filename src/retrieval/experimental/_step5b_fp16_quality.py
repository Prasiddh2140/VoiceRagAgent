"""
STEP 5b: Cross-encoder fp16 small-depth QUALITY experiment (30 queries).

Configurations:
  A. Dense-only (GPU optimized) top-10
  B. Dense top-10 + fp16 rerank@10 (reorder within dense top-10)
  C. Dense top-5 + fp16 rerank@5
  D. Dense top-10 + fp16 rerank@10, but ALSO expand pool: dense top-20 with fp16

Wait - D would be fp16 rerank@20 = 217ms, over budget. So test:
  A. Dense-only top-10
  B. Dense top-10 + fp16 rerank@10
  C. Dense top-5 + fp16 rerank@5
  E. Dense top-10 + BM25 top-5 expansion + fp16 rerank@15 (hybrid pool, ~150ms est)

Reports Recall@3/5/10, MRR@10, per-config latency.

Estimated runtime: 3-4 min.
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

N_QUERIES = 30
EVAL_KS = [3, 5, 10]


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


def select_queries(queries, qrels, n=30):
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


def compute_rm(pids, rel):
    res = {}
    for k in EVAL_KS:
        res[f"recall@{k}"] = len(set(pids[:k]) & rel) / len(rel)
    mrr = 0.0
    for rank, pid in enumerate(pids[:10], 1):
        if pid in rel:
            mrr = 1.0 / rank
            break
    res["mrr@10"] = mrr
    return res


def agg(ml):
    return {k: float(np.mean([m[k] for m in ml if k in m])) for k in ml[0]}


def stats(name, arr):
    a = np.array(arr)
    print(f"  {name:<32s} mean={np.mean(a):7.1f}  p50={np.percentile(a,50):7.1f}  "
          f"p95={np.percentile(a,95):7.1f}  p99={np.percentile(a,99):7.1f}  max={np.max(a):7.1f}")


def main():
    print("=" * 80)
    print("STEP 5b: fp16 CROSS-ENCODER SMALL-DEPTH QUALITY (30 queries)")
    print("=" * 80)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, N_QUERIES)
    print(f"Queries: {len(test_queries)}")

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.bm25_retriever import ProductionBM25Retriever
    from sentence_transformers import CrossEncoder

    print("\n--- Loading OptimizedDenseRetriever ---")
    opt = OptimizedDenseRetriever(
        BASE / "data" / "models" / "multilingual_retriever" / "full_train",
        PROD / "indexes" / "dense" / "passage_flat.index",
        PROD / "indexes" / "dense" / "passage_ids.json",
        PROD / "corpus" / "corpus.jsonl",
    )
    opt.load()

    print("\n--- Loading BM25 ---")
    bm25 = ProductionBM25Retriever()
    bm25.load(PROD / "indexes" / "bm25_index.pkl")

    print("\n--- Loading fp16 reranker ---")
    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device=device,
        max_length=512,
        model_kwargs={"torch_dtype": torch.float16},
    )

    # Warmup
    print("Warmup...")
    for q in test_queries[:2]:
        hits, _ = opt.retrieve(q["text"], top_k=20)
        pairs = [(q["text"], h["text"]) for h in hits[:10]]
        with torch.inference_mode():
            reranker.predict(pairs, show_progress_bar=False)
    print("Warmup done")

    # ── Run configs ──
    results = {c: [] for c in ["A_dense", "B_rerank10", "C_rerank5", "E_hybrid15"]}
    lat = {c: [] for c in results}
    dense_times = []

    for i, q in enumerate(test_queries):
        qid = q["query_id"]
        rel = qrels[qid]
        qlang = q["language"]

        t0 = time.perf_counter()
        hits100, dlat = opt.retrieve(q["text"], top_k=100)
        dense_times.append(dlat["total_dense_ms"])

        # A: dense top-10
        a_pids = [h["passage_id"] for h in hits100[:10]]
        lat["A_dense"].append((time.perf_counter() - t0) * 1000)

        # B: fp16 rerank @10 (pool = dense top-10)
        t0 = time.perf_counter()
        pairs = [(q["text"], h["text"]) for h in hits100[:10]]
        with torch.inference_mode():
            scores = reranker.predict(pairs, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        b_hits = [hits100[i] for i in order]
        b_pids = [h["passage_id"] for h in b_hits]
        lat["B_rerank10"].append((time.perf_counter() - t0) * 1000)

        # C: fp16 rerank @5 (pool = dense top-5)
        t0 = time.perf_counter()
        pairs = [(q["text"], h["text"]) for h in hits100[:5]]
        with torch.inference_mode():
            scores = reranker.predict(pairs, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        c_hits = [hits100[i] for i in order]
        c_pids = [h["passage_id"] for h in c_hits]
        lat["C_rerank5"].append((time.perf_counter() - t0) * 1000)

        # E: hybrid pool (dense top-10 + BM25 top-5, dedup) -> fp16 rerank
        t0 = time.perf_counter()
        bm25_hits = bm25.retrieve(q["text"], qlang, top_k=5)
        seen = set(h["passage_id"] for h in hits100[:10])
        pool = list(hits100[:10])
        for h in bm25_hits:
            if h["passage_id"] not in seen:
                seen.add(h["passage_id"])
                pool.append(h)
        pairs = [(q["text"], h["text"]) for h in pool]
        with torch.inference_mode():
            scores = reranker.predict(pairs, show_progress_bar=False)
        order = np.argsort(-np.asarray(scores))
        e_hits = [pool[i] for i in order]
        e_pids = [h["passage_id"] for h in e_hits]
        lat["E_hybrid15"].append((time.perf_counter() - t0) * 1000)

        results["A_dense"].append(compute_rm(a_pids, rel))
        results["B_rerank10"].append(compute_rm(b_pids, rel))
        results["C_rerank5"].append(compute_rm(c_pids, rel))
        results["E_hybrid15"].append(compute_rm(e_pids, rel))

    # ── Results ──
    print("\n" + "=" * 80)
    print("QUALITY RESULTS")
    print("=" * 80)
    print(f"\n  {'Config':<34s} {'R@3':>8s} {'R@5':>8s} {'R@10':>8s} {'MRR@10':>8s} "
          f"{'rerank p50':>10s} {'rerank p95':>10s}")
    print("  " + "-" * 90)

    for name, pretty in [
        ("A_dense", "Dense-only (GPU)"),
        ("B_rerank10", "Dense top-10 + fp16 rerank@10"),
        ("C_rerank5", "Dense top-5 + fp16 rerank@5"),
        ("E_hybrid15", "Dense+BM25 pool + fp16 rerank"),
    ]:
        a = agg(results[name])
        arr = np.array(lat[name])
        print(f"  {pretty:<34s} {a.get('recall@3',0):>8.4f} {a.get('recall@5',0):>8.4f} "
              f"{a.get('recall@10',0):>8.4f} {a.get('mrr@10',0):>8.4f} "
              f"{np.percentile(arr,50):>9.1f}ms {np.percentile(arr,95):>9.1f}ms")

    print("\n  Reference (Phase 7 fp32 cross-encoder @50, NOT production-feasible):")
    print(f"  {'Dense + bge-reranker-v2-m3@50':<34s} {'0.0905':>8s} {'0.1238':>8s} "
          f"{'0.2405':>8s} {'0.6967':>8s} {'1991ms':>10s}")

    print("\n" + "=" * 80)
    print("DELTA vs DENSE-ONLY")
    print("=" * 80)
    base = agg(results["A_dense"])
    for name, pretty in [
        ("B_rerank10", "fp16 rerank@10"),
        ("C_rerank5", "fp16 rerank@5"),
        ("E_hybrid15", "hybrid+fp16 rerank"),
    ]:
        a = agg(results[name])
        print(f"  {pretty:<24s} dR@3={a['recall@3']-base['recall@3']:+.4f}  "
              f"dR@10={a['recall@10']-base['recall@10']:+.4f}  "
              f"dMRR={a['mrr@10']-base['mrr@10']:+.4f}  "
              f"({(a['mrr@10']-base['mrr@10'])/base['mrr@10']*100:+.0f}% MRR)")

    print("\n  Per-query MRR@10 (vs dense):")
    for name in ["B_rerank10", "C_rerank5", "E_hybrid15"]:
        imp = sum(1 for d, r in zip(results["A_dense"], results[name]) if r["mrr@10"] > d["mrr@10"])
        wor = sum(1 for d, r in zip(results["A_dense"], results[name]) if r["mrr@10"] < d["mrr@10"])
        print(f"    {name:<18s} improved={imp:>2d}  worsened={wor:>2d}  same={N_QUERIES-imp-wor:>2d}")

    # Pipeline latency
    print("\n" + "=" * 80)
    print("PIPELINE LATENCY (p50) - dense + rerank + evidence(15.4ms)")
    print("=" * 80)
    dense_p50 = np.percentile(dense_times, 50)
    print(f"  Dense (GPU optimized):  {dense_p50:.1f} ms")
    for name in ["B_rerank10", "C_rerank5", "E_hybrid15"]:
        rp50 = np.percentile(lat[name], 50)
        print(f"  + {name:<18s} {rp50:6.1f} ms -> total {dense_p50 + rp50 + 15.4:6.1f} ms (p50)")
        rp95 = np.percentile(lat[name], 95)
        print(f"    p95: rerank={rp95:.1f} -> total {dense_p50 + rp95 + 15.4:6.1f} ms (est)")

    print("\n" + "=" * 80)
    print("STEP 5b COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()