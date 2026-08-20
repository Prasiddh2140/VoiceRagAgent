"""
STEP 5: Controlled quality experiment — lightweight reranking under 200ms budget.

Configurations tested on 30 answerable queries:
  A. Dense-only (GPU optimized) top-10
  B. Dense + deterministic lexical/language/entity rerank @50 -> top-10
  C. Dense + BM25 RRF fusion top-10
  D. Dense + BM25 RRF -> deterministic rerank @50 -> top-10

Reference (from earlier Phase 7 experiment): Dense + cross-encoder @50:
  Recall@10=0.2405  MRR@10=0.6967  rerank p50=1991ms

Decision: does any cheap config (<=150ms rerank) beat dense-only materially,
approaching the cross-encoder's quality?

Estimated runtime: ~3-4 min (30 queries, all cheap ops).
"""
import json
import os
import re
import sys
import time
import unicodedata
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
    print(f"  {name:<30s} mean={np.mean(a):7.1f}  p50={np.percentile(a,50):7.1f}  "
          f"p95={np.percentile(a,95):7.1f}  p99={np.percentile(a,99):7.1f}  max={np.max(a):7.1f}")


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


def lexical_rerank(query, hits, top_k=10, lang=None):
    """Deterministic rerank: dense score + lexical overlap + language bonus."""
    q_tokens = set(tokenize(query)) - STOP
    scored = []
    for h in hits:
        p_tokens = set(tokenize(h.get("text", "")))
        overlap = len(q_tokens & p_tokens) / len(q_tokens) if q_tokens else 0.0
        lang_bonus = 1.0 if lang and h.get("language") == lang else 0.0
        combo = h["score"] + 0.35 * overlap + 0.10 * lang_bonus
        scored.append((combo, h))
    scored.sort(key=lambda x: -x[0])
    return [h for _, h in scored[:top_k]]


def rrf_fusion(dense_hits, bm25_hits, k_rrf=60, top_k=10):
    """RRF fusion of dense + BM25 rankings."""
    dense_ranks = {h["passage_id"]: h["rank"] for h in dense_hits}
    bm25_ranks = {h["passage_id"]: h["rank"] for h in bm25_hits}
    doc_details = {}
    for h in dense_hits:
        doc_details[h["passage_id"]] = h
    for h in bm25_hits:
        if h["passage_id"] not in doc_details:
            doc_details[h["passage_id"]] = h

    all_candidates = set(dense_ranks) | set(bm25_ranks)
    rrf = {}
    for pid in all_candidates:
        score = 0.0
        if pid in dense_ranks:
            score += 1.0 / (k_rrf + dense_ranks[pid])
        if pid in bm25_ranks:
            score += 1.0 / (k_rrf + bm25_ranks[pid])
        rrf[pid] = score

    sorted_candidates = sorted(rrf.items(), key=lambda x: -x[1])[:top_k]
    out = []
    for rank, (pid, score) in enumerate(sorted_candidates, 1):
        d = dict(doc_details[pid])
        d["score"] = float(score)
        d["rank"] = rank
        out.append(d)
    return out


def main():
    print("=" * 80)
    print("STEP 5: LIGHTWEIGHT RERANKING QUALITY EXPERIMENT (30 queries)")
    print("=" * 80)

    queries = load_all(BENCH / "queries.jsonl")
    qrels = load_qrels(BENCH / "qrels.jsonl")
    test_queries = select_queries(queries, qrels, N_QUERIES)
    print(f"Queries: {len(test_queries)}")
    print(f"Languages: {sorted(set(q['language'] for q in test_queries))}")

    from src.retrieval.experimental._opt_dense_retriever import OptimizedDenseRetriever
    from src.retrieval.bm25_retriever import ProductionBM25Retriever

    print("\n--- Loading OptimizedDenseRetriever (GPU) ---")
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

    # Warmup dense
    for q in test_queries[:2]:
        opt.retrieve(q["text"], top_k=100)

    # ── Run all configs ──
    results = {c: [] for c in ["A_dense", "B_lexical", "C_rrf", "D_rrf_lexical"]}
    lat = {c: [] for c in results}
    dense_total = []

    for i, q in enumerate(test_queries):
        qid = q["query_id"]
        rel = qrels[qid]
        qlang = q["language"]

        t0 = time.perf_counter()
        hits100, dlat = opt.retrieve(q["text"], top_k=100)
        dense_total.append(dlat["total_dense_ms"])

        # A: dense top-10
        t1 = time.perf_counter()
        a_pids = [h["passage_id"] for h in hits100[:10]]
        lat["A_dense"].append((time.perf_counter() - t0) * 1000)

        # B: lexical rerank @50
        t0 = time.perf_counter()
        b_hits = lexical_rerank(q["text"], hits100[:50], top_k=10, lang=qlang)
        b_pids = [h["passage_id"] for h in b_hits]
        lat["B_lexical"].append((time.perf_counter() - t0) * 1000)

        # C: dense + BM25 RRF
        t0 = time.perf_counter()
        bm25_hits = bm25.retrieve(q["text"], qlang, top_k=100)
        c_hits = rrf_fusion(hits100[:100], bm25_hits, top_k=10)
        c_pids = [h["passage_id"] for h in c_hits]
        lat["C_rrf"].append((time.perf_counter() - t0) * 1000)

        # D: RRF -> lexical rerank @50
        t0 = time.perf_counter()
        d_pool = rrf_fusion(hits100[:100], bm25_hits, top_k=50)
        d_hits = lexical_rerank(q["text"], d_pool, top_k=10, lang=qlang)
        d_pids = [h["passage_id"] for h in d_hits]
        lat["D_rrf_lexical"].append((time.perf_counter() - t0) * 1000)

        results["A_dense"].append(compute_rm(a_pids, rel))
        results["B_lexical"].append(compute_rm(b_pids, rel))
        results["C_rrf"].append(compute_rm(c_pids, rel))
        results["D_rrf_lexical"].append(compute_rm(d_pids, rel))

    # ── Results table ──
    print("\n" + "=" * 80)
    print("QUALITY RESULTS")
    print("=" * 80)
    print(f"\n  {'Config':<30s} {'R@3':>8s} {'R@5':>8s} {'R@10':>8s} {'MRR@10':>8s} "
          f"{'rerank p50':>10s} {'rerank p95':>10s}")
    print("  " + "-" * 84)

    for name, pretty in [
        ("A_dense", "Dense-only (GPU)"),
        ("B_lexical", "Dense + lexical rerank@50"),
        ("C_rrf", "Dense+BM25 RRF"),
        ("D_rrf_lexical", "RRF + lexical rerank@50"),
    ]:
        a = agg(results[name])
        arr = np.array(lat[name])
        print(f"  {pretty:<30s} {a.get('recall@3',0):>8.4f} {a.get('recall@5',0):>8.4f} "
              f"{a.get('recall@10',0):>8.4f} {a.get('mrr@10',0):>8.4f} "
              f"{np.percentile(arr,50):>9.1f}ms {np.percentile(arr,95):>9.1f}ms")

    print("\n  Reference (Phase 7 cross-encoder @50, NOT production-feasible):")
    print(f"  {'Dense + bge-reranker-v2-m3@50':<30s} {'0.0905':>8s} {'0.1238':>8s} "
          f"{'0.2405':>8s} {'0.6967':>8s} {'1991ms':>10s}")

    print("\n" + "=" * 80)
    print("DELTA vs DENSE-ONLY")
    print("=" * 80)
    base = agg(results["A_dense"])
    for name, pretty in [
        ("B_lexical", "lexical@50"),
        ("C_rrf", "RRF"),
        ("D_rrf_lexical", "RRF+lexical@50"),
    ]:
        a = agg(results[name])
        print(f"  {pretty:<20s} dR@3={a['recall@3']-base['recall@3']:+.4f}  "
              f"dR@10={a['recall@10']-base['recall@10']:+.4f}  "
              f"dMRR={a['mrr@10']-base['mrr@10']:+.4f}  "
              f"({(a['mrr@10']-base['mrr@10'])/base['mrr@10']*100:+.0f}% MRR)")

    # Per-query improvement
    print("\n  Per-query MRR@10 (vs dense):")
    for name in ["B_lexical", "C_rrf", "D_rrf_lexical"]:
        imp = sum(1 for d, r in zip(results["A_dense"], results[name]) if r["mrr@10"] > d["mrr@10"])
        wor = sum(1 for d, r in zip(results["A_dense"], results[name]) if r["mrr@10"] < d["mrr@10"])
        print(f"    {name:<18s} improved={imp:>2d}  worsened={wor:>2d}  same={N_QUERIES-imp-wor:>2d}")

    # Total pipeline latency estimate
    print("\n" + "=" * 80)
    print("PIPELINE LATENCY ESTIMATE (p50)")
    print("=" * 80)
    dense_p50 = np.percentile(dense_total, 50)
    print(f"  Dense retrieval (GPU):                {dense_p50:6.1f} ms")
    for name in ["B_lexical", "C_rrf", "D_rrf_lexical"]:
        rp50 = np.percentile(lat[name], 50)
        print(f"  + {name:<26s} {rp50:6.1f} ms  -> total {dense_p50 + rp50:6.1f} ms")

    print("\n" + "=" * 80)
    print("STEP 5 COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()