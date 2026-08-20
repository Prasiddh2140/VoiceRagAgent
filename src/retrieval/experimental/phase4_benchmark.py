"""
Phase 4: Language-Aware Retrieval Routing and Fusion Benchmark

Reproduces Phase 3 baselines and tests experimental retrieval strategies:
- Dense depth sweep (top-10 to top-500)
- RRF k-sweep (k=10, 30, 60, 100)
- Weighted fusion (75/25, 90/10, 95/5)
- Dense-first routing with BM25 fallback

All strategies use the same benchmark subset and evaluation methodology.
"""

import io
import json
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent.parent))

import faiss
import numpy as np

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

ARTIFACTS = {
    "bm25_index": PROD / "indexes" / "bm25_index.pkl",
    "dense_index": PROD / "indexes" / "dense" / "passage_flat.index",
    "dense_ids": PROD / "indexes" / "dense" / "passage_ids.json",
    "dense_manifest": PROD / "indexes" / "dense" / "manifest.json",
    "corpus": PROD / "corpus" / "corpus.jsonl",
    "model": BASE / "data" / "models" / "multilingual_retriever" / "full_train",
    "queries": BENCH / "queries.jsonl",
    "qrels": BENCH / "qrels.jsonl",
}

ALL_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal",
    "mar", "nep", "ori", "pan", "san", "tam", "urd",
]
WARMUP_QUERIES = 50


# ── Utility Functions ─────────────────────────────────────────────────────────

def load_queries(path):
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            queries.append(json.loads(line))
    return queries


def load_qrels(path):
    qrels = defaultdict(set)
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            qrels[rec["query_id"]].add(rec["passage_id"])
    return qrels


def load_corpus_pids(path):
    pids = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            rec = json.loads(line)
            pids.add(rec["passage_id"])
    return pids


def extract_lang(query_id):
    parts = query_id.rsplit("_", 1)
    return parts[1] if len(parts) == 2 else "unknown"


def compute_metrics(retrieved_pids, relevant_pids, k=10, max_k=10):
    """Compute Recall@k and MRR@k."""
    if not relevant_pids:
        return {}
    topk = retrieved_pids[:k]
    top5 = retrieved_pids[:5]
    hits_5 = len(set(top5) & relevant_pids)
    hits_k = len(set(topk) & relevant_pids)
    recall_5 = hits_5 / len(relevant_pids)
    recall_k = hits_k / len(relevant_pids)
    mrr = 0.0
    for rank, pid in enumerate(retrieved_pids[:10], 1):
        if pid in relevant_pids:
            mrr = 1.0 / rank
            break
    result = {
        f"recall@5": recall_5,
        f"recall@{k}": recall_k,
        f"mrr@10": mrr,
    }
    if max_k > k:
        for extra_k in [20, 50, 100]:
            if extra_k <= max_k:
                top_extra = retrieved_pids[:extra_k]
                result[f"recall@{extra_k}"] = len(set(top_extra) & relevant_pids) / len(relevant_pids)
    return result


def latency_stats(times_ms):
    arr = np.array(times_ms) if times_ms else np.array([0.0])
    return {
        "min": float(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "std": float(np.std(arr)),
        "n": len(arr),
    }


def aggregate_metrics(metric_list, k=10):
    """Average metrics across queries."""
    if not metric_list:
        return {}
    keys = metric_list[0].keys()
    agg = {}
    for key in keys:
        agg[key] = float(np.mean([m[key] for m in metric_list]))
    return agg


def normalize_scores(scores):
    """Min-max normalize a list of scores to [0, 1]."""
    if not scores:
        return []
    arr = np.array(scores)
    mn, mx = arr.min(), arr.max()
    if mx - mn < 1e-12:
        return [0.5] * len(scores)
    return ((arr - mn) / (mx - mn)).tolist()


# ── RRF Fusion ────────────────────────────────────────────────────────────────

def rrf_fuse(ranked_lists, k=60, top_k=100):
    """
    Fuse multiple ranked lists using Reciprocal Rank Fusion.
    ranked_lists: list of lists of passage IDs (1-based rank implied by position)
    Returns list of (pid, rrf_score) sorted descending.
    """
    scores = defaultdict(float)
    for ranked in ranked_lists:
        for rank, pid in enumerate(ranked, 1):
            scores[pid] += 1.0 / (k + rank)
    sorted_candidates = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return sorted_candidates


def weighted_fuse(dense_hits, bm25_hits, dense_weight, top_k=100):
    """
    Weighted linear fusion with min-max normalized scores.
    dense_hits: list of dicts with 'passage_id', 'score'
    bm25_hits: list of dicts with 'passage_id', 'score'
    """
    bm25_weight = 1.0 - dense_weight

    dense_scores = {h["passage_id"]: h["score"] for h in dense_hits}
    bm25_scores = {h["passage_id"]: h["score"] for h in bm25_hits}

    all_pids = set(dense_scores.keys()) | set(bm25_scores.keys())
    if not all_pids:
        return []

    dense_norm = {}
    if dense_scores:
        vals = list(dense_scores.values())
        mn, mx = min(vals), max(vals)
        rng = mx - mn if mx - mn > 1e-12 else 1e-12
        for pid, s in dense_scores.items():
            dense_norm[pid] = (s - mn) / rng

    bm25_norm = {}
    if bm25_scores:
        vals = list(bm25_scores.values())
        mn, mx = min(vals), max(vals)
        rng = mx - mn if mx - mn > 1e-12 else 1e-12
        for pid, s in bm25_scores.items():
            bm25_norm[pid] = (s - mn) / rng

    fused = {}
    for pid in all_pids:
        d = dense_norm.get(pid, 0.0)
        b = bm25_norm.get(pid, 0.0)
        fused[pid] = dense_weight * d + bm25_weight * b

    sorted_candidates = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:top_k]
    return sorted_candidates


# ── Dense-First Routing ──────────────────────────────────────────────────────

def dense_first_with_fallback(dense_hits, bm25_hits, threshold, dense_weight=0.8, top_k=100):
    """
    Dense-first routing: if top-1 dense score < threshold, supplement with BM25.
    Otherwise return dense results only.
    """
    if dense_hits and dense_hits[0]["score"] >= threshold:
        return [(h["passage_id"], h["score"]) for h in dense_hits[:top_k]]
    return weighted_fuse(dense_hits, bm25_hits, dense_weight, top_k)


# ── Main Benchmark ───────────────────────────────────────────────────────────

def run_benchmark():
    print("=" * 80)
    print("PHASE 4: LANGUAGE-AWARE RETRIEVAL ROUTING AND FUSION BENCHMARK")
    print("=" * 80)

    env_info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "faiss": getattr(faiss, "__version__", "unknown"),
        "cpus": os.cpu_count(),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    print(f"\n  Environment: Python {env_info['python']}, NumPy {env_info['numpy']}, "
          f"FAISS {env_info['faiss']}, CPUs={env_info['cpus']}")

    # ── Load Data ─────────────────────────────────────────────────────────
    print("\n--- Loading queries ---")
    queries = load_queries(ARTIFACTS["queries"])
    print(f"  {len(queries)} queries loaded")

    print("\n--- Loading qrels ---")
    qrels = load_qrels(ARTIFACTS["qrels"])
    print(f"  {len(qrels)} query qrels loaded")

    print("\n--- Loading corpus PIDs ---")
    corpus_pids = load_corpus_pids(ARTIFACTS["corpus"])
    print(f"  {len(corpus_pids)} corpus PIDs loaded")

    # ── Load BM25 ─────────────────────────────────────────────────────────
    print("\n--- Loading Production BM25 ---")
    from src.retrieval.bm25_retriever import ProductionBM25Retriever
    bm25 = ProductionBM25Retriever(ARTIFACTS["bm25_index"])

    # ── Load Dense ────────────────────────────────────────────────────────
    print("\n--- Loading Production Dense Retriever ---")
    from src.retrieval.dense_retriever import ProductionDenseRetriever
    dense = ProductionDenseRetriever(
        ARTIFACTS["model"], ARTIFACTS["dense_index"],
        ARTIFACTS["dense_ids"], ARTIFACTS["corpus"],
    )
    dense.load()

    # ── Warm up ───────────────────────────────────────────────────────────
    print("\n--- Warm-up (10 queries) ---")
    for q in queries[:10]:
        bm25.retrieve(q["text"], extract_lang(q["query_id"]), top_k=10)
        dense.retrieve(q["text"], top_k=10)
    print("  Warm-up complete")

    # ── Pre-compute all per-query retrievals ──────────────────────────────
    print("\n--- Pre-computing BM25 and Dense top-500 for all queries ---")
    bm25_cache = {}
    dense_cache = {}
    query_data = []

    for i, q in enumerate(queries):
        qid = q["query_id"]
        lang = q["language"]
        qtype = q.get("query_type", "UNKNOWN")
        relevant = qrels.get(qid, set())
        is_same = all(extract_lang(rid) == lang for rid in relevant) if relevant else False
        is_cross = any(extract_lang(rid) != lang for rid in relevant) if relevant else False

        bm25_hits = bm25.retrieve(q["text"], lang, top_k=500)
        bm25_cache[qid] = bm25_hits

        dense_hits, dense_lat = dense.retrieve(q["text"], top_k=500)
        dense_cache[qid] = (dense_hits, dense_lat)

        query_data.append({
            "qid": qid, "lang": lang, "qtype": qtype,
            "relevant": relevant, "is_same": is_same, "is_cross": is_cross,
            "text": q["text"],
        })

        if (i + 1) % 20 == 0:
            print(f"  Computed {i + 1}/{len(queries)} queries")

    print(f"  All {len(queries)} queries pre-computed")

    # ── Helper: evaluate a strategy ────────────────────────────────────────
    def evaluate_strategy(name, get_results_fn, k_values=None):
        """Evaluate a strategy across all queries with relevant passages."""
        if k_values is None:
            k_values = [5, 10]
        all_metrics = {k: [] for k in k_values}
        all_metrics[10] = all_metrics.get(10, [])  # ensure k=10 always present
        by_lang = defaultdict(lambda: {k: [] for k in k_values})
        by_type = defaultdict(lambda: {k: [] for k in k_values})
        latencies = []

        for i, qd in enumerate(query_data):
            if not qd["relevant"]:
                continue

            t0 = time.perf_counter()
            result_pids = get_results_fn(qd)
            t_ms = (time.perf_counter() - t0) * 1000

            if i >= WARMUP_QUERIES:
                latencies.append(t_ms)
                for k in k_values:
                    m = compute_metrics(result_pids, qd["relevant"], k=k, max_k=max(k_values))
                    all_metrics[k].append(m)
                    by_lang[qd["lang"]][k].append(m)
                    by_type[qd["qtype"]][k].append(m)

        agg = {}
        for k in k_values:
            agg[k] = aggregate_metrics(all_metrics[k], k=k)
        lat = latency_stats(latencies)
        lang_agg = {}
        for lang in ALL_LANGUAGES:
            lang_agg[lang] = {}
            for k in k_values:
                lang_agg[lang][k] = aggregate_metrics(by_lang[lang][k], k=k) if by_lang[lang][k] else {}
        type_agg = {}
        for qtype in ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]:
            type_agg[qtype] = {}
            for k in k_values:
                type_agg[qtype][k] = aggregate_metrics(by_type[qtype][k], k=k) if by_type[qtype][k] else {}

        return {
            "name": name,
            "aggregate": agg,
            "latency": lat,
            "per_language": lang_agg,
            "per_query_type": type_agg,
        }

    # ══════════════════════════════════════════════════════════════════════
    # A. REPRODUCE PHASE 3 BASELINES
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("A. REPRODUCING PHASE 3 BASELINES")
    print("=" * 80)

    # A1: BM25 Only
    def bm25_only_results(qd):
        return [h["passage_id"] for h in bm25_cache[qd["qid"]][:10]]

    bm25_result = evaluate_strategy("BM25 Only", bm25_only_results)
    print(f"\n  BM25 Only:   R@5={bm25_result['aggregate'][5]['recall@5']:.4f}  "
          f"R@10={bm25_result['aggregate'][10]['recall@10']:.4f}  "
          f"MRR@10={bm25_result['aggregate'][10]['mrr@10']:.4f}  "
          f"p50={bm25_result['latency']['p50']:.3f}ms")

    # A2: Dense Only (top-10)
    def dense_only_10_results(qd):
        return [h["passage_id"] for h in dense_cache[qd["qid"]][0][:10]]

    dense_10_result = evaluate_strategy("Dense Top-10", dense_only_10_results)
    print(f"  Dense Top-10: R@5={dense_10_result['aggregate'][5]['recall@5']:.4f}  "
          f"R@10={dense_10_result['aggregate'][10]['recall@10']:.4f}  "
          f"MRR@10={dense_10_result['aggregate'][10]['mrr@10']:.4f}  "
          f"p50={dense_10_result['latency']['p50']:.3f}ms")

    # A3: Standard RRF (k=60, depth=100)
    def rrf_60_results(qd):
        dense_pids = [h["passage_id"] for h in dense_cache[qd["qid"]][0][:100]]
        bm25_pids = [h["passage_id"] for h in bm25_cache[qd["qid"]][:100]]
        fused = rrf_fuse([dense_pids, bm25_pids], k=60, top_k=10)
        return [pid for pid, _ in fused]

    rrf_60_result = evaluate_strategy("RRF k=60", rrf_60_results)
    print(f"  RRF k=60:    R@5={rrf_60_result['aggregate'][5]['recall@5']:.4f}  "
          f"R@10={rrf_60_result['aggregate'][10]['recall@10']:.4f}  "
          f"MRR@10={rrf_60_result['aggregate'][10]['mrr@10']:.4f}  "
          f"p50={rrf_60_result['latency']['p50']:.3f}ms")

    # ══════════════════════════════════════════════════════════════════════
    # B. RRF K-VALUE SWEEP
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("B. RRF K-VALUE SWEEP (depth=100)")
    print("=" * 80)

    rrf_sweep_results = {}
    for k_val in [10, 30, 60, 100]:
        def make_rrf(kk):
            def fn(qd):
                dense_pids = [h["passage_id"] for h in dense_cache[qd["qid"]][0][:100]]
                bm25_pids = [h["passage_id"] for h in bm25_cache[qd["qid"]][:100]]
                fused = rrf_fuse([dense_pids, bm25_pids], k=kk, top_k=10)
                return [pid for pid, _ in fused]
            return fn
        result = evaluate_strategy(f"RRF k={k_val}", make_rrf(k_val))
        rrf_sweep_results[k_val] = result
        print(f"  RRF k={k_val:>3}:  R@5={result['aggregate'][5]['recall@5']:.4f}  "
              f"R@10={result['aggregate'][10]['recall@10']:.4f}  "
              f"MRR@10={result['aggregate'][10]['mrr@10']:.4f}  "
              f"p50={result['latency']['p50']:.3f}ms")

    # ══════════════════════════════════════════════════════════════════════
    # C. WEIGHTED FUSION EXPERIMENTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("C. WEIGHTED FUSION EXPERIMENTS (depth=100)")
    print("=" * 80)

    weighted_results = {}
    for dw in [0.75, 0.90, 0.95]:
        def make_weighted(ww):
            def fn(qd):
                dense_hits = dense_cache[qd["qid"]][0][:100]
                bm25_hits = bm25_cache[qd["qid"]][:100]
                fused = weighted_fuse(dense_hits, bm25_hits, ww, top_k=10)
                return [pid for pid, _ in fused]
            return fn
        result = evaluate_strategy(f"Weighted {dw:.0%}/{1-dw:.0%}", make_weighted(dw))
        weighted_results[dw] = result
        print(f"  Dense {dw:.0%}/BM25 {1-dw:.0%}: R@5={result['aggregate'][5]['recall@5']:.4f}  "
              f"R@10={result['aggregate'][10]['recall@10']:.4f}  "
              f"MRR@10={result['aggregate'][10]['mrr@10']:.4f}  "
              f"p50={result['latency']['p50']:.3f}ms")

    # ══════════════════════════════════════════════════════════════════════
    # D. DENSE-FIRST ROUTING EXPERIMENTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("D. DENSE-FIRST ROUTING EXPERIMENTS")
    print("=" * 80)

    # First, analyze dense top-1 score distribution to find good thresholds
    top1_scores = []
    for qd in query_data:
        hits = dense_cache[qd["qid"]][0]
        if hits:
            top1_scores.append(hits[0]["score"])
    top1_arr = np.array(top1_scores)
    print(f"\n  Dense top-1 score distribution:")
    print(f"    min={top1_arr.min():.4f}  p25={np.percentile(top1_arr,25):.4f}  "
          f"p50={np.percentile(top1_arr,50):.4f}  p75={np.percentile(top1_arr,75):.4f}  "
          f"max={top1_arr.max():.4f}")

    routing_results = {}
    for threshold in [0.3, 0.4, 0.5]:
        def make_routing(tt):
            def fn(qd):
                dense_hits = dense_cache[qd["qid"]][0][:100]
                bm25_hits = bm25_cache[qd["qid"]][:100]
                fused = dense_first_with_fallback(dense_hits, bm25_hits, tt, dense_weight=0.9, top_k=10)
                return [pid for pid, _ in fused]
            return fn
        result = evaluate_strategy(f"Dense-first threshold={threshold}", make_routing(threshold))
        routing_results[threshold] = result
        # Count how many queries use fallback
        n_fallback = 0
        for qd in query_data:
            hits = dense_cache[qd["qid"]][0]
            if hits and hits[0]["score"] < threshold:
                n_fallback += 1
        print(f"  Threshold={threshold}: R@5={result['aggregate'][5]['recall@5']:.4f}  "
              f"R@10={result['aggregate'][10]['recall@10']:.4f}  "
              f"MRR@10={result['aggregate'][10]['mrr@10']:.4f}  "
              f"p50={result['latency']['p50']:.3f}ms  (fallback: {n_fallback}/{len(queries)})")

    # ══════════════════════════════════════════════════════════════════════
    # E. DENSE RETRIEVAL DEPTH EXPERIMENT
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("E. DENSE RETRIEVAL DEPTH EXPERIMENT")
    print("=" * 80)

    depth_results = {}
    for depth in [10, 50, 100, 200, 500]:
        def make_depth(dd):
            def fn(qd):
                return [h["passage_id"] for h in dense_cache[qd["qid"]][0][:dd]]
            return fn
        k_vals = [5, 10]
        if depth >= 50:
            k_vals.append(20)
        if depth >= 100:
            k_vals.append(50)
        if depth >= 200:
            k_vals.append(100)
        result = evaluate_strategy(f"Dense top-{depth}", make_depth(depth), k_values=k_vals)
        depth_results[depth] = result
        agg = result['aggregate']
        line = f"  Depth {depth:>4}: "
        for k in sorted(agg.keys()):
            if isinstance(agg[k], dict) and f"recall@{k}" in agg[k]:
                line += f"R@{k}={agg[k][f'recall@{k}']:.4f}  "
        line += f"MRR@10={agg.get(10, {}).get('mrr@10', 0):.4f}  p50={result['latency']['p50']:.3f}ms"
        print(line)

    # ══════════════════════════════════════════════════════════════════════
    # F. PER-LANGUAGE ANALYSIS (Dense top-100)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("F. PER-LANGUAGE ANALYSIS (Dense top-100)")
    print("=" * 80)

    depth_100_result = depth_results[100]
    for lang in ALL_LANGUAGES:
        lang_data = depth_100_result["per_language"].get(lang, {})
        r10 = lang_data.get(10, {}).get("recall@10", 0)
        mrr = lang_data.get(10, {}).get("mrr@10", 0)
        r100 = lang_data.get(100, {}).get("recall@100", 0) if 100 in lang_data else 0
        # count queries for this lang
        n_lang = sum(1 for qd in query_data if qd["lang"] == lang and qd["relevant"])
        print(f"  {lang}: R@10={r10:.4f}  R@100={r100:.4f}  MRR@10={mrr:.4f}  (n={n_lang})")

    # ══════════════════════════════════════════════════════════════════════
    # G. PER-QUERY-TYPE ANALYSIS (Dense top-100)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("G. PER-QUERY-TYPE ANALYSIS (Dense top-100)")
    print("=" * 80)

    for qtype in ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]:
        type_data = depth_100_result["per_query_type"].get(qtype, {})
        r10 = type_data.get(10, {}).get("recall@10", 0)
        mrr = type_data.get(10, {}).get("mrr@10", 0)
        n_type = sum(1 for qd in query_data if qd["qtype"] == qtype and qd["relevant"])
        print(f"  {qtype:12s}: R@10={r10:.4f}  MRR@10={mrr:.4f}  (n={n_type})")

    # ══════════════════════════════════════════════════════════════════════
    # H. PRIME MINISTER ADVERSARIAL TEST
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("H. PRIME MINISTER ADVERSARIAL TEST")
    print("=" * 80)

    pm_queries = [
        ("Who is the current Prime Minister of India?", "eng"),
        ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
         "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
         "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
        ("Bharat ke vartaman pradhanmantri kaun hain?", "hin_romanized"),
    ]

    pm_results = {}
    for text, lang in pm_queries:
        print(f"\n  Query ({lang}): {text}")

        bm25_hits = bm25.retrieve(text, "hin" if "hin" in lang else "eng", top_k=10)
        dense_hits, dense_lat = dense.retrieve(text, top_k=10)

        bm25_pids = [h["passage_id"] for h in bm25_hits]
        dense_pids = [h["passage_id"] for h in dense_hits]
        dense_scores = [h["score"] for h in dense_hits]
        dense_langs = [h["language"] for h in dense_hits]

        # RRF k=60
        fused_60 = rrf_fuse([dense_pids[:100], bm25_pids[:100]], k=60, top_k=10)
        rrf_pids = [pid for pid, _ in fused_60]

        print("  BM25 top-10:")
        for h in bm25_hits:
            print(f"    {h['passage_id']:30s} score={h['score']:.4f} lang={h['language']} text={h['text'][:50]}...")
        print("  Dense top-10:")
        for h in dense_hits:
            print(f"    {h['passage_id']:30s} score={h['score']:.4f} lang={h['language']} text={h['text'][:50]}...")
        print(f"  Dense top-1 score: {dense_scores[0]:.4f}" if dense_scores else "  Dense: no results")
        print(f"  Dense languages: {dense_langs[:10]}")
        print(f"  Dense score distribution: {[f'{s:.3f}' for s in dense_scores[:10]]}")
        print(f"  Latency: {dense_lat['total_dense_ms']:.1f}ms")

        pm_results[f"{lang}:{text[:40]}"] = {
            "bm25_top10": bm25_pids,
            "bm25_top_scores": [h["score"] for h in bm25_hits[:3]],
            "dense_top10": dense_pids,
            "dense_top_scores": dense_scores,
            "dense_langs": dense_langs,
            "rrf_top10": rrf_pids,
            "dense_latency_ms": dense_lat["total_dense_ms"],
        }

    # ══════════════════════════════════════════════════════════════════════
    # I. COMPILE RESULTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("I. COMPILING RESULTS")
    print("=" * 80)

    results = {
        "phase": 4,
        "description": "Language-Aware Retrieval Routing and Fusion Benchmark",
        "environment": env_info,
        "benchmark": {
            "queries": len(queries),
            "qrels_entries": sum(len(v) for v in qrels.values()),
            "queries_with_relevant": len([q for q in queries if qrels.get(q["query_id"])]),
            "warmup_queries": WARMUP_QUERIES,
            "measured_queries": len([q for q in query_data if q["relevant"]]) - WARMUP_QUERIES,
        },
        "baselines": {
            "bm25": {
                "aggregate": bm25_result["aggregate"],
                "latency": bm25_result["latency"],
            },
            "dense_top10": {
                "aggregate": dense_10_result["aggregate"],
                "latency": dense_10_result["latency"],
            },
            "rrf_k60": {
                "aggregate": rrf_60_result["aggregate"],
                "latency": rrf_60_result["latency"],
            },
        },
        "rrf_sweep": {},
        "weighted_fusion": {},
        "routing": {},
        "dense_depth": {},
        "prime_minister": pm_results,
    }

    # RRF sweep
    for k_val, res in rrf_sweep_results.items():
        results["rrf_sweep"][f"k={k_val}"] = {
            "aggregate": res["aggregate"],
            "latency": res["latency"],
        }

    # Weighted fusion
    for dw, res in weighted_results.items():
        results["weighted_fusion"][f"dense_{int(dw*100)}_bm25_{int((1-dw)*100)}"] = {
            "aggregate": res["aggregate"],
            "latency": res["latency"],
        }

    # Routing
    for thr, res in routing_results.items():
        results["routing"][f"threshold_{thr}"] = {
            "aggregate": res["aggregate"],
            "latency": res["latency"],
        }

    # Dense depth
    for depth, res in depth_results.items():
        results["dense_depth"][f"depth_{depth}"] = {
            "aggregate": res["aggregate"],
            "latency": res["latency"],
        }

    # Save results
    results_path = BASE / "docs" / "retrieval" / "phase4_retrieval_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n  Results saved to {results_path}")

    # ══════════════════════════════════════════════════════════════════════
    # J. SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("J. STRATEGY COMPARISON TABLE")
    print("=" * 80)

    def fmt(val, decimals=4):
        if val is None or val == 0:
            return "-"
        return f"{val:.{decimals}f}"

    header = f"{'Strategy':<30s} {'R@5':>8s} {'R@10':>8s} {'MRR@10':>8s} {'p50(ms)':>10s} {'p95(ms)':>10s} {'p99(ms)':>10s}"
    print(f"\n{header}")
    print("-" * len(header))

    def print_row(name, res):
        agg5 = res["aggregate"].get(5, {})
        agg10 = res["aggregate"].get(10, {})
        lat = res["latency"]
        r5 = agg5.get("recall@5", 0) if agg5 else 0
        r10 = agg10.get("recall@10", 0) if agg10 else 0
        mrr = agg10.get("mrr@10", 0) if agg10 else 0
        print(f"{name:<30s} {fmt(r5):>8s} {fmt(r10):>8s} {fmt(mrr):>8s} "
              f"{fmt(lat['p50'], 3):>10s} {fmt(lat['p95'], 3):>10s} {fmt(lat['p99'], 3):>10s}")

    print_row("BM25 Only", bm25_result)
    print_row("Dense Top-10", dense_10_result)
    for k_val in [10, 30, 60, 100]:
        print_row(f"RRF k={k_val}", rrf_sweep_results[k_val])
    for dw in [0.75, 0.90, 0.95]:
        print_row(f"Weighted {dw:.0%}/{1-dw:.0%}", weighted_results[dw])
    for thr in [0.3, 0.4, 0.5]:
        print_row(f"Dense-first th={thr}", routing_results[thr])

    print("\n" + "=" * 80)
    print("DENSE DEPTH TABLE")
    print("=" * 80)

    depth_header = f"{'Depth':>6s} {'R@10':>8s} {'R@50':>8s} {'R@100':>8s} {'MRR@10':>8s} {'p50(ms)':>10s}"
    print(f"\n{depth_header}")
    print("-" * len(depth_header))
    for depth in [10, 50, 100, 200, 500]:
        res = depth_results[depth]
        agg = res["aggregate"]
        r10 = agg.get(10, {}).get("recall@10", 0) if agg.get(10) else 0
        r50 = agg.get(50, {}).get("recall@50", 0) if agg.get(50) else 0
        r100 = agg.get(100, {}).get("recall@100", 0) if agg.get(100) else 0
        mrr = agg.get(10, {}).get("mrr@10", 0) if agg.get(10) else 0
        print(f"{depth:>6d} {fmt(r10):>8s} {fmt(r50):>8s} {fmt(r100):>8s} {fmt(mrr):>8s} "
              f"{fmt(res['latency']['p50'], 3):>10s}")

    print("\n" + "=" * 80)
    print("PHASE 4 STATUS: COMPLETE")
    print("=" * 80)

    return results


if __name__ == "__main__":
    results = run_benchmark()
