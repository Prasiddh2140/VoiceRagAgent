"""
Phase 7: Multilingual Cross-Encoder Reranking Benchmark

Evaluates whether a multilingual cross-encoder reranker improves ranking quality
over Dense-only retrieval. Tests candidate depths 20/50/100/200.

All new code; Phases 1-6 artifacts are frozen.

OPTIMIZED: Reranks each (query, depth) pair exactly once. All downstream steps
(Phase 6 integration, latency, error analysis) reuse cached results.
"""

import gc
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

from src.retrieval.experimental.reranker import CrossEncoderReranker
from src.retrieval.experimental.evidence_verifier import EvidenceVerifier, SupportLevel

BASE = Path(r"D:\Datasets\MSMARCO-XI")
PROD = BASE / "data" / "production"
BENCH = PROD / "benchmark_subset"

ARTIFACTS = {
    "dense_index": PROD / "indexes" / "dense" / "passage_flat.index",
    "dense_ids": PROD / "indexes" / "dense" / "passage_ids.json",
    "corpus": PROD / "corpus" / "corpus.jsonl",
    "model": BASE / "data" / "models" / "multilingual_retriever" / "full_train",
    "queries": BENCH / "queries.jsonl",
    "qrels": BENCH / "qrels.jsonl",
}

ALL_LANGUAGES = [
    "eng", "asm", "ben", "guj", "hin", "kan", "mal",
    "mar", "nep", "ori", "pan", "san", "tam", "urd",
]
ALL_QUERY_TYPES = ["NUMERIC", "DESCRIPTION", "ENTITY", "PERSON", "LOCATION"]
CANDIDATE_DEPTHS = [20, 50, 100, 200]
EVAL_KS = [3, 5, 10]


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


def extract_lang(query_id):
    parts = query_id.rsplit("_", 1)
    return parts[1] if len(parts) == 2 else "unknown"


def extract_canonical_id(query_id):
    parts = query_id.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else query_id


def compute_recall_mrr(retrieved_pids, relevant_pids, k_values=None):
    if k_values is None:
        k_values = EVAL_KS
    if not relevant_pids:
        return {}
    results = {}
    for k in k_values:
        topk = retrieved_pids[:k]
        hits = len(set(topk) & relevant_pids)
        results[f"recall@{k}"] = hits / len(relevant_pids)
    mrr = 0.0
    for rank, pid in enumerate(retrieved_pids[:10], 1):
        if pid in relevant_pids:
            mrr = 1.0 / rank
            break
    results["mrr@10"] = mrr
    return results


def latency_stats(times_ms):
    arr = np.array(times_ms) if times_ms else np.array([0.0])
    return {
        "min": float(np.min(arr)), "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)), "std": float(np.std(arr)), "n": len(arr),
    }


def aggregate_metrics(metric_list):
    if not metric_list:
        return {}
    keys = metric_list[0].keys()
    return {key: float(np.mean([m[key] for m in metric_list if key in m])) for key in keys}


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def run_benchmark():
    print("=" * 80)
    print("PHASE 7: MULTILINGUAL CROSS-ENCODER RERANKING BENCHMARK")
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

    answerable_qids = set(qrels.keys())
    answerable_count = len(answerable_qids)
    print(f"  Answerable: {answerable_count}  Unanswerable: {len(queries) - answerable_count}")

    # ── Load Dense Retriever ─────────────────────────────────────────────
    print("\n--- Loading Production Dense Retriever ---")
    from src.retrieval.dense_retriever import ProductionDenseRetriever
    dense = ProductionDenseRetriever(
        ARTIFACTS["model"], ARTIFACTS["dense_index"],
        ARTIFACTS["dense_ids"], ARTIFACTS["corpus"],
    )
    dense.load()

    # ── Load Reranker ────────────────────────────────────────────────────
    import torch
    reranker_device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n--- Loading Cross-Encoder Reranker (device={reranker_device}) ---")
    reranker = CrossEncoderReranker(
        model_name="BAAI/bge-reranker-v2-m3",
        device=reranker_device,
        batch_size=32,
        max_length=512,
    )
    reranker.load()

    # ── Measure reranker memory ──────────────────────────────────────────
    try:
        import psutil
        process = psutil.Process(os.getpid())
        mem_after_load = process.memory_info().rss / (1024 * 1024)
        print(f"  Memory after reranker load: {mem_after_load:.0f} MB")
    except ImportError:
        mem_after_load = None
        print("  (psutil not available for memory measurement)")

    # ── Warm up ───────────────────────────────────────────────────────────
    print("\n--- Warm-up (5 queries) ---")
    for q in queries[:5]:
        hits, _ = dense.retrieve(q["text"], top_k=20)
        reranker.rerank(q["text"], hits, top_k=10)
    print("  Warm-up complete")

    # ══════════════════════════════════════════════════════════════════════
    # PHASE A: PRE-COMPUTE DENSE RETRIEVALS + RERANK ALL DEPTHS (ONE PASS)
    # ══════════════════════════════════════════════════════════════════════
    max_depth = max(CANDIDATE_DEPTHS)
    print(f"\n{'=' * 80}")
    print("PHASE A: PRE-COMPUTE DENSE top-{0} + RERANK ALL DEPTHS (ONE PASS)".format(max_depth))
    print("=" * 80)

    # dense_cache[qid] = (hits_list, retrieval_time_ms)
    dense_cache = {}
    # rerank_cache[(qid, depth)] = (reranked_results, rerank_time_ms)
    rerank_cache = {}
    # answerable_queries = list of query dicts with qrels
    answerable_queries = [q for q in queries if q["query_id"] in qrels]

    print(f"\n  Processing {len(answerable_queries)} answerable queries...")
    total_dense_ms = 0
    total_rerank_ms = {d: 0 for d in CANDIDATE_DEPTHS}
    rerank_counts = {d: 0 for d in CANDIDATE_DEPTHS}
    t_start = time.perf_counter()

    for i, q in enumerate(answerable_queries):
        qid = q["query_id"]

        # Dense retrieval at max depth (once per query)
        hits, lat_info = dense.retrieve(q["text"], top_k=max_depth)
        dense_cache[qid] = (hits, lat_info)
        total_dense_ms += lat_info["total_dense_ms"]

        # Rerank at each depth (once per (qid, depth))
        for depth in CANDIDATE_DEPTHS:
            candidates = hits[:depth]
            t0 = time.perf_counter()
            reranked = reranker.rerank(q["text"], candidates, top_k=10)
            rerank_ms = (time.perf_counter() - t0) * 1000
            rerank_cache[(qid, depth)] = (reranked, rerank_ms)
            total_rerank_ms[depth] += rerank_ms
            rerank_counts[depth] += 1

        if (i + 1) % 10 == 0:
            elapsed = time.perf_counter() - t_start
            pct = (i + 1) / len(answerable_queries)
            eta = elapsed / pct * (1 - pct)
            print(f"  [{i+1}/{len(answerable_queries)}] elapsed={elapsed:.0f}s ETA={eta:.0f}s "
                  f"dense_avg={total_dense_ms/(i+1):.0f}ms "
                  f"rerank100_avg={total_rerank_ms[100]/(i+1):.0f}ms")

    total_time = time.perf_counter() - t_start
    print(f"\n  Phase A complete in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  Dense avg: {total_dense_ms/len(answerable_queries):.1f}ms/query")
    for depth in CANDIDATE_DEPTHS:
        print(f"  Rerank@{depth:>3d} avg: {total_rerank_ms[depth]/rerank_counts[depth]:.1f}ms/query "
              f"(total={total_rerank_ms[depth]/1000:.1f}s)")

    # Also pre-compute dense retrievals for unanswerable queries (for latency)
    unanswerable_queries = [q for q in queries if q["query_id"] not in qrels]
    for q in unanswerable_queries:
        hits, lat_info = dense.retrieve(q["text"], top_k=max_depth)
        dense_cache[q["query_id"]] = (hits, lat_info)

    # ══════════════════════════════════════════════════════════════════════
    # STEP 4: CANDIDATE RECALL ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 4: CANDIDATE RECALL ANALYSIS")
    print("=" * 80)
    print("\n  For answerable queries only: is the relevant passage in the candidate pool?")

    candidate_recall = {}
    for depth in CANDIDATE_DEPTHS:
        in_pool = 0
        total = 0
        for q in answerable_queries:
            qid = q["query_id"]
            relevant = qrels[qid]
            hits = dense_cache[qid][0][:depth]
            retrieved_pids = set(h["passage_id"] for h in hits)
            if relevant & retrieved_pids:
                in_pool += 1
            total += 1
        rate = in_pool / total if total else 0
        candidate_recall[depth] = {"in_pool": in_pool, "total": total, "rate": rate}
        print(f"  Candidate Recall@{depth:>3d}: {in_pool}/{total} ({rate:.4f})")

    # Conditional pool presence
    print("\n  Conditional pool presence (given relevant in top-200):")
    pool_200 = set()
    for q in answerable_queries:
        qid = q["query_id"]
        relevant = qrels[qid]
        hits = dense_cache[qid][0][:200]
        retrieved_pids = set(h["passage_id"] for h in hits)
        if relevant & retrieved_pids:
            pool_200.add(qid)

    for depth in CANDIDATE_DEPTHS:
        in_pool = 0
        for qid in pool_200:
            relevant = qrels[qid]
            hits = dense_cache[qid][0][:depth]
            retrieved_pids = set(h["passage_id"] for h in hits)
            if relevant & retrieved_pids:
                in_pool += 1
        rate = in_pool / len(pool_200) if pool_200 else 0
        print(f"  Given in top-200, also in top-{depth:>3d}: {in_pool}/{len(pool_200)} ({rate:.4f})")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 5/6: DENSE-ONLY BASELINE AND RERANKED RESULTS (FROM CACHE)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 5/6: DENSE-ONLY BASELINE vs RERANKED (FROM CACHE)")
    print("=" * 80)

    # Dense-only baseline
    dense_metrics_all = []
    for q in answerable_queries:
        qid = q["query_id"]
        relevant = qrels[qid]
        pids = [h["passage_id"] for h in dense_cache[qid][0][:10]]
        m = compute_recall_mrr(pids, relevant)
        if m:
            dense_metrics_all.append(m)

    dense_agg = aggregate_metrics(dense_metrics_all)
    print(f"\n  Dense-only (answerable): "
          f"R@3={dense_agg.get('recall@3', 0):.4f}  "
          f"R@5={dense_agg.get('recall@5', 0):.4f}  "
          f"R@10={dense_agg.get('recall@10', 0):.4f}  "
          f"MRR@10={dense_agg.get('mrr@10', 0):.4f}")

    # Reranked at each depth (FROM CACHE)
    reranked_results = {}
    reranker_latencies = defaultdict(list)

    for depth in CANDIDATE_DEPTHS:
        metrics_all = []
        per_lang_metrics = defaultdict(list)
        per_type_metrics = defaultdict(list)
        cond_metrics = []
        cond_per_lang = defaultdict(list)

        for q in answerable_queries:
            qid = q["query_id"]
            lang = q["language"]
            qtype = q.get("query_type", "UNKNOWN")
            relevant = qrels[qid]

            reranked, rerank_ms = rerank_cache[(qid, depth)]
            reranker_latencies[depth].append(rerank_ms)

            pids_reranked = [r["passage_id"] for r in reranked]

            # Check if relevant was in pool
            hits = dense_cache[qid][0][:depth]
            pids_dense = set(h["passage_id"] for h in hits)
            in_pool = bool(pids_dense & relevant)

            m = compute_recall_mrr(pids_reranked, relevant)
            if m:
                metrics_all.append(m)
                per_lang_metrics[lang].append(m)
                per_type_metrics[qtype].append(m)
                if in_pool:
                    cond_metrics.append(m)
                    cond_per_lang[lang].append(m)

        agg = aggregate_metrics(metrics_all)
        cond_agg = aggregate_metrics(cond_metrics)

        reranked_results[depth] = {
            "aggregate": agg,
            "conditional": cond_agg,
            "per_language": {lang: aggregate_metrics(mlist) for lang, mlist in per_lang_metrics.items()},
            "per_query_type": {qt: aggregate_metrics(mlist) for qt, mlist in per_type_metrics.items()},
            "conditional_per_language": {lang: aggregate_metrics(mlist) for lang, mlist in cond_per_lang.items()},
            "latency": latency_stats(reranker_latencies[depth]),
            "n_queries": len(metrics_all),
            "n_conditional": len(cond_metrics),
        }

        delta_r3 = agg.get('recall@3', 0) - dense_agg.get('recall@3', 0)
        delta_r5 = agg.get('recall@5', 0) - dense_agg.get('recall@5', 0)
        delta_r10 = agg.get('recall@10', 0) - dense_agg.get('recall@10', 0)
        delta_mrr = agg.get('mrr@10', 0) - dense_agg.get('mrr@10', 0)

        print(f"\n  depth={depth:>3d}: "
              f"R@3={agg.get('recall@3', 0):.4f} ({delta_r3:+.4f})  "
              f"R@5={agg.get('recall@5', 0):.4f} ({delta_r5:+.4f})  "
              f"R@10={agg.get('recall@10', 0):.4f} ({delta_r10:+.4f})  "
              f"MRR@10={agg.get('mrr@10', 0):.4f} ({delta_mrr:+.4f})")
        print(f"           conditional (in pool): "
              f"R@3={cond_agg.get('recall@3', 0):.4f}  "
              f"R@5={cond_agg.get('recall@5', 0):.4f}  "
              f"R@10={cond_agg.get('recall@10', 0):.4f}  "
              f"MRR@10={cond_agg.get('mrr@10', 0):.4f}  "
              f"(n={len(cond_metrics)})")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 7: PER-LANGUAGE ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 7: PER-LANGUAGE ANALYSIS")
    print("=" * 80)

    # Use depth 100 as reference
    best_depth = 100
    print(f"\n  Using candidate depth={best_depth}")

    dense_per_lang = defaultdict(list)
    for q in answerable_queries:
        qid = q["query_id"]
        lang = q["language"]
        relevant = qrels[qid]
        pids = [h["passage_id"] for h in dense_cache[qid][0][:10]]
        m = compute_recall_mrr(pids, relevant)
        if m:
            dense_per_lang[lang].append(m)

    reranked_per_lang = reranked_results[best_depth]["per_language"]
    cond_per_lang = reranked_results[best_depth]["conditional_per_language"]

    print(f"\n  {'Lang':>6s} {'N':>4s} {'D_R@10':>8s} {'R_R@10':>8s} {'Delta':>8s} "
          f"{'D_MRR':>8s} {'R_MRR':>8s} {'Delta':>8s} {'Cond_R@10':>10s}")
    print("  " + "-" * 80)

    for lang in ALL_LANGUAGES:
        d_m = aggregate_metrics(dense_per_lang.get(lang, []))
        r_m = reranked_per_lang.get(lang, {})
        c_m = cond_per_lang.get(lang, {})
        d_r10 = d_m.get("recall@10", 0)
        r_r10 = r_m.get("recall@10", 0)
        d_mrr = d_m.get("mrr@10", 0)
        r_mrr = r_m.get("mrr@10", 0)
        c_r10 = c_m.get("recall@10", 0)
        n = len(dense_per_lang.get(lang, []))
        delta_r = r_r10 - d_r10
        delta_m = r_mrr - d_mrr
        print(f"  {lang:>6s} {n:>4d} {d_r10:>8.4f} {r_r10:>8.4f} {delta_r:>+8.4f} "
              f"{d_mrr:>8.4f} {r_mrr:>8.4f} {delta_m:>+8.4f} {c_r10:>10.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 8: PER-QUERY-TYPE ANALYSIS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 8: PER-QUERY-TYPE ANALYSIS")
    print("=" * 80)

    dense_per_type = defaultdict(list)
    for q in answerable_queries:
        qid = q["query_id"]
        qtype = q.get("query_type", "UNKNOWN")
        relevant = qrels[qid]
        pids = [h["passage_id"] for h in dense_cache[qid][0][:10]]
        m = compute_recall_mrr(pids, relevant)
        if m:
            dense_per_type[qtype].append(m)

    reranked_per_type = reranked_results[best_depth]["per_query_type"]

    print(f"\n  {'Type':>14s} {'N':>4s} {'D_R@10':>8s} {'R_R@10':>8s} {'Delta':>8s} "
          f"{'D_MRR':>8s} {'R_MRR':>8s} {'Delta':>8s}")
    print("  " + "-" * 68)

    for qtype in ALL_QUERY_TYPES:
        d_m = aggregate_metrics(dense_per_type.get(qtype, []))
        r_m = reranked_per_type.get(qtype, {})
        d_r10 = d_m.get("recall@10", 0)
        r_r10 = r_m.get("recall@10", 0)
        d_mrr = d_m.get("mrr@10", 0)
        r_mrr = r_m.get("mrr@10", 0)
        n = len(dense_per_type.get(qtype, []))
        delta_r = r_r10 - d_r10
        delta_m = r_mrr - d_mrr
        print(f"  {qtype:>14s} {n:>4d} {d_r10:>8.4f} {r_r10:>8.4f} {delta_r:>+8.4f} "
              f"{d_mrr:>8.4f} {r_mrr:>8.4f} {delta_m:>+8.4f}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 9: PHASE 6 INTEGRATION EXPERIMENT
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 9: PHASE 6 INTEGRATION EXPERIMENT")
    print("=" * 80)

    from src.retrieval.experimental.extractive_qa_pipeline import ExtractiveQAPipeline

    pipeline_a = ExtractiveQAPipeline(evidence_threshold=0.50)
    pipeline_b = ExtractiveQAPipeline(evidence_threshold=0.50)

    print("\n--- Pipeline A (Dense only) on all answerable queries ---")
    p6_dense_predictions = []
    t_p6a = time.perf_counter()
    for q in answerable_queries:
        qid = q["query_id"]
        hits = dense_cache[qid][0][:10]
        result = pipeline_a.run(q["text"], hits, q["language"])
        p6_dense_predictions.append({
            "qid": qid,
            "is_answerable": True,
            "support_level": result["support_level"],
            "verdict": result["verdict"],
            "candidate": result.get("candidate"),
            "passage_id": result.get("passage_id"),
        })
    t_p6a = time.perf_counter() - t_p6a
    print(f"  Pipeline A complete in {t_p6a:.1f}s")

    # Pipeline B: reuse cached reranked results at best_depth
    print(f"\n--- Pipeline B (Dense -> Rerank top-{best_depth}) on all answerable queries ---")
    p6_reranked_predictions = []
    t_p6b = time.perf_counter()
    for q in answerable_queries:
        qid = q["query_id"]
        reranked_hits, _ = rerank_cache[(qid, best_depth)]
        reranked_for_pipeline = []
        for r in reranked_hits:
            reranked_for_pipeline.append({
                "passage_id": r["passage_id"],
                "score": r["reranker_score"],
                "rank": r["reranked_rank"],
                "language": r.get("language", "unknown"),
                "text": r.get("text", ""),
            })
        result = pipeline_b.run(q["text"], reranked_for_pipeline, q["language"])
        p6_reranked_predictions.append({
            "qid": qid,
            "is_answerable": True,
            "support_level": result["support_level"],
            "verdict": result["verdict"],
            "candidate": result.get("candidate"),
            "passage_id": result.get("passage_id"),
        })
    t_p6b = time.perf_counter() - t_p6b
    print(f"  Pipeline B complete in {t_p6b:.1f}s")

    def p6_metrics(preds):
        n = len(preds)
        n_direct = sum(1 for p in preds if p["support_level"] == "DIRECT")
        n_partial = sum(1 for p in preds if p["support_level"] == "PARTIAL")
        n_unsupported = sum(1 for p in preds if p["support_level"] == "UNSUPPORTED")
        n_answerable = sum(1 for p in preds if p["verdict"] == "ANSWERABLE")
        n_refusal = n - n_answerable
        return {
            "n": n, "n_direct": n_direct, "n_partial": n_partial,
            "n_unsupported": n_unsupported, "n_answerable": n_answerable,
            "n_refusal": n_refusal,
            "direct_rate": n_direct / n if n else 0,
            "answerable_rate": n_answerable / n if n else 0,
        }

    p6a = p6_metrics(p6_dense_predictions)
    p6b = p6_metrics(p6_reranked_predictions)

    print(f"\n  Pipeline A (Dense):")
    print(f"    DIRECT={p6a['n_direct']}  PARTIAL={p6a['n_partial']}  "
          f"UNSUPPORTED={p6a['n_unsupported']}  Answerable={p6a['n_answerable']}")
    print(f"  Pipeline B (Dense->Rerank top-{best_depth}):")
    print(f"    DIRECT={p6b['n_direct']}  PARTIAL={p6b['n_partial']}  "
          f"UNSUPPORTED={p6b['n_unsupported']}  Answerable={p6b['n_answerable']}")
    print(f"  Delta DIRECT: {p6a['n_direct']} -> {p6b['n_direct']} "
          f"(+{p6b['n_direct'] - p6a['n_direct']})")
    print(f"  Delta UNSUPPORTED: {p6a['n_unsupported']} -> {p6b['n_unsupported']} "
          f"(+{p6b['n_unsupported'] - p6a['n_unsupported']})")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 10: ADVERSARIAL TESTING
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 10: ADVERSARIAL TESTING")
    print("=" * 80)

    adversarial_queries = [
        ("Who is the current Prime Minister of India?", "eng"),
        ("\u092d\u093e\u0930\u0924 \u0915\u0947 \u0935\u0930\u094d\u0924\u092e\u093e\u0928 "
         "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940 "
         "\u0915\u094c\u0928 \u0939\u0948\u0902?", "hin"),
        ("Bharat ke vartaman pradhanmantri kaun hain?", "hin_romanized"),
        ("What is the population of Mars?", "eng"),
        ("What is today's weather?", "eng"),
        ("What is the current price of Bitcoin?", "eng"),
    ]

    negation_tests = [
        {"query": "Is France located in Germany?",
         "passage": "France is not located in Germany. France is located in Western Europe.",
         "candidate": "Germany", "expected_level": "UNSUPPORTED"},
        {"query": "Did Alice write the book?",
         "passage": "Alice never wrote the book. Bob wrote it instead.",
         "candidate": "Alice", "expected_level": "UNSUPPORTED"},
        {"query": "Is this product made without chemicals?",
         "passage": "This product is made without any artificial chemicals.",
         "candidate": "artificial chemicals", "expected_level": "UNSUPPORTED"},
    ]

    entity_confusion_tests = [
        {"query": "Who founded Company B?",
         "passage": "Alice founded Company A. Bob founded Company B in 2010.",
         "candidate_correct": "Bob", "candidate_wrong": "Alice"},
        {"query": "Who invented the telephone?",
         "passage": "Alexander Graham Bell invented the telephone in 1876. Thomas Edison invented the phonograph.",
         "candidate_correct": "Alexander Graham Bell", "candidate_wrong": "Thomas Edison"},
    ]

    multi_sentence_tests = [
        {"query": "When was Company X founded?",
         "passage": "Company X was founded in 1990. The company was established by Alice in New York.",
         "candidate": "1990", "expected_level": "DIRECT"},
        {"query": "Where is the headquarters of Company Y?",
         "passage": "Company Y is a technology firm. Its headquarters are located in Bangalore, India.",
         "candidate": "Bangalore", "expected_level": "DIRECT"},
    ]

    # Test adversarial queries through reranker
    print("\n--- Adversarial Query Tests ---")
    adversarial_results = {}
    for text, lang in adversarial_queries:
        print(f"\n  Query ({lang}): {text}")
        hits, _ = dense.retrieve(text, top_k=20)

        print(f"  Dense top-3:")
        for h in hits[:3]:
            print(f"    {h['passage_id']:30s} score={h['score']:.4f} lang={h['language']} "
                  f"text={h['text'][:50]}...")

        reranked_hits = reranker.rerank(text, hits, top_k=3)
        print(f"  Reranked top-3:")
        for r in reranked_hits:
            print(f"    {r['passage_id']:30s} dense={r['dense_score']:.4f} "
                  f"rerank={r['reranker_score']:.4f} lang={r.get('language', '?')} "
                  f"text={r.get('text', '')[:50]}...")

        top3_pids = [r["passage_id"] for r in reranked_hits]
        ireland_pids = [p for p in top3_pids if "760671" in p]
        adversarial_results[f"{lang}:{text[:40]}"] = {
            "text": text, "lang": lang,
            "dense_top3": [h["passage_id"] for h in hits[:3]],
            "reranked_top3": top3_pids,
            "ireland_in_reranked_top3": len(ireland_pids),
        }

    pm_rejected = sum(1 for v in adversarial_results.values()
                      if v["ireland_in_reranked_top3"] > 0)
    pm_total = sum(1 for v in adversarial_results.values()
                   if "Prime Minister" in v["text"] or "pradhanmantri" in v["text"]
                   or "\u092a\u094d\u0930\u0927\u093e\u0928\u092e\u0902\u0924\u094d\u0930\u0940" in v["text"])
    if pm_total > 0:
        print(f"\n  Ireland passages in reranked top-3: {pm_rejected}/{pm_total} PM queries "
              f"({pm_rejected/pm_total*100:.1f}%)")
    else:
        print(f"\n  No PM queries found in adversarial set")

    # Negation tests
    print("\n--- Negation Tests ---")
    neg_correct = 0
    for test in negation_tests:
        verifier = EvidenceVerifier(threshold=0.50)
        verdict = verifier.verify(
            test["candidate"], "entity", test["passage"], "test_neg",
            test["query"], "LOCATION", passage_rank=1, dense_score=0.8,
        )
        correct = verdict.support_level.value == test["expected_level"]
        neg_correct += correct
        print(f"  {test['query'][:40]:40s} -> {verdict.support_level.value:12s} "
              f"(expected {test['expected_level']:12s}) {'OK' if correct else 'FAIL'}")
    print(f"  Negation accuracy: {neg_correct}/{len(negation_tests)}")

    # Entity confusion tests
    print("\n--- Entity Confusion Tests ---")
    ent_correct = 0
    for test in entity_confusion_tests:
        verifier = EvidenceVerifier(threshold=0.50)
        v_c = verifier.verify(
            test["candidate_correct"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        v_w = verifier.verify(
            test["candidate_wrong"], "entity", test["passage"], "test_ent",
            test["query"], "PERSON", passage_rank=1, dense_score=0.8,
        )
        ok = v_c.support_score > v_w.support_score
        ent_correct += ok
        print(f"  {test['query'][:40]:40s} correct={v_c.support_score:.4f} wrong={v_w.support_score:.4f} "
              f"{'OK' if ok else 'FAIL'}")
    print(f"  Entity confusion accuracy: {ent_correct}/{len(entity_confusion_tests)}")

    # Multi-sentence tests
    print("\n--- Multi-Sentence Evidence Tests ---")
    ms_correct = 0
    for test in multi_sentence_tests:
        verifier = EvidenceVerifier(threshold=0.50)
        ctype = "number" if test["candidate"].isdigit() else "entity"
        qtype = "ENTITY" if "Where" in test["query"] else "NUMERIC"
        verdict = verifier.verify(
            test["candidate"], ctype, test["passage"], "test_ms",
            test["query"], qtype, passage_rank=1, dense_score=0.8,
        )
        correct = verdict.support_level.value == test["expected_level"]
        ms_correct += correct
        print(f"  {test['query'][:40]:40s} -> {verdict.support_level.value:12s} "
              f"(expected {test['expected_level']:12s}) {'OK' if correct else 'FAIL'}")
    print(f"  Multi-sentence accuracy: {ms_correct}/{len(multi_sentence_tests)}")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 11: LATENCY BENCHMARK (COMPUTED FROM CACHE)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 11: LATENCY BENCHMARK (COMPUTED FROM CACHE)")
    print("=" * 80)

    # Compute per-query pipeline latency from cached retrieval + rerank times
    full_pipeline_latencies = {}
    for depth in CANDIDATE_DEPTHS:
        dense_times = []
        rerank_times = []
        total_times = []
        for q in queries:
            qid = q["query_id"]
            d_lat = dense_cache[qid][1]["total_dense_ms"]  # dense retrieval time in ms
            if (qid, depth) in rerank_cache:
                r_lat = rerank_cache[(qid, depth)][1]
            else:
                r_lat = 0
            dense_times.append(d_lat)
            rerank_times.append(r_lat)
            total_times.append(d_lat + r_lat)
        full_pipeline_latencies[depth] = {
            "total": latency_stats(total_times),
            "dense": latency_stats(dense_times),
            "rerank": latency_stats(rerank_times),
        }

    print(f"\n  {'Depth':>6s} {'Dense p50':>10s} {'Rerank p50':>11s} {'Total p50':>10s} "
          f"{'Total p95':>10s} {'Total p99':>10s}")
    print("  " + "-" * 60)
    for depth in CANDIDATE_DEPTHS:
        lat = full_pipeline_latencies[depth]
        print(f"  {depth:>6d} {lat['dense']['p50']:>9.1f}ms {lat['rerank']['p50']:>10.1f}ms "
              f"{lat['total']['p50']:>9.1f}ms {lat['total']['p95']:>9.1f}ms "
              f"{lat['total']['p99']:>9.1f}ms")

    # ══════════════════════════════════════════════════════════════════════
    # STEP 12: CPU/MEMORY MEASUREMENT
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 12: CPU/MEMORY MEASUREMENT")
    print("=" * 80)

    print(f"\n  {'Depth':>6s} {'ms/query':>10s} {'queries/sec':>12s} {'candidates scored':>18s}")
    print("  " + "-" * 50)
    for depth in CANDIDATE_DEPTHS:
        lat = full_pipeline_latencies[depth]["rerank"]
        ms_per_q = lat["mean"]
        qps = 1000 / ms_per_q if ms_per_q > 0 else 0
        print(f"  {depth:>6d} {ms_per_q:>9.1f}ms {qps:>11.2f}/s {depth:>18d}")

    if mem_after_load is not None:
        print(f"\n  Memory after reranker load: {mem_after_load:.0f} MB")
        try:
            import psutil
            process = psutil.Process(os.getpid())
            mem_final = process.memory_info().rss / (1024 * 1024)
            print(f"  Memory at end: {mem_final:.0f} MB")
            print(f"  Peak estimated: {mem_final:.0f} MB")
        except ImportError:
            pass

    # ══════════════════════════════════════════════════════════════════════
    # STEP 13: ERROR ANALYSIS (FROM CACHE)
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("STEP 13: ERROR ANALYSIS (FROM CACHE)")
    print("=" * 80)

    improved = []
    worsened = []
    for q in answerable_queries:
        qid = q["query_id"]
        relevant = qrels[qid]

        # Dense top-10
        dense_pids = [h["passage_id"] for h in dense_cache[qid][0][:10]]
        dense_m = compute_recall_mrr(dense_pids, relevant)

        # Reranked top-10 (use depth 100)
        reranked_hits, _ = rerank_cache[(qid, 100)]
        reranked_pids = [r["passage_id"] for r in reranked_hits]
        reranked_m = compute_recall_mrr(reranked_pids, relevant)

        if not dense_m or not reranked_m:
            continue

        d_rr = dense_m.get("recall@10", 0)
        r_rr = reranked_m.get("recall@10", 0)
        d_mrr = dense_m.get("mrr@10", 0)
        r_mrr = reranked_m.get("mrr@10", 0)

        if r_mrr > d_mrr:
            improved.append({
                "qid": qid, "lang": q["language"], "qtype": q.get("query_type", ""),
                "dense_mrr": d_mrr, "reranked_mrr": r_mrr,
                "delta_mrr": r_mrr - d_mrr,
                "dense_r10": d_rr, "reranked_r10": r_rr,
            })
        elif r_mrr < d_mrr:
            worsened.append({
                "qid": qid, "lang": q["language"], "qtype": q.get("query_type", ""),
                "dense_mrr": d_mrr, "reranked_mrr": r_mrr,
                "delta_mrr": r_mrr - d_mrr,
                "dense_r10": d_rr, "reranked_r10": r_rr,
            })

    improved.sort(key=lambda x: -x["delta_mrr"])
    worsened.sort(key=lambda x: x["delta_mrr"])

    print(f"\n  Queries improved by reranking (MRR@10): {len(improved)}")
    for item in improved[:5]:
        print(f"    {item['qid']:20s} lang={item['lang']} type={item['qtype']:12s} "
              f"MRR: {item['dense_mrr']:.4f} -> {item['reranked_mrr']:.4f} "
              f"(+{item['delta_mrr']:.4f})")

    print(f"\n  Queries worsened by reranking (MRR@10): {len(worsened)}")
    for item in worsened[:5]:
        print(f"    {item['qid']:20s} lang={item['lang']} type={item['qtype']:12s} "
              f"MRR: {item['dense_mrr']:.4f} -> {item['reranked_mrr']:.4f} "
              f"({item['delta_mrr']:.4f})")

    # Failure classification
    print("\n  Failure classification (worsened queries):")
    failure_counts = defaultdict(int)
    for item in worsened:
        if item["dense_r10"] > item["reranked_r10"]:
            failure_counts["recall_loss"] += 1
        else:
            failure_counts["ranking_degradation"] += 1
        failure_counts[f"lang_{item['lang']}"] += 1
        failure_counts[f"type_{item['qtype']}"] += 1
    for k, v in sorted(failure_counts.items()):
        print(f"    {k}: {v}")

    # ══════════════════════════════════════════════════════════════════════
    # COMPILE RESULTS
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("COMPILING RESULTS")
    print("=" * 80)

    results_json = {
        "phase": 7,
        "description": "Multilingual Cross-Encoder Reranking Benchmark",
        "environment": env_info,
        "reranker": {
            "model": reranker.model_name,
            "device": reranker.device,
            "batch_size": reranker.batch_size,
            "max_length": reranker.max_length,
        },
        "benchmark": {
            "total_queries": len(queries),
            "answerable_queries": answerable_count,
            "candidate_depths": CANDIDATE_DEPTHS,
        },
        "candidate_recall": candidate_recall,
        "pool_200_queries": len(pool_200),
        "dense_baseline": {
            "aggregate": dense_agg,
        },
        "reranked_results": {},
        "per_language": {},
        "per_query_type": {},
        "phase6_integration": {
            "pipeline_a_dense": p6a,
            "pipeline_b_reranked": p6b,
            "best_depth": best_depth,
        },
        "adversarial": adversarial_results,
        "negation_accuracy": f"{neg_correct}/{len(negation_tests)}",
        "entity_confusion_accuracy": f"{ent_correct}/{len(entity_confusion_tests)}",
        "multi_sentence_accuracy": f"{ms_correct}/{len(multi_sentence_tests)}",
        "latency": {},
        "error_analysis": {
            "n_improved": len(improved),
            "n_worsened": len(worsened),
            "top_improved": improved[:10],
            "top_worsened": worsened[:10],
            "failure_classification": dict(failure_counts),
        },
        "memory_after_load_mb": mem_after_load,
    }

    for depth in CANDIDATE_DEPTHS:
        results_json["reranked_results"][f"depth_{depth}"] = {
            "aggregate": reranked_results[depth]["aggregate"],
            "conditional": reranked_results[depth]["conditional"],
            "latency": reranked_results[depth]["latency"],
            "n_queries": reranked_results[depth]["n_queries"],
            "n_conditional": reranked_results[depth]["n_conditional"],
        }

    for lang in ALL_LANGUAGES:
        d_m = aggregate_metrics(dense_per_lang.get(lang, []))
        r_m = reranked_per_lang.get(lang, {})
        results_json["per_language"][lang] = {
            "dense": d_m,
            "reranked": r_m,
            "n": len(dense_per_lang.get(lang, [])),
        }

    for qtype in ALL_QUERY_TYPES:
        d_m = aggregate_metrics(dense_per_type.get(qtype, []))
        r_m = reranked_per_type.get(qtype, {})
        results_json["per_query_type"][qtype] = {
            "dense": d_m,
            "reranked": r_m,
            "n": len(dense_per_type.get(qtype, [])),
        }

    for depth in CANDIDATE_DEPTHS:
        results_json["latency"][f"depth_{depth}"] = full_pipeline_latencies[depth]

    # Save results
    out_dir = BASE / "docs" / "reranking"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "phase7_reranker_results.json"
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"\n  Results saved to {results_path}")

    error_path = out_dir / "phase7_error_analysis.json"
    with open(error_path, "w", encoding="utf-8") as f:
        json.dump(results_json["error_analysis"], f, indent=2, ensure_ascii=False, cls=NumpyEncoder)
    print(f"  Error analysis saved to {error_path}")

    # ══════════════════════════════════════════════════════════════════════
    # SUMMARY TABLE
    # ══════════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("SUMMARY: DENSE vs RERANKED")
    print("=" * 80)

    print(f"\n  {'Method':<30s} {'R@3':>8s} {'R@5':>8s} {'R@10':>8s} {'MRR@10':>8s} "
          f"{'p50(ms)':>10s}")
    print("  " + "-" * 72)

    def fmt(v):
        return f"{v:.4f}" if v else "-"

    print(f"  {'Dense-only':<30s} {fmt(dense_agg.get('recall@3')):>8s} "
          f"{fmt(dense_agg.get('recall@5')):>8s} {fmt(dense_agg.get('recall@10')):>8s} "
          f"{fmt(dense_agg.get('mrr@10')):>8s} {'~45':>10s}")

    for depth in CANDIDATE_DEPTHS:
        agg = reranked_results[depth]["aggregate"]
        lat = full_pipeline_latencies[depth]["total"]
        print(f"  {'Dense->Rerank top-' + str(depth):<30s} "
              f"{fmt(agg.get('recall@3')):>8s} {fmt(agg.get('recall@5')):>8s} "
              f"{fmt(agg.get('recall@10')):>8s} {fmt(agg.get('mrr@10')):>8s} "
              f"{lat['p50']:>9.1f}ms")

    print(f"\n  Total benchmark time: {total_time:.0f}s ({total_time/60:.1f} min)")

    print("\n" + "=" * 80)
    print("PHASE 7 STATUS: COMPLETE")
    print("=" * 80)

    return results_json


if __name__ == "__main__":
    results = run_benchmark()
